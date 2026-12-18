import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.regression.regressionbaseline import (
    FEATURES,
    RANDOM_SEED,
    TARGET,
    build_adr_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "H2_cleaned_deduplicated.csv"
# Keep the original 20-feature baseline JSON untouched.
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "xgboost_baseline.json"

# Change this set to try different subsets of the original features.
DROP_FEATURES = {"Country"}
MODEL_FEATURES = [feature for feature in FEATURES if feature not in DROP_FEATURES]


def load_regression_splits(data_path=DATA_PATH):
    """Return train/validation partitions; reserve the final test without scoring."""
    df = pd.read_csv(data_path)

    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))

    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    if df[TARGET].isna().any():
        raise ValueError("ADR has missing values; review the cleaning step.")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Group by the inputs, not by ADR: identical input vectors stay together.
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    development_idx, test_idx = next(
        outer.split(X, y, groups)
    )

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    local_train_idx, local_val_idx = next(
        inner.split(
            X.iloc[development_idx],
            y.iloc[development_idx],
            groups[development_idx]
        )
    )

    train_idx = development_idx[local_train_idx]
    val_idx = development_idx[local_val_idx]

    assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0
    assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0
    assert len(set(groups[val_idx]) & set(groups[test_idx])) == 0

    assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

    metadata = {
        "dataset": "data/H2_cleaned_deduplicated.csv",
        "dataset_sha256": hashlib.sha256(
            Path(data_path).read_bytes()
        ).hexdigest(),
        "rows": {
            "total": len(df),
            "training": len(train_idx),
            "validation": len(val_idx),
            "reserved_final_test_not_evaluated": len(test_idx),
        },
        "split_method": "Two-stage GroupShuffleSplit on ADR input-feature hashes",
        "random_seed": RANDOM_SEED,
        "final_test_evaluated": False,
        "input_features": FEATURES,
    }

    return (
        X.iloc[train_idx],
        X.iloc[val_idx],
        y.iloc[train_idx],
        y.iloc[val_idx],
        metadata
    )


def main():

    X_train, X_val, y_train, y_val, metadata = load_regression_splits()

    # Keep the original 20-feature split; use 19 features for the model.
    X_train = X_train[MODEL_FEATURES]
    X_val = X_val[MODEL_FEATURES]
    metadata["split_grouping_features"] = FEATURES
    metadata["input_features"] = MODEL_FEATURES

    # Reuse the team's original preprocessing without changing its source.
    preprocessor = build_adr_preprocessor()
    preprocessor.transformers = [
        (name, transformer, [col for col in columns if col in MODEL_FEATURES])
        for name, transformer, columns in preprocessor.transformers
    ]

    # XGBoost baseline: model defaults, no hyperparameter search.
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_SEED,
            n_jobs=2
        )),
    ])

    start = perf_counter()

    model.fit(X_train, y_train)

    training_seconds = perf_counter() - start

    start = perf_counter()

    predictions = model.predict(X_val)

    prediction_seconds = perf_counter() - start

    mse = float(mean_squared_error(y_val, predictions))

    # The original split was grouped on 20 features. After dropping Country,
    # some validation inputs may match training inputs on the remaining 19.
    train_groups = set(pd.util.hash_pandas_object(X_train, index=False).to_numpy())
    val_groups = pd.util.hash_pandas_object(X_val, index=False).to_numpy()
    overlap_free = np.array([group not in train_groups for group in val_groups])

    results = {
        "experiment": "XGBoost Regressor - baseline feature variant (no Country)",
        "task": "Predict ADR at booking creation",

        **metadata,

        "excluded_features": sorted(DROP_FEATURES),
        "preprocessing": "Person C Milestone 1: train-only imputation, encoding, month transform and scaling",

        "xgboost_version": xgboost.__version__,
        "model_parameters": {
            "objective": "reg:squarederror",
            "random_state": RANDOM_SEED,
            "n_jobs": 2,
            "remaining_parameters": "XGBoost defaults",
        },

        "validation_metrics": {
            "MAE": round(
                float(mean_absolute_error(y_val, predictions)), 4
            ),
            "MSE": round(mse, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2": round(
                float(r2_score(y_val, predictions)), 4
            ),
        },

        "validation_rows_with_training_input_overlap": int((~overlap_free).sum()),
        "validation_metrics_without_shared_feature_vectors": (
            {
                "MAE": round(float(mean_absolute_error(y_val.iloc[overlap_free], predictions[overlap_free])), 4),
                "MSE": round(float(mean_squared_error(y_val.iloc[overlap_free], predictions[overlap_free])), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_val.iloc[overlap_free], predictions[overlap_free]))), 4),
                "R2": round(float(r2_score(y_val.iloc[overlap_free], predictions[overlap_free])), 4),
            }
            if overlap_free.any() else None
        ),
        "training_seconds": round(training_seconds, 2),
        "prediction_seconds": round(prediction_seconds, 2),

        "note": "No-Country baseline variant: original 20-feature split retained for paired comparisons. Validation overlap on 19 features is reported separately; final test is untouched.",
    }

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_PATH.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8"
    )

    for metric, value in results["validation_metrics"].items():
        print(f"{metric}: {value}")


if __name__ == "__main__":
    main()
