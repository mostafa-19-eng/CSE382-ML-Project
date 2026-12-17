import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.regression.regressionbaseline import (
    FEATURES,
    RANDOM_SEED,
    TARGET,
    build_adr_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "H2_cleaned_deduplicated.csv"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "hist_gradient_boosting_baseline.json"


def load_regression_splits(data_path=DATA_PATH):
    """Return train/validation partitions; hold back the final test entirely."""
    df = pd.read_csv(data_path)

    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("ADR has missing values; review the cleaning step.")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Identical input vectors are placed in the same split (ADR excluded).
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED,
    )
    development_idx, test_idx = next(outer.split(X, y, groups))

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED,
    )
    local_train_idx, local_val_idx = next(
        inner.split(
            X.iloc[development_idx],
            y.iloc[development_idx],
            groups[development_idx],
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
        "dataset_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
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
        metadata,
    )


def to_dense_array(features):
    """Convert the existing sparse one-hot representation to a dense array.

    HistGradientBoostingRegressor requires dense input. This is a *format*
    conversion; it does not learn anything from validation/test data.
    """
    return features.toarray() if sparse.issparse(features) else np.asarray(features)


def build_baseline_pipeline():
    """Return an untuned histogram-based gradient-boosting pipeline."""
    return Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("to_dense", FunctionTransformer(to_dense_array, validate=False)),
        ("regressor", HistGradientBoostingRegressor(random_state=RANDOM_SEED)),
    ])


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    model = build_baseline_pipeline()

    print("Starting HistGradientBoosting Baseline training...", flush=True)
    print(f"Training rows: {len(X_train)}; validation rows: {len(X_val)}", flush=True)
    print("Final test is reserved and will not be evaluated.", flush=True)

    start = perf_counter()
    model.fit(X_train, y_train)
    training_seconds = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_val)
    prediction_seconds = perf_counter() - start
    mse = float(mean_squared_error(y_val, predictions))
    regressor = model.named_steps["regressor"]

    results = {
        "experiment": "HistGradientBoosting Regressor - baseline (untuned)",
        "task": "Predict ADR at booking creation",
        **metadata,
        "preprocessing": (
            "Person C Milestone 1: train-only imputation, encoding, "
            "month transform and scaling; sparse-to-dense format conversion"
        ),
        "sklearn_version": sklearn.__version__,
        "model_parameters": {
            "max_iter": regressor.max_iter,
            "learning_rate": regressor.learning_rate,
            "max_leaf_nodes": regressor.max_leaf_nodes,
            "max_depth": regressor.max_depth,
            "min_samples_leaf": regressor.min_samples_leaf,
            "l2_regularization": regressor.l2_regularization,
            "early_stopping": regressor.early_stopping,
            "random_state": RANDOM_SEED,
            "remaining_parameters": "scikit-learn defaults",
        },
        "validation_metrics": {
            "MAE": round(float(mean_absolute_error(y_val, predictions)), 4),
            "MSE": round(mse, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2": round(float(r2_score(y_val, predictions)), 4),
        },
        "training_seconds": round(training_seconds, 2),
        "prediction_seconds": round(prediction_seconds, 2),
        "note": (
            "Untuned baseline, selected from scikit-learn defaults. "
            "Final test stays untouched until after model selection."
        ),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
