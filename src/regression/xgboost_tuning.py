import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.regression.regressionbaseline import (
    FEATURES,
    RANDOM_SEED,
    TARGET,
    build_adr_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "H2_cleaned_deduplicated.csv"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "xgboost_tuning.json"

# Change only this set to exclude other original features in future runs.
# The CSV and the original feature list stay unchanged.
DROP_FEATURES = {"Country"}
MODEL_FEATURES = [name for name in FEATURES if name not in DROP_FEATURES]

# Candidate values, NOT already-known best hyperparameters.
# Keep the search broad enough to test different learning-rate/tree-count
# combinations, depth, and data/feature sampling choices.
PARAM_DISTRIBUTIONS = {
    "regressor__n_estimators": [200, 350, 500, 700, 1000],
    "regressor__max_depth": [4, 6, 8, 10],
    "regressor__learning_rate": [0.03, 0.05, 0.08, 0.12],
    "regressor__subsample": [0.8, 0.9, 1.0],
    "regressor__colsample_bytree": [0.75, 0.9, 1.0],
    "regressor__min_child_weight": [1, 3, 6],
    "regressor__reg_lambda": [0.5, 1.0, 3.0],
}

N_ITER = 40
CV_FOLDS = 3
# Select the winner by MAE, just like Random Forest tuning. Report extra
# metrics for diagnosis; they do not influence hyperparameter selection.
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def load_regression_splits(data_path=DATA_PATH):
    """Build EXACTLY the same three-way partition as the baseline scripts."""
    df = pd.read_csv(data_path)

    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("ADR contains missing values; review the cleaning step.")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Hash only predictors (never ADR). Identical input vectors are grouped.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

    outer = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_SEED
    )
    development_idx, test_idx = next(outer.split(X, y, groups))

    inner = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_SEED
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
        "input_features": MODEL_FEATURES,
        "split_grouping_features": FEATURES,
    }
    return X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx], metadata


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    # Preserve the original 20-feature row split to compare on the same rows.
    # Model training and CV use only the selected feature columns.
    X_train = X_train[MODEL_FEATURES]
    X_val = X_val[MODEL_FEATURES]

    # Group on the 19 ACTUAL model inputs so identical feature vectors
    # cannot be split across the training CV folds.
    groups_train = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    cv = GroupKFold(n_splits=CV_FOLDS)

    # Reuse the team's original preprocessing, excluding Country only here.
    preprocessor = build_adr_preprocessor()
    preprocessor.transformers = [
        (name, transformer, [col for col in columns if col in MODEL_FEATURES])
        for name, transformer, columns in preprocessor.transformers
    ]

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(
            objective="reg:absoluteerror",
            random_state=RANDOM_SEED,
            n_jobs=2,
            verbosity=0,
        )),
    ])

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        refit="MAE",                 # Choose by training-only CV MAE.
        cv=cv,
        n_jobs=1,                   # Avoid parallelism on top of XGBoost's n_jobs.
        random_state=RANDOM_SEED,
        verbose=0,
        return_train_score=False,
        error_score="raise",        # Surface errors rather than silently skipping.
    )

    print("XGBoost Tuned V3 — Country excluded", flush=True)

    start = perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    tuning_and_refit_seconds = perf_counter() - start

    # The external validation rows are scored ONLY AFTER choosing parameters.
    start = perf_counter()
    predictions = search.best_estimator_.predict(X_val)
    validation_prediction_seconds = perf_counter() - start

    def score(actual, predicted):
        mse = float(mean_squared_error(actual, predicted))
        return {
            "MAE": round(float(mean_absolute_error(actual, predicted)), 4),
            "MSE": round(mse, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2": round(float(r2_score(actual, predicted)), 4),
        }

    validation_metrics = score(y_val, predictions)

    # The original 20-feature split may contain equal 19-feature vectors
    # across training/validation. Record this issue without touching final test.
    train_vectors = set(groups_train)
    validation_vectors = pd.util.hash_pandas_object(X_val, index=False).to_numpy()
    new_vector_mask = np.array([v not in train_vectors for v in validation_vectors])
    overlap_count = int((~new_vector_mask).sum())
    clean_metrics = (
        score(y_val.iloc[new_vector_mask], predictions[new_vector_mask])
        if new_vector_mask.any() else None
    )

    # Show the top five candidates by CV MAE, not by validation performance.
    ordered_indices = np.argsort(search.cv_results_["rank_test_MAE"])[:5]
    top_candidates = []
    for i in ordered_indices:
        top_candidates.append({
            "cv_rank": int(search.cv_results_["rank_test_MAE"][i]),
            "params": search.cv_results_["params"][i],
            "cv_MAE": round(float(-search.cv_results_["mean_test_MAE"][i]), 4),
            "cv_RMSE": round(float(-search.cv_results_["mean_test_RMSE"][i]), 4),
        })

    best_index = search.best_index_
    results = {
        "experiment": "XGBoost Regressor - MAE-focused hyperparameter tuning V3 (no Country)",
        "task": "Predict ADR at booking creation",
        **metadata,
        "xgboost_version": xgboost.__version__,
        "model_objective": "reg:absoluteerror",
        "excluded_features": sorted(DROP_FEATURES),
        "preprocessing": "Person C Milestone 1: training-fold-only imputation, encoding, month transformation and scaling",
        "search": {
            "method": "RandomizedSearchCV",
            "cv": "GroupKFold",
            "cv_folds": CV_FOLDS,
            "n_iter": N_ITER,
            "selection_metric": "MAE (minimize)",
            "scoring": SCORING,
            "search_space": PARAM_DISTRIBUTIONS,
            "best_params": search.best_params_,
            "best_cv_MAE": round(float(-search.best_score_), 4),
            "best_cv_MAE_std_across_folds": round(
                float(search.cv_results_["std_test_MAE"][best_index]), 4
            ),
            "best_cv_RMSE": round(
                float(-search.cv_results_["mean_test_RMSE"][best_index]), 4
            ),
            "best_cv_R2": round(
                float(search.cv_results_["mean_test_R2"][best_index]), 4
            ),
            "top_five_candidates_by_cv_MAE": top_candidates,
        },
        "validation_metrics": validation_metrics,
        "validation_same_feature_vectors_as_train": overlap_count,
        "validation_unique_input_rows": int(new_vector_mask.sum()),
        "validation_metrics_without_shared_feature_vectors": clean_metrics,
        "tuning_and_refit_seconds": round(tuning_and_refit_seconds, 2),
        "validation_prediction_seconds": round(validation_prediction_seconds, 2),
        "final_test_evaluated": False,
        "note": "Hyperparameter CV uses the 19 selected inputs. Validation rows follow the unchanged 20-feature split; shared 19-feature vectors can make full-validation metrics optimistic. Validation already viewed in earlier experiments; final test untouched.",
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    for name, value in validation_metrics.items():
        print(f"{name}: {value}")
    if overlap_count:
        print(f"Note: {overlap_count} validation rows share the same 19-feature inputs as training; see JSON for overlap-free metrics.")
    print(f"Saved: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
