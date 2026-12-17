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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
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
RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "phase2" / "hist_gradient_boosting_tuning.json"
)
BASELINE_RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "phase2" / "hist_gradient_boosting_baseline.json"
)

# Candidate hyperparameters, not predetermined best parameters.
# More boosting iterations with smaller learning rates may help, but a
# larger model can also overfit. Cross-validation decides which is best.
PARAM_DISTRIBUTIONS = {
    "regressor__max_iter": [100, 200, 300, 500],
    "regressor__learning_rate": [0.03, 0.05, 0.10, 0.15],
    "regressor__max_leaf_nodes": [15, 31, 63, 100],
    "regressor__max_depth": [None, 8, 12],
    "regressor__min_samples_leaf": [10, 20, 40],
    "regressor__l2_regularization": [0.0, 0.1, 1.0],
}

N_ITER = 24
CV_FOLDS = 3
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def load_regression_splits(data_path=DATA_PATH):
    """Produce exactly the same train/validation/reserved-test split."""
    df = pd.read_csv(data_path)

    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Required dataset columns missing: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("ADR has missing values; review the data cleaning step.")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Group identical input vectors. The target ADR is NOT part of this hash.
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

    assert not (set(groups[train_idx]) & set(groups[val_idx]))
    assert not (set(groups[train_idx]) & set(groups[test_idx]))
    assert not (set(groups[val_idx]) & set(groups[test_idx]))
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
    """Convert sparse one-hot features to dense format required by HGB.

    This transformation contains no learned statistics and stays inside the
    pipeline, after the train-fold-only preprocessing operations.
    """
    return features.toarray() if sparse.issparse(features) else np.asarray(features)


def check_baseline_comparability(metadata):
    """Reject comparisons if baseline used different data or a split method."""
    if not BASELINE_RESULTS_PATH.is_file():
        print("Baseline JSON missing; tuning can still run without deltas.", flush=True)
        return None

    baseline = json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))
    keys = (
        "dataset_sha256",
        "rows",
        "split_method",
        "random_seed",
        "input_features",
    )
    for key in keys:
        if baseline.get(key) != metadata.get(key):
            raise ValueError(
                f"Baseline mismatch in '{key}': check preprocessing and "
                "dataset comparability before tuning."
            )
    if baseline.get("experiment") != (
        "HistGradientBoosting Regressor - baseline (untuned)"
    ):
        raise ValueError("Baseline JSON belongs to a different experiment.")
    return baseline


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    baseline = check_baseline_comparability(metadata)

    # CV splits are made only within training. Exact duplicate feature vectors
    # cannot appear in both the train and validation portions of a CV fold.
    groups_train = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    cv = GroupKFold(n_splits=CV_FOLDS)

    pipeline = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("to_dense", FunctionTransformer(to_dense_array, validate=False)),
        ("regressor", HistGradientBoostingRegressor(
            random_state=RANDOM_SEED,
            # Keep early_stopping='auto' like the baseline; validation inside
            # the model (when used) comes from its CV training fold only.
        )),
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        refit="MAE",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_SEED,
        verbose=2,
        return_train_score=False,
        error_score="raise",
    )

    print("Starting HistGradientBoosting Hyperparameter Tuning...", flush=True)
    print(f"Training rows: {len(X_train)}; validation rows: {len(X_val)}", flush=True)
    print(
        f"Tuning: {N_ITER} candidates x {CV_FOLDS} grouped folds = "
        f"{N_ITER * CV_FOLDS} CV fits (+ best-model refit)",
        flush=True,
    )
    print("Selection uses training-only CV. Final test is NOT evaluated.", flush=True)

    start = perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    tuning_and_refit_seconds = perf_counter() - start

    # Validation is only scored after training-only CV selects the winner.
    start = perf_counter()
    predictions = search.best_estimator_.predict(X_val)
    validation_prediction_seconds = perf_counter() - start

    mse = float(mean_squared_error(y_val, predictions))
    validation_metrics = {
        "MAE": round(float(mean_absolute_error(y_val, predictions)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_val, predictions)), 4),
    }

    ranked_indices = np.argsort(search.cv_results_["rank_test_MAE"])[:5]
    top_candidates = [
        {
            "cv_rank": int(search.cv_results_["rank_test_MAE"][idx]),
            "params": search.cv_results_["params"][idx],
            "cv_MAE": round(float(-search.cv_results_["mean_test_MAE"][idx]), 4),
            "cv_RMSE": round(float(-search.cv_results_["mean_test_RMSE"][idx]), 4),
        }
        for idx in ranked_indices
    ]

    best_idx = search.best_index_
    regressor = search.best_estimator_.named_steps["regressor"]
    results = {
        "experiment": "HistGradientBoosting Regressor - hyperparameter tuned",
        "task": "Predict ADR at booking creation",
        **metadata,
        "sklearn_version": sklearn.__version__,
        "preprocessing": (
            "Person C Milestone 1: training-fold-only imputation, encoding, "
            "month transformation and scaling; sparse-to-dense conversion"
        ),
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
                float(search.cv_results_["std_test_MAE"][best_idx]), 4
            ),
            "best_cv_RMSE": round(
                float(-search.cv_results_["mean_test_RMSE"][best_idx]), 4
            ),
            "best_cv_R2": round(
                float(search.cv_results_["mean_test_R2"][best_idx]), 4
            ),
            "top_five_candidates_by_cv_MAE": top_candidates,
            "best_model_n_iter": int(regressor.n_iter_),
        },
        "validation_metrics": validation_metrics,
        "tuning_and_refit_seconds": round(tuning_and_refit_seconds, 2),
        "validation_prediction_seconds": round(validation_prediction_seconds, 2),
        "final_test_evaluated": False,
        "note": (
            "Grouped CV selects hyperparameters on training only; validation "
            "is scored after selection. Final test remains untouched."
        ),
    }

    if baseline is not None:
        baseline_metrics = baseline.get("validation_metrics", {})
        results["baseline_validation_metrics"] = baseline_metrics
        results["delta_vs_baseline_validation"] = {
            metric: round(
                validation_metrics[metric] - float(baseline_metrics[metric]), 4
            )
            for metric in ("MAE", "MSE", "RMSE", "R2")
            if metric in baseline_metrics
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
