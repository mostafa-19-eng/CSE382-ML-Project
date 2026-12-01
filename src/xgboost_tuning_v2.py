"""CSE382 / Milestone 2 / Person C: XGBoost hyperparameter tuning V2 (MAE-focused absolute-error objective).

Run from the Git repository root (with .venv activated):
    python -m src.xgboost_tuning_v2

Matches the XGBoost and Random Forest baselines:
* Same cleaned/deduplicated H2 data, same 20 ADR input features.
* Same group-aware train/validation/reserved-test partition.
* All preprocessing and hyperparameter selection run on training rows only.
* The final test is NEVER loaded as a modeling partition or scored here.

This file deliberately includes the complete data splitting function so the
experiment can be read and explained independently during the project viva.
"""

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

from src.regressionbaseline import (
    FEATURES,
    RANDOM_SEED,
    TARGET,
    build_adr_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "H2_cleaned_deduplicated.csv"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "xgboost_tuning_v2.json"
BASELINE_RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "xgboost_baseline.json"
PREVIOUS_TUNING_PATH = PROJECT_ROOT / "outputs" / "phase2" / "xgboost_tuning.json"
HGB_V2_RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "hist_gradient_boosting_tuning_v2.json"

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
        "input_features": FEATURES,
    }
    return X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx], metadata


def check_baseline_comparability(metadata):
    """If the baseline JSON exists, fail on incomparable data/splits/features."""
    if not BASELINE_RESULTS_PATH.is_file():
        print("Baseline JSON not found; continuing without baseline comparison.", flush=True)
        return None

    baseline = json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))
    keys = ("dataset_sha256", "rows", "split_method", "random_seed", "input_features")
    for key in keys:
        if baseline.get(key) != metadata.get(key):
            raise ValueError(
                f"Baseline mismatch for '{key}': compare only models trained "
                "on the same dataset, feature list, and splitting protocol."
            )
    if baseline.get("experiment") != "XGBoost Regressor - baseline (untuned)":
        raise ValueError("Baseline JSON does not describe the XGBoost baseline.")
    return baseline


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    baseline = check_baseline_comparability(metadata)

    # Separate groups again WITHIN training, for leakage-safe CV folds.
    groups_train = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    cv = GroupKFold(n_splits=CV_FOLDS)

    model = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("regressor", XGBRegressor(
            objective="reg:absoluteerror",
            random_state=RANDOM_SEED,
            n_jobs=2,                 # Control CPU usage on the Mac.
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
        verbose=2,
        return_train_score=False,
        error_score="raise",        # Surface errors rather than silently skipping.
    )

    print("Starting XGBoost MAE-focused Tuning V2 (absolute-error objective)...", flush=True)
    print(f"Training rows: {len(X_train)}; validation rows: {len(X_val)}", flush=True)
    print(f"Tuning: {N_ITER} candidates x {CV_FOLDS} grouped folds = "
          f"{N_ITER * CV_FOLDS} CV fits (+ best-model refit)", flush=True)
    print("CV tuning uses training data only. Final test is NOT evaluated.", flush=True)

    start = perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    tuning_and_refit_seconds = perf_counter() - start

    # The external validation rows are scored ONLY AFTER choosing parameters.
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
        "experiment": "XGBoost Regressor - MAE-focused hyperparameter tuning V2",
        "task": "Predict ADR at booking creation",
        **metadata,
        "xgboost_version": xgboost.__version__,
        "model_objective": "reg:absoluteerror",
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
        "tuning_and_refit_seconds": round(tuning_and_refit_seconds, 2),
        "validation_prediction_seconds": round(validation_prediction_seconds, 2),
        "final_test_evaluated": False,
        "note": "Absolute-error objective; CV selects hyperparameters using training folds only. Repeated use of one validation set can bias comparisons. Final test untouched.",
    }

    if baseline is not None:
        baseline_metrics = baseline.get("validation_metrics", {})
        results["baseline_validation_metrics"] = baseline_metrics
        results["delta_vs_baseline_validation"] = {
            metric: round(validation_metrics[metric] - float(baseline_metrics[metric]), 4)
            for metric in ("MAE", "MSE", "RMSE", "R2")
            if metric in baseline_metrics
        }

    # Compare to earlier runs without changing or overwriting their files.
    for label, path in (
        ("previous_xgboost_tuned", PREVIOUS_TUNING_PATH),
        ("hist_gradient_boosting_v2", HGB_V2_RESULTS_PATH),
    ):
        if not path.is_file():
            continue
        other = json.loads(path.read_text(encoding="utf-8"))
        # Compare only results from the same data, features and train/val split.
        comparable_keys = ("dataset_sha256", "rows", "split_method", "random_seed", "input_features")
        if any(other.get(k) != metadata.get(k) for k in comparable_keys):
            raise ValueError(f"Cannot compare against {label}: dataset or splitting mismatch")
        other_metrics = other.get("validation_metrics", {})
        results[f"comparison_to_{label}"] = {
            "reference_validation_metrics": other_metrics,
            "delta_v2_minus_reference": {
                metric: round(validation_metrics[metric] - float(other_metrics[metric]), 4)
                for metric in ("MAE", "MSE", "RMSE", "R2")
                if metric in other_metrics
            },
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
