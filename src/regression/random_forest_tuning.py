import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.regression.random_forest_baseline import load_regression_splits
from src.regression.regressionbaseline import RANDOM_SEED, build_adr_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "random_forest_tuning.json"

# Every value is a candidate, NOT a result. The search will select the winner.
PARAM_DISTRIBUTIONS = {
    "regressor__n_estimators": [60, 100, 150],
    "regressor__max_depth": [12, 20, None],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": [0.5, 1.0],
}
N_ITER = 8
CV_FOLDS = 3
SCORING = "neg_mean_absolute_error"


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()

    # Group exact matches in the 20 regression input features together.
    # This prevents identical feature vectors spanning CV training/validation.
    groups = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    cv = GroupKFold(n_splits=CV_FOLDS)

    pipeline = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("regressor", RandomForestRegressor(
            random_state=RANDOM_SEED,
            n_jobs=2,  # Keep CPU use controlled on a laptop.
        )),
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,  # Avoid nested parallelism (RF itself uses 2 jobs).
        refit=True,
        random_state=RANDOM_SEED,
        return_train_score=False,
        error_score="raise",
        verbose=2,
    )

    print(f"Training rows: {len(X_train)}; validation rows: {len(X_val)}", flush=True)
    print(f"Tuning: {N_ITER} candidate settings x {CV_FOLDS} CV folds", flush=True)
    print("Final test set is reserved; it is NOT evaluated.", flush=True)

    start = perf_counter()
    search.fit(X_train, y_train, groups=groups)
    tuning_seconds = perf_counter() - start

    start = perf_counter()
    predictions = search.best_estimator_.predict(X_val)
    prediction_seconds = perf_counter() - start
    mse = float(mean_squared_error(y_val, predictions))

    # Best MAE is chosen strictly from CV on training rows, not from validation.
    results = {
        "experiment": "Random Forest Regressor - hyperparameter tuned",
        "task": "Predict ADR at booking creation",
        **metadata,
        "preprocessing": "Person C Milestone 1: training-fold-only imputation, encoding, month transform and scaling",
        "search": {
            "method": "RandomizedSearchCV",
            "cv": "GroupKFold",
            "cv_folds": CV_FOLDS,
            "n_iter": N_ITER,
            "scoring": SCORING,
            "search_space": PARAM_DISTRIBUTIONS,
            "best_params": search.best_params_,
            "best_cv_MAE": round(float(-search.best_score_), 4),
            "best_cv_MAE_std_across_folds": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        },
        "validation_metrics": {
            "MAE": round(float(mean_absolute_error(y_val, predictions)), 4),
            "MSE": round(mse, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2": round(float(r2_score(y_val, predictions)), 4),
        },
        "tuning_and_refit_seconds": round(tuning_seconds, 2),
        "validation_prediction_seconds": round(prediction_seconds, 2),
        "final_test_evaluated": False,
        "note": "Choose hyperparameters by training-only grouped CV. The reserved final test is never evaluated here.",
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
