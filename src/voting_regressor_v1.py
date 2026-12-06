import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import xgboost
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.hist_gradient_boosting_tuning import to_dense_array
from src.random_forest_baseline import load_regression_splits
from src.regressionbaseline import RANDOM_SEED, build_adr_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase2"
RESULTS_PATH = OUTPUT_DIR / "voting_regressor_v1.json"

SOURCES = {
    "random_forest_tuned_v1": OUTPUT_DIR / "random_forest_tuning.json",
    "xgboost_tuned_v2": OUTPUT_DIR / "xgboost_tuning_v2.json",
    "hist_gradient_boosting_tuned_v1": OUTPUT_DIR / "hist_gradient_boosting_tuning.json",
}

EXPECTED_EXPERIMENTS = {
    "random_forest_tuned_v1": "Random Forest Regressor - hyperparameter tuned",
    "xgboost_tuned_v2": "XGBoost Regressor - MAE-focused hyperparameter tuning V2",
    "hist_gradient_boosting_tuned_v1": "HistGradientBoosting Regressor - hyperparameter tuned",
}

COMPARABILITY_KEYS = (
    "dataset_sha256", "rows", "split_method", "random_seed", "input_features"
)


def load_existing_experiments(metadata):
   
    experiments = {}
    uncomparable_sources = {}
    for name, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Required tuning result not found: {path.relative_to(PROJECT_ROOT)}\n"
                "Restore/download the existing JSON first; do not rerun tuning "
                "or guess its best hyperparameters."
            )

        experiment = json.loads(path.read_text(encoding="utf-8"))
        expected_name = EXPECTED_EXPERIMENTS[name]
        if experiment.get("experiment") != expected_name:
            raise ValueError(
                f"Wrong model/version in {path.name}: "
                f"expected {expected_name!r}, got {experiment.get('experiment')!r}"
            )
        mismatches = {
            key: {"source_value": experiment.get(key),
                  "current_value": metadata.get(key)}
            for key in COMPARABILITY_KEYS
            if experiment.get(key) != metadata.get(key)
        }
        if mismatches:
            # The member's Hist V1 hyperparameters can be transferred and
            # refitted here, but their old scores belong to a different run.
            if name != "hist_gradient_boosting_tuned_v1":
                raise ValueError(
                    f"Cannot combine {path.name}: "
                    f"{', '.join(mismatches)} differs from current data/split."
                )
            if "input_features" in mismatches:
                raise ValueError(
                    "HistGradientBoosting member JSON uses a different feature "
                    "list. Verify the training pipeline before transferring it."
                )
            uncomparable_sources[name] = mismatches
            print(
                "WARNING: Member HistGradientBoosting V1 results have different "
                "dataset/split metadata: " + ", ".join(mismatches) + ".",
                flush=True,
            )
            print(
                "Using that member's original best hyperparameters, but "
                "refitting on this project's CURRENT train split. "
                "The member's old validation scores are NOT comparable.",
                flush=True,
            )

        best_params = experiment.get("search", {}).get("best_params")
        if not isinstance(best_params, dict) or not best_params:
            raise ValueError(f"Missing best_params in {path.name}")

        if name == "xgboost_tuned_v2" and experiment.get("model_objective") != "reg:absoluteerror":
            raise ValueError("XGBoost V2 must use objective='reg:absoluteerror'.")
        experiments[name] = experiment

    return experiments, uncomparable_sources


def tuned_parameters(experiment):
    """Convert RandomizedSearchCV pipeline names into estimator parameters."""
    params = experiment["search"]["best_params"]
    prefix = "regressor__"
    if any(not key.startswith(prefix) for key in params):
        raise ValueError(f"Unexpected tuning parameter names: {list(params)}")
    return {key[len(prefix):]: value for key, value in params.items()}


def build_voter(experiments):
    """Each child pipeline learns its preprocessing using training rows only."""
    rf_params = tuned_parameters(experiments["random_forest_tuned_v1"])
    xgb_params = tuned_parameters(experiments["xgboost_tuned_v2"])
    hist_params = tuned_parameters(experiments["hist_gradient_boosting_tuned_v1"])

    rf_pipeline = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("regressor", RandomForestRegressor(
            **rf_params,
            random_state=RANDOM_SEED,
            n_jobs=2,
        )),
    ])

    xgb_pipeline = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("regressor", XGBRegressor(
            **xgb_params,
            objective="reg:absoluteerror",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )),
    ])

    hist_pipeline = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("to_dense", FunctionTransformer(to_dense_array, validate=False)),
        ("regressor", HistGradientBoostingRegressor(
            **hist_params,
            random_state=RANDOM_SEED,
            # V1 used the default squared_error loss and early_stopping='auto'.
        )),
    ])

    # Equal weights mean row-wise arithmetic mean of the three predictions.
    voter = VotingRegressor(
        estimators=[
            ("random_forest_tuned_v1", rf_pipeline),
            ("xgboost_tuned_v2", xgb_pipeline),
            ("hist_gradient_boosting_tuned_v1", hist_pipeline),
        ],
        weights=[1, 1, 1],
        n_jobs=1,  # Avoid training multiple expensive estimators simultaneously.
    )
    return voter


def regression_metrics(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    print("Starting Equal-Weight VotingRegressor V1...", flush=True)
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    experiments, uncomparable_sources = load_existing_experiments(metadata)
    voter = build_voter(experiments)

    print(
        f"Training: {len(X_train)} rows | validation: {len(X_val)} rows | "
        f"reserved final test: {metadata['rows']['reserved_final_test_not_evaluated']} rows",
        flush=True,
    )
    print(
        "Models: Random Forest tuned V1 + XGBoost tuned V2 + "
        "HistGradientBoosting tuned V1",
        flush=True,
    )
    print("Equal weights [1, 1, 1]; no new hyperparameter search.", flush=True)
    print("Only training is used for fitting; final test is untouched.", flush=True)

    started = perf_counter()
    voter.fit(X_train, y_train)
    fit_seconds = perf_counter() - started

    started = perf_counter()
    voting_predictions = voter.predict(X_val)
    prediction_seconds = perf_counter() - started
    voting_metrics = regression_metrics(y_val, voting_predictions)

    # Diagnosing diversity and checking component reproduction requires only
    # predictions on the same existing validation set, never extra fitting.
    base_metrics = {}
    base_historical_metrics = {}
    reproducibility_warnings = []
    individual_predictions = []

    for name, fitted_pipeline in voter.named_estimators_.items():
        predictions = fitted_pipeline.predict(X_val)
        individual_predictions.append(predictions)
        base_metrics[name] = regression_metrics(y_val, predictions)
        previous_metrics = experiments[name].get("validation_metrics", {})
        if name in uncomparable_sources:
            # Don't treat validation scores from another dataset as a baseline.
            base_historical_metrics[name] = None
            continue
        base_historical_metrics[name] = previous_metrics
        if "MAE" in previous_metrics:
            delta = abs(base_metrics[name]["MAE"] - float(previous_metrics["MAE"]))
            if delta > 0.05:
                reproducibility_warnings.append(
                    f"{name}: re-fitted MAE differs from earlier run by {delta:.4f}; "
                    "check library versions, source code and data."
                )

    expected_equal_mean = np.mean(np.vstack(individual_predictions), axis=0)
    if not np.allclose(voting_predictions, expected_equal_mean, rtol=1e-10, atol=1e-10):
        raise AssertionError("VotingRegressor output is not the equal-weight mean.")

    best_single_name = min(base_metrics, key=lambda key: base_metrics[key]["MAE"])
    best_single_mae = base_metrics[best_single_name]["MAE"]

    result = {
        "experiment": "VotingRegressor V1 - equal-weight ensemble of three tuned models",
        "task": "Predict ADR at booking creation",
        **metadata,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "method": "VotingRegressor - equal arithmetic mean of 3 ADR predictions",
        "model_versions": list(SOURCES.keys()),
        "weights": [1, 1, 1],
        "weight_selection": "Preselected equal weights; no validation-based tuning",
        "base_tuned_params": {
            name: tuned_parameters(experiments[name]) for name in SOURCES
        },
        "source_result_files": {
            name: str(path.relative_to(PROJECT_ROOT)) for name, path in SOURCES.items()
        },
        "member_hist_v1_code": "src/hist_gradient_boosting_tuning.py",
        "member_hist_v1_code_sha256": hashlib.sha256(
            (PROJECT_ROOT / "src" / "hist_gradient_boosting_tuning.py").read_bytes()
        ).hexdigest(),
        "source_metadata_mismatches_not_compared": uncomparable_sources,
        "original_validation_metrics_not_comparable": {
            name: experiments[name].get("validation_metrics", {})
            for name in uncomparable_sources
        },
        "hist_v1_parameter_transfer_note": (
            "Uses the other member's original HistGradientBoosting V1 "
            "best hyperparameters from GitHub JSON and imports their "
            "to_dense_array implementation. VotingRegressor refits the "
            "model on the current training data, without modifying their "
            "source code or JSON. Historical Hist scores from a different "
            "dataset must not be directly compared."
        ),
        "preprocessing": (
            "Each base model has its own training-only imputation, encoding, "
            "month transformation and scaling. HistGradientBoosting V1 "
            "also converts sparse features to dense."
        ),
        "validation_metrics": voting_metrics,
        "individual_model_validation_metrics_refitted": base_metrics,
        "individual_model_validation_metrics_previous_runs": base_historical_metrics,
        "best_individual_by_refitted_validation_MAE": best_single_name,
        "difference_voting_minus_best_individual_MAE": round(
            voting_metrics["MAE"] - best_single_mae, 4
        ),
        "training_seconds": round(fit_seconds, 2),
        "validation_prediction_seconds": round(prediction_seconds, 2),
        "reproducibility_warnings": reproducibility_warnings,
        "final_test_evaluated": False,
        "note": (
            "The ensemble refits the three fixed, previously tuned models on "
            "training rows only. Its external validation score is exploratory; "
            "multiple previous experiments viewed this same validation set. "
            "Reserved final test was not accessed."
        ),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
