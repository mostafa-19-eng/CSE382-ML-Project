
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.regression.hist_gradient_boosting_tuning import to_dense_array
from src.regression.random_forest_baseline import load_regression_splits
from src.regression.regressionbaseline import FEATURES, RANDOM_SEED, build_adr_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase2"
RESULTS_PATH = OUTPUT_DIR / "voting_regressor.json"

SOURCES = {
    "random_forest_tuned_v1": OUTPUT_DIR / "random_forest_tuning.json",
    "xgboost_tuned_v3": OUTPUT_DIR / "xgboost_tuning.json",
    "hist_gradient_boosting_tuned_v1": OUTPUT_DIR / "hist_gradient_boosting_tuning.json",
}

EXPECTED_EXPERIMENTS = {
    "random_forest_tuned_v1": "Random Forest Regressor - hyperparameter tuned",
    "xgboost_tuned_v3": "XGBoost Regressor - MAE-focused hyperparameter tuning V3 (no Country)",
    "hist_gradient_boosting_tuned_v1": "HistGradientBoosting Regressor - hyperparameter tuned",
}

V3_FEATURES = [feature for feature in FEATURES if feature != "Country"]


def load_tuned_results(metadata):
    experiments = {}

    # bnt2aked en el tuning results compatible m3 el data
    for name, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing tuning results: {path.relative_to(PROJECT_ROOT)}")

        experiment = json.loads(path.read_text(encoding="utf-8"))
        if experiment.get("experiment") != EXPECTED_EXPERIMENTS[name]:
            raise ValueError(f"Unexpected experiment in {path.name}")
        if not experiment.get("search", {}).get("best_params"):
            raise ValueError(f"Missing best_params in {path.name}")

        # Use each member's tuned parameters, but refit all models on our training split.
        for key in ("rows", "split_method", "random_seed"):
            if experiment.get(key) != metadata.get(key):
                raise ValueError(f"Incompatible {key} in {path.name}")
        if name != "hist_gradient_boosting_tuned_v1":
            if experiment.get("dataset_sha256") != metadata.get("dataset_sha256"):
                raise ValueError(f"Dataset mismatch in {path.name}")

        expected_features = V3_FEATURES if name == "xgboost_tuned_v3" else list(FEATURES)
        if experiment.get("input_features") != expected_features:
            raise ValueError(f"Feature list mismatch in {path.name}")
        if name == "xgboost_tuned_v3":
            if experiment.get("split_grouping_features") != list(FEATURES):
                raise ValueError("XGBoost V3 must use the original split")
            if experiment.get("model_objective") != "reg:absoluteerror":
                raise ValueError("XGBoost V3 must use reg:absoluteerror")

        experiments[name] = experiment
    return experiments


def tuned_params(experiment):
    best = experiment["search"]["best_params"]
    if any(not key.startswith("regressor__") for key in best):
        raise ValueError("Unexpected hyperparameter names")

    # bnshel regressor__ 3shan n3ady el params lel model
    return {key[len("regressor__"):]: value for key, value in best.items()}


def build_voter(experiments):
    rf = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("regressor", RandomForestRegressor(
            **tuned_params(experiments["random_forest_tuned_v1"]),
            random_state=RANDOM_SEED,
            n_jobs=2,
        )),
    ])

    # XGBoost bs elly byshel Country mn el features
    xgb_preprocessor = build_adr_preprocessor()
    xgb_preprocessor.transformers = [
        (name, transformer, [column for column in columns if column != "Country"])
        for name, transformer, columns in xgb_preprocessor.transformers
    ]
    xgb = Pipeline([
        ("preprocessor", xgb_preprocessor),
        ("regressor", XGBRegressor(
            **tuned_params(experiments["xgboost_tuned_v3"]),
            objective="reg:absoluteerror",
            random_state=RANDOM_SEED,
            n_jobs=2,
            verbosity=0,
        )),
    ])

    # HGB by7tag dense data b3d el preprocessing
    hist = Pipeline([
        ("preprocessor", build_adr_preprocessor()),
        ("to_dense", FunctionTransformer(to_dense_array, validate=False)),
        ("regressor", HistGradientBoostingRegressor(
            **tuned_params(experiments["hist_gradient_boosting_tuned_v1"]),
            random_state=RANDOM_SEED,
        )),
    ])

    # bn5od average el predictions mn el 3 models b equal weights
    return VotingRegressor(
        estimators=[
            ("random_forest_tuned_v1", rf),
            ("xgboost_tuned_v3", xgb),
            ("hist_gradient_boosting_tuned_v1", hist),
        ],
        weights=[1, 1, 1],
        n_jobs=1,
    )


def metrics(y_true, predictions):
    mse = float(mean_squared_error(y_true, predictions))
    return {
        "MAE": round(float(mean_absolute_error(y_true, predictions)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_true, predictions)), 4),
    }


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    experiments = load_tuned_results(metadata)
    voter = build_voter(experiments)

    start = perf_counter()

    # bn3eed training el 3 models b a7san hyperparameters
    voter.fit(X_train, y_train)
    training_seconds = round(perf_counter() - start, 2)

    predictions = voter.predict(X_val)
    validation_metrics = metrics(y_val, predictions)

    # bn7seb overlap 3la el 19 features bta3 XGBoost
    train_hashes = set(pd.util.hash_pandas_object(X_train[V3_FEATURES], index=False).to_numpy())
    validation_hashes = pd.util.hash_pandas_object(X_val[V3_FEATURES], index=False).to_numpy()
    no_overlap = np.asarray([row_hash not in train_hashes for row_hash in validation_hashes])
    if no_overlap.sum() < 2:
        raise ValueError("Not enough overlap-free validation rows")

    results = {
        "experiment": "VotingRegressor V2 - equal weights with XGBoost Tuned V3",
        "task": "Predict ADR at booking creation",
        **metadata,
        "model_versions": list(SOURCES),
        "weights": [1, 1, 1],
        "xgboost_v3_input_features": V3_FEATURES,
        "source_result_files": {
            name: str(path.relative_to(PROJECT_ROOT)) for name, path in SOURCES.items()
        },
        "member_hist_note": (
            "Member HGB V1 parameters transferred from GitHub and refitted on "
            "this training split; original scores from a different dataset are not compared."
        ),
        "validation_metrics": validation_metrics,
        "validation_rows_with_19_feature_train_overlap": int((~no_overlap).sum()),
        "validation_metrics_without_overlap": metrics(
            y_val.iloc[no_overlap], predictions[no_overlap]
        ),
        "training_seconds": training_seconds,
        "final_test_evaluated": False,
        "note": "Final test untouched; repeated validation use means scores are exploratory.",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    for key in ("MAE", "MSE", "RMSE", "R2"):
        print(f"{key}: {validation_metrics[key]}")


if __name__ == "__main__":
    main()
