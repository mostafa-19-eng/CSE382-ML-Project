
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.regression.hist_gradient_boosting_tuning import to_dense_array
from src.regression.random_forest_baseline import load_regression_splits
from src.regression.regressionbaseline import RANDOM_SEED, build_adr_preprocessor
from src.regression.voting_regressor import (
    V3_FEATURES,
    build_voter,
    load_tuned_results,
    metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase2" / "hybrid_residual_model.json"

OOF_FOLDS = 3
CORRECTION_WEIGHT = 0.5
BASE_PREDICTION_COLUMN = "BasePrediction"


def build_residual_model():
    preprocessor = build_adr_preprocessor()

    # bnshil Country w bnzawed BasePrediction lel numerical
    preprocessor.transformers = [
        (
            name,
            transformer,
            [column for column in columns if column != "Country"]
            + ([BASE_PREDICTION_COLUMN] if name == "num" else []),
        )
        for name, transformer, columns in preprocessor.transformers
    ]

    return Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(to_dense_array, validate=False)),
        ("regressor", HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=15,
            learning_rate=0.04,
            min_samples_leaf=50,
            l2_regularization=20.0,
            early_stopping=False,
            random_state=RANDOM_SEED,
        )),
    ])


def add_base_prediction(features, predictions):
    # bnzawed prediction el voting ka feature gdeeda
    result = features[V3_FEATURES].copy()
    result[BASE_PREDICTION_COLUMN] = np.asarray(predictions, dtype=float)
    return result


def generate_oof_voting_predictions(experiments, X_train, y_train):
    # bn2asem el train 3 folds 3la asas el 19 features
    groups = pd.util.hash_pandas_object(
        X_train[V3_FEATURES], index=False
    ).to_numpy()
    splitter = GroupKFold(n_splits=OOF_FOLDS)
    predictions = np.full(len(X_train), np.nan, dtype=float)

    # kol fold byetwa2a3 mn model matdrbsh 3la nafs el rows
    for train_indices, holdout_indices in splitter.split(X_train, y_train, groups):
        fold_voter = build_voter(experiments)
        fold_voter.fit(X_train.iloc[train_indices], y_train.iloc[train_indices])
        predictions[holdout_indices] = fold_voter.predict(X_train.iloc[holdout_indices])

    if not np.isfinite(predictions).all():
        raise RuntimeError("OOF voting predictions are missing or non-finite")
    return predictions


def without_train_overlap(X_train, X_val):
    # bnshof el validation rows elly malhash overlap m3 el train
    train_hashes = set(
        pd.util.hash_pandas_object(X_train[V3_FEATURES], index=False).to_numpy()
    )
    validation_hashes = pd.util.hash_pandas_object(
        X_val[V3_FEATURES], index=False
    ).to_numpy()
    return np.asarray([row_hash not in train_hashes for row_hash in validation_hashes])


def main():
    X_train, X_val, y_train, y_val, metadata = load_regression_splits()
    experiments = load_tuned_results(metadata)

    oof_predictions = generate_oof_voting_predictions(experiments, X_train, y_train)

    # residual = el ADR el 7a2e2y - prediction el voting
    residual_targets = y_train.to_numpy(dtype=float) - oof_predictions

    # el residual model byet3alem yetwa2a3 el error
    residual_model = build_residual_model()
    residual_model.fit(add_base_prediction(X_train, oof_predictions), residual_targets)

    voting_model = build_voter(experiments)
    voting_model.fit(X_train, y_train)
    voting_predictions = voting_model.predict(X_val)
    predicted_residuals = residual_model.predict(
        add_base_prediction(X_val, voting_predictions)
    )

    # el final prediction = voting + nos el predicted residual
    final_predictions = voting_predictions + CORRECTION_WEIGHT * predicted_residuals

    validation_metrics = metrics(y_val, final_predictions)
    overlap_free = without_train_overlap(X_train, X_val)
    if overlap_free.sum() < 2:
        raise ValueError("Too few overlap-free validation rows")

    results = {
        "experiment": "Hybrid residual regression model",
        "task": "Predict ADR at booking creation",
        **metadata,
        "base_model": "VotingRegressor (RF tuned, XGBoost V3, HGB tuned)",
        "residual_model": "HistGradientBoostingRegressor",
        "oof_folds": OOF_FOLDS,
        "oof_grouping_features": V3_FEATURES,
        "correction_weight": CORRECTION_WEIGHT,
        "residual_model_features": V3_FEATURES + [BASE_PREDICTION_COLUMN],
        "validation_metrics": validation_metrics,
        "validation_metrics_without_overlap": metrics(
            y_val.iloc[overlap_free], final_predictions[overlap_free]
        ),
        "validation_rows_without_overlap": int(overlap_free.sum()),
        "validation_rows_with_19_feature_train_overlap": int((~overlap_free).sum()),
        "final_test_evaluated": False,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    for key in ("MAE", "MSE", "RMSE", "R2"):
        print(f"{key}: {validation_metrics[key]}")


if __name__ == "__main__":
    main()
