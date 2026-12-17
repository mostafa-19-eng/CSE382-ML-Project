import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.regression.hybrid_residual_model import (
    CORRECTION_WEIGHT,
    add_base_prediction,
    build_residual_model,
    generate_oof_voting_predictions,
)
from src.regression.random_forest_baseline import DATA_PATH, load_regression_splits
from src.regression.regressionbaseline import FEATURES, RANDOM_SEED, TARGET
from src.regression.voting_regressor import (
    V3_FEATURES,
    build_voter,
    load_tuned_results,
    metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase2" / "final_test_regression.json"

MODEL_NAMES = (
    "Random Forest",
    "XGBoost",
    "HistGradientBoosting",
    "VotingRegressor",
    "Hybrid Residual",
)


def load_final_test_data():
    X_train, X_val, _, _, metadata = load_regression_splits()
    dataset_path = Path(DATA_PATH)

    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Dataset differs from the original model experiments")
    if metadata["input_features"] != list(FEATURES):
        raise ValueError("Original 20-feature split configuration has changed")

    df = pd.read_csv(dataset_path)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    if y.isna().any():
        raise ValueError("ADR contains missing targets")

    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    development_idx, test_idx = next(outer.split(X, y, groups))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_local, val_local = next(inner.split(
        X.iloc[development_idx], y.iloc[development_idx], groups[development_idx]
    ))
    train_idx = development_idx[train_local]
    val_idx = development_idx[val_local]

    if not np.array_equal(X_train.index.to_numpy(), train_idx):
        raise ValueError("Training split differs from the original experiments")
    if not np.array_equal(X_val.index.to_numpy(), val_idx):
        raise ValueError("Validation split differs from the original experiments")
    if len(test_idx) != metadata["rows"]["reserved_final_test_not_evaluated"]:
        raise ValueError("Final test size differs from the reserved test set")
    if set(groups[development_idx]).intersection(groups[test_idx]):
        raise ValueError("20-feature groups overlap between development and final test")

    return (
        X.iloc[development_idx],
        y.iloc[development_idx],
        X.iloc[test_idx],
        y.iloc[test_idx],
        metadata,
    )


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Final test results already exist: {OUTPUT_PATH}. "
            "Do not rerun the held-out test to choose or tune models."
        )

    X_dev, y_dev, X_test, y_test, metadata = load_final_test_data()
    experiments = load_tuned_results(metadata)

    print("Training hybrid residual correction (OOF)...", flush=True)
    oof_base = generate_oof_voting_predictions(experiments, X_dev, y_dev)
    residual_model = build_residual_model()
    residual_model.fit(
        add_base_prediction(X_dev, oof_base),
        y_dev.to_numpy(dtype=float) - oof_base,
    )

    print("Fitting final regression models on training + validation...", flush=True)
    voter = build_voter(experiments)
    voter.fit(X_dev, y_dev)

    print("Evaluating the reserved final test...", flush=True)
    predictions = {
        "Random Forest": voter.named_estimators_["random_forest_tuned_v1"].predict(X_test),
        "XGBoost": voter.named_estimators_["xgboost_tuned_v3"].predict(X_test),
        "HistGradientBoosting": voter.named_estimators_["hist_gradient_boosting_tuned_v1"].predict(X_test),
    }
    voting_predictions = voter.predict(X_test)
    predictions["VotingRegressor"] = voting_predictions
    residual_predictions = residual_model.predict(
        add_base_prediction(X_test, voting_predictions)
    )
    predictions["Hybrid Residual"] = (
        voting_predictions + CORRECTION_WEIGHT * residual_predictions
    )

    full_metrics = {
        name: metrics(y_test, predictions[name]) for name in MODEL_NAMES
    }

    dev_hashes = set(
        pd.util.hash_pandas_object(X_dev[V3_FEATURES], index=False).to_numpy()
    )
    test_hashes = pd.util.hash_pandas_object(
        X_test[V3_FEATURES], index=False
    ).to_numpy()
    overlap_free = np.asarray([hash_value not in dev_hashes for hash_value in test_hashes])
    if int(overlap_free.sum()) < 2:
        raise ValueError("Too few overlap-free test rows for the diagnostic")

    overlap_free_metrics = {
        name: metrics(y_test.iloc[overlap_free], predictions[name][overlap_free])
        for name in MODEL_NAMES
    }

    result = {
        "experiment": "One-time held-out final regression evaluation",
        "task": "Predict ADR at booking creation",
        "dataset": metadata["dataset"],
        "dataset_sha256": metadata["dataset_sha256"],
        "split_method": metadata["split_method"],
        "random_seed": RANDOM_SEED,
        "split_grouping_features": list(FEATURES),
        "development_rows_train_plus_validation": int(len(X_dev)),
        "final_test_rows": int(len(X_test)),
        "selected_final_model_before_test": "Hybrid Residual",
        "model_versions": {
            "Random Forest": "RF tuned V1",
            "XGBoost": "XGBoost tuned V3 (without Country)",
            "HistGradientBoosting": "HGB tuned V1",
            "VotingRegressor": "Equal-weight voting of three tuned models",
            "Hybrid Residual": "VotingRegressor + OOF residual correction",
        },
        "hybrid_residual_correction_weight": CORRECTION_WEIGHT,
        "final_test_metrics": full_metrics,
        "final_test_19_feature_overlap_rows": int((~overlap_free).sum()),
        "final_test_19_feature_overlap_free_rows": int(overlap_free.sum()),
        "final_test_overlap_free_metrics": overlap_free_metrics,
        "final_test_evaluated": True,
        "note": (
            "All five models use the same held-out test rows. Tuned models were "
            "refitted on train+validation without new hyperparameter search. "
            "The hybrid was selected using validation before the test. "
            "Individual and voting scores are reported for documentation, "
            "not for choosing or tuning a new final model. "
            "The overlap-free scores diagnose input matches introduced by "
            "dropping Country from the XGBoost/residual inputs."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"\nFinal test ({len(X_test)} rows)")
    print(f"{'Model':<23} {'MAE':>10} {'MSE':>12} {'RMSE':>10} {'R2':>9}")
    for name in MODEL_NAMES:
        score = full_metrics[name]
        print(
            f"{name:<23} {score['MAE']:>10.4f} {score['MSE']:>12.4f} "
            f"{score['RMSE']:>10.4f} {score['R2']:>9.4f}"
        )

    print(f"\nSaved: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
