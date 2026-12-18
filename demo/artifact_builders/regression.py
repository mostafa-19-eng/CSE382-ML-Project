"""Fit only the development models from the original final evaluation."""
from src.regression.final_test_regression import load_final_test_data
from src.regression import hybrid_residual_model as hybrid
from src.regression import voting_regressor as voting


def build():
    X, y, _, _, metadata = load_final_test_data()
    experiments = voting.load_tuned_results(metadata)
    print("Generating grouped out-of-fold predictions", flush=True)
    oof = hybrid.generate_oof_voting_predictions(experiments, X, y)
    residual = hybrid.build_residual_model().fit(
        hybrid.add_base_prediction(X, oof), y.to_numpy(dtype=float) - oof)
    print("Fitting development voter", flush=True)
    voter = voting.build_voter(experiments).fit(X, y)
    return {"voter": voter, "residual": residual, "weight": hybrid.CORRECTION_WEIGHT}, X


def predictions(bundle, X):
    voter = bundle["voter"]
    X = X[voting.FEATURES]
    base = voter.predict(X)
    values = {name: model.predict(X[voting.V3_FEATURES] if name.startswith("xgboost") else X)
              for name, model in voter.named_estimators_.items()}
    correction = bundle["residual"].predict(hybrid.add_base_prediction(X, base))
    return dict(values, voting=base, hybrid=base + bundle["weight"] * correction)
