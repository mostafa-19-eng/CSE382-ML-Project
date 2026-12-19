"""Inference for the final classifier (HistGradientBoosting), for the team application.

    from src.classification_inference import predict_cancellation
    predict_cancellation({"LeadTime": 120, "Adults": 2, ...})

    python -m src.classification_inference --train   # rebuild the model file in artifacts/
    python -m src.classification_inference --demo    # predict one real booking
"""
import argparse
import json
from functools import lru_cache

import joblib
import pandas as pd

from src.classification_common import ARTIFACT_DIR, OUT_DIR, load_splits

MODEL_PATH = ARTIFACT_DIR / "classification_hgb_tuned.joblib"
LABELS = {0: "Not canceled", 1: "Canceled"}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run: python -m src.classification_inference --train")
    return joblib.load(MODEL_PATH)


def _used_columns(pre):
    cols = []
    for name, _, c in pre.transformers_:
        if name != "remainder":
            cols.extend([c] if isinstance(c, str) else list(c))
    return cols


def predict_cancellation(record):
    """record: dict of raw booking fields (same names as the dataset columns).

    Returns {"prediction": 0/1, "label": str, "cancel_probability": float}.
    Extra keys (including IsCanceled) are ignored.
    """
    model = load_model()
    pre = model.named_steps["pre"]
    row = dict(record)
    if "TotalGuests" not in row and {"Adults", "Children", "Babies"} <= row.keys():
        row["TotalGuests"] = row["Adults"] + row["Children"] + row["Babies"]
    missing = [c for c in _used_columns(pre) if c not in row]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    X = pd.DataFrame([row]).reindex(columns=list(pre.feature_names_in_))
    probability = float(model.predict_proba(X)[0, 1])
    prediction = int(model.predict(X)[0])
    return {"prediction": prediction, "label": LABELS[prediction],
            "cancel_probability": probability}


def train():
    """Refit the selected model with its tuned parameters on the same training rows."""
    from src.classification_model3 import MODELS, new_pipeline
    best = json.loads((OUT_DIR / "classification_hgb_tuning.json").read_text())["best_params"]
    X_train, _, _, y_train, _, _ = load_splits()
    model = new_pipeline(MODELS["hgb"]).set_params(**best)
    model.fit(X_train, y_train)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


def demo():
    _, X_val, _, _, y_val, _ = load_splits()
    record = X_val.iloc[0].to_dict()
    print("Actual:", LABELS[int(y_val.iloc[0])])
    print("Predicted:", predict_cancellation(record))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.train:
        train()
    if args.demo:
        demo()


if __name__ == "__main__":
    main()