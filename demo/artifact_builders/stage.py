"""Private build step. Keep independent reference outputs for round-trip checks."""
import joblib
import numpy as np


def save(folder, name, obj, X):
    sample = X.iloc[:16].copy()
    if name == "final_bundle":
        from src.regression.hybrid_residual_model import add_base_prediction
        voter = obj["voter"]
        ref = {k: m.predict(sample) for k, m in voter.named_estimators_.items()}
        base = voter.predict(sample)
        ref.update(voting=base, hybrid=base + 0.5 * obj["residual"].predict(
            add_base_prediction(sample, base)))
    elif name in ("pca_95", "lda"):
        ref = dict(transformed=obj.transform(sample))
    elif hasattr(obj, "predict_proba"):
        ref = dict(label=obj.predict(sample), probabilities=obj.predict_proba(sample))
    elif hasattr(obj, "predict"):
        ref = dict(label=obj.predict(sample))
    else:
        raise ValueError(name)
    with (folder / (name + ".joblib")).open("xb") as stream:
        joblib.dump(obj, stream, compress=1)
    np.savez(folder / (name + ".npz"), **ref)
