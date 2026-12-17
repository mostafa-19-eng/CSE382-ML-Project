"""Verify only training inputs and historical unsupervised memberships."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import manifest as meta


def training_frame(name):
    if name == "final_bundle":
        from .regression import load_final_test_data
        return load_final_test_data()[0]
    if name == "kmeans":
        from .clustering import inputs
        return inputs()
    from .classification import training
    return training(name if name in ("dt", "mlp") else "hgb")[0]


def categories(pre, X, group):
    columns = next(cols for key, _, cols in pre.transformers_ if key == group)
    encoder = pre.named_transformers_[group].steps[-1][1]
    for col, learned in zip(columns, encoder.categories_):
        np.testing.assert_array_equal(np.sort(X[col].unique()), learned)
        display = {str(v).strip(): v for v in learned}
        if len(display) != len(learned):
            raise ValueError(f"Ambiguous labels in {col}")
        np.testing.assert_array_equal([display[str(v).strip()] for v in learned], learned)


def check(name, model, X):
    sample = X.iloc[:16].copy()
    if name == "final_bundle":
        from .regression import predictions, voting
        if len(X) != 41748 or list(X) != voting.FEATURES or model["weight"] != 0.5:
            raise ValueError("Unexpected development split, schema or weight")
        history = json.loads(Path("outputs/phase2/hybrid_residual_model.json").read_text())
        if (history["oof_folds"] != 3 or history["correction_weight"] != model["weight"]
                or history["oof_grouping_features"] != voting.V3_FEATURES
                or model["voter"].weights != [1, 1, 1]):
            raise ValueError("Hybrid or voting configuration changed")
        for key, member in model["voter"].named_estimators_.items():
            params = json.loads(voting.SOURCES[key].read_text())["search"]["best_params"]
            if any(member.get_params()[k] != v for k, v in params.items()):
                raise ValueError(f"Changed parameters for {key}")
            pre = member[0]
            selected = {c for k, _, cols in pre.transformers if k != "remainder" for c in cols}
            expected = voting.V3_FEATURES if key.startswith("xgboost") else voting.FEATURES
            if selected != set(expected):
                raise ValueError(key)
            categories(pre, X, "cat")
        categories(model["residual"][0], X, "cat")
        values = predictions(model, sample)
        single = predictions(model, sample.iloc[:1])
        for key, output in values.items():
            np.testing.assert_allclose(single[key], output[:1], rtol=1e-8)
        np.testing.assert_allclose(values["voting"], np.mean(
            [values[k] for k in voting.SOURCES], axis=0), rtol=1e-10)
        augmented = sample[voting.V3_FEATURES].assign(BasePrediction=values["voting"])
        np.testing.assert_allclose(values["hybrid"], values["voting"] +
                                   0.5 * model["residual"].predict(augmented))
        return values
    if name == "kmeans":
        from .clustering import mapping
        labels = model.predict(X)
        np.testing.assert_array_equal(model.predict(sample.iloc[:1]), labels[:1])
        if mapping(labels) != model.historical_labels_:
            raise ValueError("Cluster mapping changed")
        print(f"All {len(labels)} assignments verified, label map {model.historical_labels_}")
        return dict(label=labels[:16])
    from .classification import booking_features
    categories(model[0], X, "cat")
    pd.testing.assert_frame_equal(booking_features(sample.drop(columns="TotalGuests"))[sample.columns], sample)
    if name in meta.NAMES["transformations"]:
        Z = model.transform(sample)
        if Z.shape != (16, 28 if name == "pca_95" else 1):
            raise ValueError("Unexpected representation size")
        return dict(transformed=Z)
    record = json.loads(Path(f"outputs/phase2/classification_{name}_tuning.json").read_text())
    params = model.get_params()
    for key, value in record["best_params"].items():
        if json.loads(json.dumps(params[key])) != value:
            raise ValueError(f"Changed parameter {key}")
    label, p = model.predict(sample), model.predict_proba(sample)
    one = booking_features(sample.iloc[:1].drop(columns="TotalGuests"))[sample.columns]
    np.testing.assert_array_equal(model.predict(one), label[:1])
    np.testing.assert_allclose(model.predict_proba(one), p[:1], atol=1e-10)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_array_equal(label, model.classes_[p.argmax(axis=1)])
    np.testing.assert_allclose(p.sum(axis=1), 1)
    if p.shape != (16, 2) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probabilities")
    return dict(label=label, probabilities=p)


def inspect_model(folder, name):
    obj = joblib.load(folder / (name + ".joblib"))
    X = training_frame(name)
    actual = check(name, obj, X)
    with np.load(folder / (name + ".npz")) as reference:
        if set(actual) != set(reference.files):
            raise ValueError("Unexpected outputs")
        for key, values in actual.items():
            np.testing.assert_equal(np.isfinite(values).all(), True)
            np.testing.assert_allclose(values, reference[key], rtol=1e-9, atol=1e-10)
    print(f"PASS {name}: {len(X)} rows, {len(X.columns)} inputs, 16 reload checks per output", flush=True)
    return meta.describe(name, obj, X)


def verify(task, folder):
    info = meta.validate(folder, task)
    for name in meta.NAMES[task]:
        if inspect_model(folder, name) != info["models"][name]:
            raise ValueError(f"Metadata mismatch for {name}")
