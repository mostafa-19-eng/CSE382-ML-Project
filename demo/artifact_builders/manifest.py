"""Per-task manifests. Only load trusted locally generated joblib files."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path("artifacts")
DATA = Path("data/H2_cleaned_deduplicated.csv")
NAMES = {"regression": ["final_bundle"], "classification": ["dt", "mlp", "hgb"],
         "clustering": ["kmeans"], "transformations": ["pca_95", "lda"]}
SOURCES = {
    "regression": ["random_forest_tuning", "xgboost_tuning", "hist_gradient_boosting_tuning",
                   "voting_regressor", "hybrid_residual_model", "final_test_regression"],
    "classification": [f"classification_{name}_tuning" for name in NAMES["classification"]],
    "transformations": ["pca_comparison", "lda_comparison"],
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(task):
    files = [Path("outputs/phase2") / (s + ".json") for s in SOURCES.get(task, [])]
    if task == "clustering":
        files = [Path("outputs/clustering/phase2") / f for f in
                 ("comparison.csv", "cluster_assignments.csv", "results.json")]
    libs = ["scikit-learn", "xgboost", "numpy", "pandas", "scipy", "joblib", "threadpoolctl"]
    return {"task": task, "format": 1, "python": platform.python_version(),
            "versions": {lib: version(lib) for lib in libs},
            "dataset": str(DATA), "sha256": checksum(DATA),
            "lf_sha256": hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "experiments": {str(f): checksum(f) for f in files}}


def validate(folder, task):
    path = folder / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m scripts.build_artifacts --task {task}")
    info = json.loads(path.read_text())
    if info["provenance"] != provenance(task):
        raise ValueError(f"{task} environment, dataset or experiment changed")
    expected = {n + ext for n in NAMES[task] for ext in (".joblib", ".npz")}
    if set(info["files"]) != expected:
        raise ValueError("Incomplete artifact manifest")
    for name, sha in info["files"].items():
        if checksum(folder / name) != sha:
            raise ValueError(f"Checksum mismatch for {name}")
    return info


def describe(name, obj, X):
    import numpy as np
    result = {"features": list(X.columns), "rows": len(X), "seed": 42,
              "index_sha256": hashlib.sha256(X.index.to_numpy(dtype="<i8").tobytes()).hexdigest(),
              "dtypes": X.dtypes.astype(str).to_dict()}
    if name == "final_bundle":
        from src.regression import voting_regressor as v
        models = {**obj["voter"].named_estimators_, "residual": obj["residual"]}
        result.update(partition="grouped development", capabilities=["predict"],
                      default="hybrid", oof_folds=3, weight=obj["weight"],
                      weights=obj["voter"].weights, xgb_features=v.V3_FEATURES,
                      residual_features=v.V3_FEATURES + ["BasePrediction"])
    else:
        models = {name: obj}
        if name == "kmeans":
            result.update(partition="full unsupervised", capabilities=["assign_cluster"],
                          historical_labels=obj.historical_labels_)
        elif name in NAMES["transformations"]:
            result.update(partition="stratified 64% train", capabilities=["transform"])
        else:
            result.update(partition="stratified 64% train" if name == "hgb" else "stratified 80% train",
                          historical_evaluation="validation" if name == "hgb" else "test",
                          capabilities=["predict", "predict_proba"])
    result["parameters"] = {k: m.steps[-1][1].get_params(deep=False) for k, m in models.items()}
    # XGBoost represents its default missing value as NaN.
    return json.loads(json.dumps(result, default=str), parse_constant=str)
