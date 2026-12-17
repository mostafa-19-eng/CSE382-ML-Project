"""Only trusted local P1 files are eligible for deserialization."""
from functools import lru_cache
from importlib.metadata import version
import json
import platform
import joblib
from demo.registry import ROOT
from demo.artifact_builders.manifest import NAMES, DATA, checksum


class ArtifactError(RuntimeError):
    pass


def stamp(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


@lru_cache(maxsize=64)
def digest(path, revision):
    return checksum(path)


@lru_cache(maxsize=10)
def _load(path, revision, expected):
    if digest(path, revision) != expected:
        raise ValueError("artifact checksum mismatch")
    return joblib.load(path)


def load(entry):
    task, name = entry["task"], entry["artifact"]
    if name not in NAMES.get(task, ()):
        raise ArtifactError("No supported fitted artifact")
    folder = ROOT / "artifacts" / task
    path = folder / (name + ".joblib")
    manifest = folder / "manifest.json"
    try:
        if any(p.resolve() != p for p in (manifest, path)):
            raise ValueError("symbolic links are not trusted")
        info = json.loads(manifest.read_text())
        prov = info["provenance"]
        if (prov["task"] != task or prov["format"] != 1 or prov["python"] != platform.python_version()
                or any(version(k) != prov["versions"][k] for k in
                       ("numpy","pandas","joblib","scipy","scikit-learn","xgboost","threadpoolctl"))):
            raise ValueError("incompatible runtime or task")
        data = ROOT / DATA
        if prov["dataset"] != str(DATA) or digest(data, stamp(data)) != prov["sha256"]:
            raise ValueError("dataset mismatch")
        meta = info["models"][name]
        caps = set(entry["capabilities"]) - {"compare", "analysis"}
        if not caps.issubset(meta["capabilities"]):
            raise ValueError("unsupported capability")
        sha = info["files"][path.name]
        obj = _load(path, stamp(path), sha)
        pre = obj["voter"].estimators_[0][0] if task == "regression" else obj[0]
        if list(pre.feature_names_in_) != meta["features"]:
            raise ValueError("fitted schema mismatch")
        if set(meta["features"]) != set(meta["dtypes"]):
            raise ValueError("incomplete input types")
        if task == "classification" and (not hasattr(obj, "predict_proba") or
                                          sorted(obj.classes_.tolist()) != [0, 1]):
            raise ValueError("incompatible cancellation classifier")
        if task == "regression":
            if (obj["weight"] != meta["weight"] or obj["weight"] != 0.5
                    or obj["voter"].weights != meta["weights"]
                    or meta["xgb_features"] != [c for c in meta["features"] if c != "Country"]):
                raise ValueError("ensemble metadata mismatch")
            if "member" in entry:
                obj["voter"].named_estimators_[entry["member"]]
        if task == "clustering" and {str(k): v for k,v in obj.historical_labels_.items()} != meta["historical_labels"]:
            raise ValueError("cluster mapping mismatch")
        changed = []
        for source, expected in prov["experiments"].items():
            file = (ROOT / source).resolve()
            if ROOT / "outputs" not in file.parents:
                raise ValueError("invalid experiment reference")
            try:
                if digest(file, stamp(file)) != expected:
                    changed.append(source)
            except OSError:
                changed.append(source)
        if task == "clustering" and any(s.endswith("cluster_assignments.csv") for s in changed):
            raise ValueError("saved assignments changed, recheck the historical label mapping")
        return obj, meta, {"sha256": sha, "changed_sources": changed, "created": info["created_utc"], "partition": meta["partition"],
                           "rows": meta["rows"], "dataset_sha256": prov["sha256"],
                           "versions": prov["versions"], "experiments": prov["experiments"]}
    except Exception as exc:
        raise ArtifactError(f"{name} unavailable ({exc}). Check .venv-demo and run "
                            f"python -m scripts.build_artifacts --task {task} after backing up incompatible files.") from exc
