"""Resolve the shared model configuration. Availability is evaluated at runtime."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ("regression", "classification", "clustering")
CONFIG = Path(__file__).with_name("models.json")


def registry(path=CONFIG):
    config = json.loads(path.read_text())
    entries = {}
    for task in (*LIVE, "transformations"):
        official = config["official"].get(task)
        demo = config["provisional"].get(task)
        for mid, item in config[task].items():
            if mid in entries:
                raise ValueError(f"Duplicate model ID {mid}")
            name = item.get("artifact")
            if task == "regression":
                name = "final_bundle"
                sources = [item["experiment"], "final_test_regression"]
            elif task == "classification":
                name = mid
                sources = [f"classification_{mid}_tuning"]
            elif task == "transformations":
                sources = {"lda": ["lda_comparison"], "pca_90": ["pca_comparison"],
                           "pca_99": ["pca_comparison"]}.get(mid, ["pca_comparison", "lda_comparison"])
            else:
                sources = []
            paths = [f"outputs/phase2/{s}.json" for s in sources]
            if task == "clustering":
                paths = ["outputs/clustering/phase2/results.json",
                         "outputs/clustering/phase2/cluster_profiles.csv"]
            capabilities = ["analysis"]
            if name:
                capabilities += {"classification": ["predict", "predict_proba", "compare"],
                                 "regression": ["predict", "compare"],
                                 "clustering": ["assign_cluster"],
                                 "transformations": ["transform"]}[task]
            entries[mid] = dict(item, id=mid, task=task, artifact=name,
                                path=f"artifacts/{task}/{name}.joblib" if name else None,
                                schema=item.get("schema", "features"), sources=paths,
                                schema_source="classification" if task == "transformations" else task,
                                capabilities=capabilities,
                                selection="official" if mid == official else
                                "provisional" if not official and mid == demo else "optional")
        chosen = official or demo
        if chosen and (chosen not in config[task] or not entries[chosen]["artifact"]):
            raise ValueError(f"Unsupported live default for {task}")
    return entries


def defaults(entries):
    return {e["task"]: e["id"] for e in entries.values() if e["selection"] != "optional"}
