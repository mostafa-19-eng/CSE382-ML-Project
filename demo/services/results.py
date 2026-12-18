"""Historical results by experiment and protocol, independent of live predictions."""
import json
from functools import lru_cache
import pandas as pd
from demo.registry import ROOT

OUT = ROOT / "outputs"
PHASE = OUT / "phase2"
CLUSTERS = OUT / "clustering/phase2"
DATA = {"raw":"H2.csv", "cleaned":"H2_cleaned.csv", "phase2":"H2_cleaned_deduplicated.csv"}


@lru_cache(maxsize=3)
def _dataset(name, revision):
    path = ROOT / "data" / DATA[name]
    if name == "raw":
        return pd.read_csv(path, skipinitialspace=True, na_values=["NULL","null",""," ","   ","NaN","nan"]).replace(
            [r"^\s*NULL\s*$", r"^\s*$"], float("nan"), regex=True)
    return pd.read_csv(path)


def dataset(name="phase2"):
    path = ROOT / "data" / DATA[name]
    return _dataset(name, path.stat().st_mtime_ns).copy()


def statistics(name="phase2"):
    df = dataset(name)
    return dict(rows=len(df), columns=len(df.columns), duplicates=int(df.duplicated().sum()),
                missing=df.isna().sum().to_dict(), cancellations=df.IsCanceled.value_counts().to_dict())


@lru_cache(maxsize=2)
def _bounds(revision):
    df = dataset()
    days = pd.to_datetime(df.ArrivalDateYear.astype(str) + df.ArrivalDateMonth +
                          df.ArrivalDateDayOfMonth.astype(str), format="%Y%B%d")
    return days.min().date().isoformat(), days.max().date().isoformat()


def date_bounds():
    return _bounds((ROOT / "data" / DATA["phase2"]).stat().st_mtime_ns)


def figures():
    return [str(p.relative_to(ROOT)) for p in sorted(OUT.rglob("*.png"))]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def supervised(task):
    """Keep entire source records including overlap diagnostics and CV summaries."""
    if task == "regression":
        files = [OUT / "regressionbaseline.json"] + [PHASE / f"{family}_{stage}.json"
            for family in ("random_forest","xgboost","hist_gradient_boosting")
            for stage in ("baseline","tuning")]
        files += [PHASE / f"{s}.json" for s in ("voting_regressor","hybrid_residual_model","final_test_regression")]
    elif task == "classification":
        files = sorted(PHASE.glob("classification_*.json"))
    else:
        raise ValueError(task)
    records = {}
    for f in files:
        data = read(f)
        split = ("final_test" if "final_test_metrics" in data else "test" if "test" in data else "validation")
        stage = ("baseline" if "baseline" in f.stem else "tuned" if "tuning" in f.stem else
                 "final_refit" if split == "final_test" else "ensemble")
        records[f.stem] = dict(origin="historical", stage=stage, split=split,
                               cv=data.get("cv_5fold_on_train", data.get("search")),
                               source=str(f.relative_to(ROOT)), record=data)
    return records


def clustering():
    return dict(phase1=read(OUT / "clustering/baseline_results.json"),
                phase2=read(CLUSTERS / "results.json"),
                profiles=pd.read_csv(CLUSTERS / "cluster_profiles.csv"),
                assignments=pd.read_csv(CLUSTERS / "cluster_assignments.csv"))


def reductions():
    return {kind: read(PHASE / f"{kind}_comparison.json") for kind in ("pca", "lda")}


def optimization():
    return {"supervised": {k:v for task in ("regression","classification")
                           for k,v in supervised(task).items() if v["stage"] == "tuned"},
            "clustering": pd.read_csv(CLUSTERS / "parameter_search.csv")}


def evaluation(entry):
    task = entry["task"]
    data = read(ROOT / entry["sources"][0])
    result = dict(origin="historical", sources=entry["sources"])
    if task == "regression":
        final = read(ROOT / entry["sources"][1])
        key = entry["final"]
        result.update(validation=data["validation_metrics"], cv=data.get("search"),
                      final_test=final["final_test_metrics"][key],
                      final_test_overlap_free=final["final_test_overlap_free_metrics"][key],
                      overlap_rows=final["final_test_19_feature_overlap_rows"])
    elif task == "classification":
        split = "test" if "test" in data else "validation"
        result.update(split=split, metrics=data[split], cv=data["cv_5fold_on_train"], rows=data["rows"])
    elif task == "clustering":
        result.update(protocol=data["protocol"], variants=[r for r in data["comparison"]
                      if r["algorithm"] == entry["id"]])
    else:
        result["validation"] = [dict(row, source=source) for source in entry["sources"]
                                for row in read(ROOT / source)["results"]
                                if ("original" if row["variant"] == "no_pca" else row["variant"]) == entry["id"]]
    return result


def profile(label):
    table = pd.read_csv(CLUSTERS / "cluster_profiles.csv")
    row = table.query("algorithm == 'kmeans' and variant == 'optimized' and cluster == @label")
    if len(row) != 1:
        raise ValueError("Check the optimized K-Means profile table.")
    p = row.to_dict("records")[0]
    summary = (f"Bookings in this segment have a median lead time of {p['median_lead_days']:g} days "
               f"and an average stay of {p['mean_nights']:.2f} nights. "
               f"{p['repeat_guest_pct']:.1f}% are repeat guests. "
               f"The most common market segment is {p['top_market_segment']}.")
    return dict(profile=p, interpretation=summary)
