"""Read-only projections of the team's experiment records."""
import math
import re
import pandas as pd
from demo.registry import registry
from . import results as r

REG = {"hybrid":"Hybrid Residual", "voting":"Voting Regressor", "xgb":"XGBoost",
       "rf":"Random Forest", "hist":"HistGradientBoosting", "linear":"Linear Regression"}
CLS = {"hgb":"HistGradientBoosting", "dt":"Decision Tree", "mlp":"MLP", "lr":"Logistic Regression"}
CLUSTER = {"kmeans":"K-Means","agglomerative":"Agglomerative Clustering","dbscan":"DBSCAN"}
REP = {k:v["display"] for k,v in registry().items() if v["task"]=="transformations"}
ERRORS = ("MAE","RMSE","R2","MSE")
SCORES = ("accuracy","precision","recall","f1","roc_auc","pr_auc")
INDEXES = ("silhouette","davies_bouldin","n_clusters","noise_pct","fit_time_s")
NAMES = dict(zip(SCORES,["Accuracy","Precision","Recall","F1","ROC-AUC","PR-AUC (AP)"]),
             R2="R²",silhouette="Silhouette",davies_bouldin="Davies–Bouldin",
             n_clusters="Clusters",noise_pct="Noise (%)",fit_time_s="Fit (s)")


def logistic():
    """Read saved cell text only. Never execute notebook code."""
    nb = r.read(r.ROOT / "notebooks/classification_baseline_personD.ipynb")
    text = "\n".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs",[]))
    scores = {}
    for key,label in zip(SCORES,("Accuracy","Precision","Recall","F1-Score","ROC-AUC")):
        match = re.search(rf"^{label}:\s*([\d.]+)", text, re.M)
        if match:
            scores[key] = float(match[1])
    cv = re.search(r"CV Accuracy \(5-fold\): ([\d.]+) ± ([\d.]+)", text)
    if not scores:
        raise ValueError("Missing notebook scores")
    return {"test":scores, "cv_5fold_on_train":{"accuracy":{"mean":float(cv[1]),"std":float(cv[2])}} if cv else {}}


def experiments(task):
    """Retain unrelated records when one experiment is missing or damaged."""
    expected = (["regressionbaseline","voting_regressor","hybrid_residual_model","final_test_regression"]
                if task=="regression" else [])
    stems = (["random_forest","hist_gradient_boosting","xgboost"] if task=="regression"
             else ["classification_dt","classification_mlp","classification_hgb"])
    expected += [f"{stem}_{stage}" for stem in stems for stage in ("baseline","tuning")]
    try:
        records = {k:v["record"] for k,v in r.supervised(task).items()}
    except (OSError,ValueError,TypeError,AttributeError):
        records = {}
        for key in expected:
            try:
                folder = r.OUT if key=="regressionbaseline" else r.PHASE
                records[key] = r.read(folder / (key+".json"))
            except (OSError,ValueError):
                continue
    if task=="classification":
        expected.append("logistic")
        try:
            records["logistic"] = logistic()
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            pass
    valid = {}
    for key in expected:
        record = records.get(key)
        field = ("final_test_metrics" if key=="final_test_regression" else
                 "validation_metrics" if task=="regression" else
                 "validation" if key.startswith("classification_hgb") else "test")
        if isinstance(record,dict) and isinstance(record.get(field),dict) and record[field]:
            valid[key] = record
    return valid, sorted(set(expected)-set(valid))


def pair(mid, records):
    if mid in ("lr","linear"):
        return {"Baseline":records.get("logistic" if mid=="lr" else "regressionbaseline")}
    e = registry()[mid]
    key = e.get("experiment", f"classification_{mid}_tuning")
    if key.endswith("_tuning"):
        return {"Baseline":records.get(key.replace("_tuning","_baseline")), "Tuned":records.get(key)}
    return {"Ensemble":records.get(key)}


def cv(record):
    if "search" in record:
        search = record["search"]
        return {m:{"mean":search["best_cv_"+m],"std":search.get("best_cv_"+m+"_std_across_folds")}
                for m in ERRORS if "best_cv_"+m in search}
    return {k:v for k,v in record.get("cv_5fold_on_train",{}).items() if k in SCORES}


def timing(record):
    record = {**record, **record.get("cv_5fold_on_train",{})}
    return {k.replace("_seconds","").replace("_"," ").capitalize()+" (s)":v
            for k,v in record.items() if k.endswith("_seconds") or k=="fit_seconds_per_fold"}


def metrics(record, protocol):
    if protocol=="cv":
        return {k:v["mean"] for k,v in cv(record).items()}
    if protocol=="overlap":
        return record.get("validation_metrics_without_overlap",
                          record.get("validation_metrics_without_shared_feature_vectors",{}))
    return record.get(protocol,{})


def comparison(records, ids, protocol):
    rows = []
    for mid in ids:
        name = (REG if mid in REG else CLS)[mid]
        for stage,record in pair(mid,records).items():
            if not record:
                continue
            scores = metrics(record,protocol)
            if scores:
                rows.append({"Model":name,"Stage":stage,
                             **{k:v for k,v in scores.items() if k in ERRORS+SCORES},
                             **timing(record)})
    return pd.DataFrame(rows)


def final(records, overlap=False):
    key = "final_test_overlap_free_metrics" if overlap else "final_test_metrics"
    data = records["final_test_regression"][key]
    return pd.DataFrame([{"Model":name,**row} for name,row in data.items()])


def search_info(record):
    s = record.get("search",record)
    method = s.get("method",s.get("search_method",""))
    count = re.search(r"(\d+) candidates|n_iter=(\d+)", method)
    n = s.get("n_iter") or (int(count[1] or count[2]) if count else None)
    space = s["search_space"]
    return dict(method=method.split(",")[0], candidates=n, total=math.prod(map(len,space.values())),
                strategy=f"{s['cv_folds']} folds · {s['cv']}" if "cv" in s else
                         "5 folds · stratified classification",
                criterion=s.get("selection_metric",s.get("scoring") or method.split("scoring=")[-1]),
                params=pd.DataFrame([{"Parameter":k.split("__")[-1],"Selected":str(s["best_params"][k]),
                                      "Search space":", ".join(map(str,values))} for k,values in space.items()]))


def reductions():
    reports = r.reductions()
    rows = []
    for kind, report in reports.items():
        for rec in report["results"]:
            key = "original" if rec["variant"]=="no_pca" else rec["variant"]
            rows.append(dict(Experiment=kind.upper(),Representation=REP[key],Classifier=rec["classifier"].replace("_"," ").title(),
                             Features=rec["n_features_into_classifier"], **{"Fit (s)":rec.get("fit_seconds")},
                             **{k:rec["validation"].get(k) for k in SCORES}))
    # Original and PCA 95% appear in both experiments. Retain each run's timings separately.
    return reports["pca"], pd.DataFrame(rows)


def trials(algo):
    df = pd.read_csv(r.CLUSTERS / "parameter_search.csv")
    return df[df.algorithm==algo].dropna(axis=1,how="all").copy()


def clusters(report, algo=None):
    return pd.DataFrame([{"Algorithm":CLUSTER[row["algorithm"]],"Stage":row["variant"].title(),
                          **{k:row.get(k) for k in (*INDEXES,"train_rows","scored_rows","davies_bouldin_full")}}
                         for row in report["comparison"] if not algo or row["algorithm"]==algo])
