import json
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from src.clustering import clustering_common as cc


def inputs():
    X = pd.read_csv(cc.DATA, usecols=cc.FEATURES)[cc.FEATURES]
    for col in cc.CATEGORIES + [cc.MONTH]:
        X[col] = X[col].str.strip().replace("", float("nan"))
    return X


def mapping(labels):
    saved = pd.read_csv(cc.RESULTS / "cluster_assignments.csv", index_col="row_index")
    expected = saved.loc[range(len(labels)), "kmeans_optimized"]
    pairs = set(zip(map(int, labels), map(int, expected)))
    if (len(saved) != len(labels) or len(pairs) != expected.nunique()
            or len(dict(pairs)) != len(pairs)):
        raise ValueError("K-Means memberships differ from historical assignments")
    return dict(sorted(pairs))


def build():
    table = pd.read_csv(cc.RESULTS / "comparison.csv")
    params = json.loads(table.query("algorithm == 'kmeans' and variant == 'optimized'").params.item())
    bookings, features, pre = cc.load_data()
    with threadpool_limits(limits=cc.THREADS):
        km = KMeans(n_init=10, random_state=cc.SEED, **params).fit(features)
    model = Pipeline([("pre", pre), ("kmeans", km)])
    model.historical_labels_ = mapping(km.labels_)
    return model, bookings[cc.FEATURES]
