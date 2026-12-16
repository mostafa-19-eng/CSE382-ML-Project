"""Shared preprocessing, sampling, and evaluation for Phase 2."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.preprocessing import encode_month

DATA = Path("data/H2_cleaned_deduplicated.csv")
RESULTS = Path("outputs/clustering/phase2")
ARTIFACTS = Path("artifacts/clustering")
SEED = 42
THREADS = 2
SAMPLE_SIZE = 6_000
MAX_NOISE_PCT = 30
MIN_CLUSTER_PCT = 1
MAX_LARGEST_CLUSTER_PCT = 95
TITLES = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}

LOG_FEATURES = ["LeadTime", "StaysInWeekNights", "PreviousCancellations",
                "PreviousBookingsNotCanceled"]
SCALED_FEATURES = ["StaysInWeekendNights", "TotalGuests"]
CATEGORIES = ["Meal", "MarketSegment", "DistributionChannel", "CustomerType"]
MONTH = "ArrivalDateMonth"
REPEAT = "IsRepeatedGuest"
FEATURES = LOG_FEATURES + SCALED_FEATURES + CATEGORIES + [MONTH, REPEAT]


def load_data():
    bookings = pd.read_csv(DATA, usecols=FEATURES)
    for column in CATEGORIES + [MONTH]:
        bookings[column] = bookings[column].str.strip().replace("", np.nan)
    preprocessor = ColumnTransformer([
        ("log_scale", make_pipeline(SimpleImputer(strategy="median"),
                                    FunctionTransformer(np.log1p), StandardScaler()), LOG_FEATURES),
        ("scale", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), SCALED_FEATURES),
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False),
        ), CATEGORIES),
        ("month", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                FunctionTransformer(encode_month)), [MONTH]),
        ("repeat", SimpleImputer(strategy="most_frequent"), [REPEAT]),
    ])
    return bookings, preprocessor.fit_transform(bookings[FEATURES]), preprocessor


def metric_samples(bookings):
    sample = bookings.sample(n=SAMPLE_SIZE, random_state=SEED).index.to_numpy()
    return np.split(sample, 2)


def evaluate(features, labels):
    """Score the supplied rows, excluding DBSCAN's noise label."""
    keep = labels != -1
    cluster_count = len(np.unique(labels[keep]))
    scores = {
        "evaluation_rows": len(labels),
        "scored_rows": int(keep.sum()),
        "scored_clusters": cluster_count,
        "silhouette": None,
        "davies_bouldin": None,
    }
    if 2 <= cluster_count < scores["scored_rows"]:
        scores["silhouette"] = float(silhouette_score(features[keep], labels[keep]))
        scores["davies_bouldin"] = float(davies_bouldin_score(features[keep], labels[keep]))
    return scores


def prepare_data(*, sample_fit=False):
    bookings, features, _ = load_data()
    tune_ids, report_ids = metric_samples(bookings)
    if sample_fit:
        fit_ids = np.concatenate([tune_ids, report_ids])
        # The two metric samples occupy consecutive positions inside this fitted subset.
        tune_at = np.arange(len(tune_ids))
        report_at = np.arange(len(tune_ids), len(fit_ids))
        return features[fit_ids], fit_ids, tune_at, report_at
    return features, bookings.index.to_numpy(), tune_ids, report_ids


def score_fit(model, params, train, evaluate_at, fit_time):
    labels = model.labels_
    cluster_sizes = {
        int(label): int(count)
        for label, count in zip(*np.unique(labels, return_counts=True)) if label != -1
    }
    sizes = sorted(cluster_sizes.values(), reverse=True)
    noise = int(np.count_nonzero(labels == -1))
    return {
        "params": params,
        "train_rows": len(train),
        "fit_time_s": fit_time,
        "n_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "noise_count": noise,
        "noise_pct": 100 * noise / len(train),
        "second_cluster_pct": 100 * sizes[1] / len(train) if len(sizes) >= 2 else 0.0,
        **evaluate(train[evaluate_at], labels[evaluate_at]),
    }


def eligible(algorithm, scores):
    if scores["silhouette"] is None:
        return False
    if algorithm == "kmeans":
        return True
    if algorithm == "dbscan":
        return scores["noise_pct"] <= MAX_NOISE_PCT
    shares = [100 * size / scores["train_rows"] for size in scores["cluster_sizes"].values()]
    return (
        min(shares) >= MIN_CLUSTER_PCT and max(shares) <= MAX_LARGEST_CLUSTER_PCT
        and scores["scored_clusters"] == len(shares)
    )


def score_dbscan_report(model, params, train, evaluate_at, fit_time):
    scores = score_fit(model, params, train, evaluate_at, fit_time)
    non_noise = model.labels_ != -1
    labels = model.labels_[non_noise]
    scores["full_scored_rows"] = int(non_noise.sum())
    scores["davies_bouldin_full"] = (
        float(davies_bouldin_score(train[non_noise], labels))
        if 2 <= scores["n_clusters"] < len(labels) else None
    )
    return scores


def save_run(algorithm, variant, model, fit_ids, scores, trials=None):
    key = f"{algorithm}_{variant}"
    result = {"algorithm": algorithm, "variant": variant, **scores}
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "fit_ids": fit_ids, "result": result, "trials": trials or []},
                ARTIFACTS / f"{key}.joblib")
    print(f"{DATA}: {len(fit_ids):,} fitted rows. {key} {scores['params']}: "
          f"{scores['n_clusters']} clusters, {scores['noise_count']} noise, "
          f"Silhouette {scores['silhouette']}, Davies-Bouldin {scores['davies_bouldin']}, "
          f"{scores['fit_time_s']:.3f}s fit.", flush=True)
