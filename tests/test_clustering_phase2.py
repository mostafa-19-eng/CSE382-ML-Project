import numpy as np
import pytest

from src.clustering.clustering_common import eligible, evaluate
from src.clustering.dbscan_tuning import selection_score


def test_dbscan_scores_exclude_noise():
    features = np.array([[0.0], [1.0], [10.0], [11.0], [100.0]])
    labels = np.array([0, 0, 1, 1, -1])
    scores = evaluate(features, labels)
    reference = evaluate(features[:-1], labels[:-1])

    assert scores["evaluation_rows"] == 5
    assert scores["scored_rows"] == 4
    assert scores["scored_clusters"] == 2
    assert scores["silhouette"] == pytest.approx(reference["silhouette"])
    assert scores["davies_bouldin"] == pytest.approx(reference["davies_bouldin"])


@pytest.mark.parametrize("labels", [
    [-1, -1, -1, -1],
    [0, 0, -1, -1],
    [0, 1, 2, 3],
])
def test_undefined_metrics_are_missing(labels):
    scores = evaluate(np.arange(4).reshape(-1, 1), np.array(labels))
    assert scores["silhouette"] is None
    assert scores["davies_bouldin"] is None


def test_dbscan_only_excludes_invalid_scores_or_excessive_noise():
    scores = {"silhouette": 0.7, "noise_pct": 30.0,
              "train_rows": 1000, "cluster_sizes": {0: 960, 1: 20}}
    assert eligible("dbscan", scores)
    assert not eligible("dbscan", {**scores, "noise_pct": 30.1})
    assert not eligible("dbscan", {**scores, "silhouette": None})


def test_dbscan_score_penalizes_noise_dominance_and_tiny_clusters():
    scores = {
        "silhouette": 0.4, "davies_bouldin": 0.9, "train_rows": 1000,
        "noise_pct": 5, "cluster_sizes": {0: 700, 1: 250},
    }
    base = selection_score(scores)
    assert selection_score({**scores, "davies_bouldin": 1.1}) < base
    assert selection_score({**scores, "noise_pct": 10, "cluster_sizes": {0: 700, 1: 200}}) < base
    assert selection_score({**scores, "cluster_sizes": {0: 900, 1: 50}}) < base
    assert selection_score({**scores, "cluster_sizes": {0: 700, 1: 242, 2: 8}}) < base


def test_agglomerative_selection_requires_broad_and_represented_clusters():
    scores = {
        "silhouette": 0.7, "train_rows": 1000, "scored_clusters": 3,
        "cluster_sizes": {0: 950, 1: 40, 2: 10},
    }
    assert eligible("agglomerative", scores)
    assert not eligible("agglomerative", {**scores, "cluster_sizes": {0: 951, 1: 39, 2: 10}})
    assert not eligible("agglomerative", {**scores, "cluster_sizes": {0: 950, 1: 41, 2: 9}})
    assert not eligible("agglomerative", {**scores, "scored_clusters": 2})
