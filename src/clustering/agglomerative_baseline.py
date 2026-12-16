"""Fit the AgglomerativeClustering baseline on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import AgglomerativeClustering
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import THREADS, prepare_data, save_run, score_fit


def main():
    train, fit_ids, _, report_at = prepare_data(sample_fit=True)
    # Ward merges the groups with the smallest increase in within-cluster variance.
    params = {"n_clusters": 4, "linkage": "ward"}
    model = AgglomerativeClustering(**params)
    with threadpool_limits(limits=THREADS):
        start = perf_counter()
        model.fit(train)
        scores = score_fit(model, params, train, report_at, perf_counter() - start)
    if scores["scored_clusters"] != scores["n_clusters"]:
        raise RuntimeError("An agglomerative cluster is absent from the reporting sample.")
    save_run("agglomerative", "baseline", model, fit_ids, scores)


if __name__ == "__main__":
    main()
