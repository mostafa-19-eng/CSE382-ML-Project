"""Fit the KMeans baseline on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import SEED, THREADS, prepare_data, save_run, score_fit


def main():
    train, fit_ids, _, report_at = prepare_data()
    params = {"n_clusters": 4}
    model = KMeans(n_init=10, random_state=SEED, **params)
    with threadpool_limits(limits=THREADS):
        start = perf_counter()
        model.fit(train)
        scores = score_fit(model, params, train, report_at, perf_counter() - start)
    save_run("kmeans", "baseline", model, fit_ids, scores)


if __name__ == "__main__":
    main()
