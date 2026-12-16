"""Fit the DBSCAN baseline on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import DBSCAN
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import THREADS, prepare_data, save_run, score_dbscan_report


def main():
    train, fit_ids, _, report_at = prepare_data()
    params = {"eps": 1.5, "min_samples": 10}
    model = DBSCAN(**params)
    with threadpool_limits(limits=THREADS):
        start = perf_counter()
        model.fit(train)
        scores = score_dbscan_report(model, params, train, report_at, perf_counter() - start)
    save_run("dbscan", "baseline", model, fit_ids, scores)


if __name__ == "__main__":
    main()
