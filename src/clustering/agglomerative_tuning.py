"""Tune and refit AgglomerativeClustering on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import THREADS, eligible, prepare_data, save_run, score_fit


def main():
    train, fit_ids, tune_at, report_at = prepare_data(sample_fit=True)
    # Each trial cuts a hierarchy built from the same 6,000 bookings.
    grid = {"n_clusters": [2, 3, 4, 5, 6], "linkage": ["ward", "average", "complete"]}
    trials = []
    with threadpool_limits(limits=THREADS):
        for params in ParameterGrid(grid):
            model = AgglomerativeClustering(**params)
            start = perf_counter()
            model.fit(train)
            scores = score_fit(model, params, train, tune_at, perf_counter() - start)
            trials.append({**scores, "eligible": eligible("agglomerative", scores)})

        # Discard cuts with tiny clusters or missing groups in the tuning sample.
        candidates = [trial for trial in trials if trial["eligible"]]
        if not candidates:
            raise RuntimeError("No eligible AgglomerativeClustering configuration in the parameter grid.")
        best = max(candidates, key=lambda trial: trial["silhouette"])
        for trial in trials:
            trial["selected"] = trial is best

        # Refit the winning cut before evaluating the separate reporting rows.
        params = best["params"]
        model = AgglomerativeClustering(**params)
        start = perf_counter()
        model.fit(train)
        scores = score_fit(model, params, train, report_at, perf_counter() - start)
    if scores["scored_clusters"] != scores["n_clusters"]:
        raise RuntimeError("An agglomerative cluster is absent from the reporting sample.")
    save_run("agglomerative", "optimized", model, fit_ids, scores, trials)


if __name__ == "__main__":
    main()
