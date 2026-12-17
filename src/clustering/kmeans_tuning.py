"""Tune and refit KMeans on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import KMeans
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import SEED, THREADS, eligible, prepare_data, save_run, score_fit


def main():
    train, fit_ids, tune_at, report_at = prepare_data()
    grid = {"n_clusters": [3, 4, 5, 6, 7, 8]}
    trials = []
    with threadpool_limits(limits=THREADS):
        for params in ParameterGrid(grid):
            model = KMeans(n_init=10, random_state=SEED, **params)
            start = perf_counter()
            model.fit(train)
            scores = score_fit(model, params, train, tune_at, perf_counter() - start)
            trials.append({**scores, "eligible": eligible("kmeans", scores)})

        candidates = [trial for trial in trials if trial["eligible"]]
        if not candidates:
            raise RuntimeError("No eligible KMeans configuration in the parameter grid.")
        best = max(candidates, key=lambda trial: trial["silhouette"])
        for trial in trials:
            trial["selected"] = trial is best

        params = best["params"]
        model = KMeans(n_init=10, random_state=SEED, **params)
        start = perf_counter()
        model.fit(train)
        scores = score_fit(model, params, train, report_at, perf_counter() - start)
    save_run("kmeans", "optimized", model, fit_ids, scores, trials)


if __name__ == "__main__":
    main()
