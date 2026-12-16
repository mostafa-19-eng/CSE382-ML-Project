"""Tune and refit DBSCAN on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import DBSCAN
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import (
    MIN_CLUSTER_PCT, THREADS, eligible, prepare_data, save_run, score_dbscan_report, score_fit,
)


def selection_score(scores):
    """Combine internal metrics with penalties measured as shares of all fit rows."""
    shares = [size / scores["train_rows"] for size in scores["cluster_sizes"].values()]
    db_index = scores["davies_bouldin"]
    tiny_share = sum(share for share in shares if 100 * share < MIN_CLUSTER_PCT)
    dominance = max(0, max(shares) - 0.80)
    noise_share = scores["noise_pct"] / 100
    db_penalty = 0.25 * db_index / (1 + db_index)
    return scores["silhouette"] - db_penalty - noise_share - dominance - tiny_share


def main():
    train, fit_ids, tune_at, report_at = prepare_data()
    grid = {"eps": [1.48, 1.50, 1.52, 1.55], "min_samples": [10, 15, 20]}
    trials = []
    with threadpool_limits(limits=THREADS):
        for params in ParameterGrid(grid):
            model = DBSCAN(**params)
            start = perf_counter()
            model.fit(train)
            scores = score_fit(model, params, train, tune_at, perf_counter() - start)
            valid = eligible("dbscan", scores)
            trials.append({**scores, "eligible": valid,
                           "selection_score": selection_score(scores) if valid else None})

        candidates = [trial for trial in trials if trial["eligible"]]
        if not candidates:
            raise RuntimeError("No eligible DBSCAN configuration in the parameter grid.")
        best = max(candidates, key=lambda trial: trial["selection_score"])
        for trial in trials:
            trial["selected"] = trial is best

        params = best["params"]
        model = DBSCAN(**params)
        start = perf_counter()
        model.fit(train)
        scores = score_dbscan_report(model, params, train, report_at, perf_counter() - start)
    save_run("dbscan", "optimized", model, fit_ids, scores, trials)


if __name__ == "__main__":
    main()
