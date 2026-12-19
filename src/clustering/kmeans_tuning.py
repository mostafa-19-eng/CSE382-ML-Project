"""Tune and refit KMeans on the Phase 2 City Hotel data."""

from time import perf_counter

from sklearn.cluster import KMeans
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import SEED, THREADS, eligible, prepare_data, save_run, score_fit


def main():
    # Benload el full data (52145 row) w indices el tuning wel reporting (3000 row le kol wa7ed).
    train, fit_ids, tune_at, report_at = prepare_data()

    # El search space: hangarab 6 configurations be a3dad clusters mo5talefa.
    grid = {"n_clusters": [3, 4, 5, 6, 7, 8]}
    trials = []  # List 3ashan ne7faz results kol experiment.

    with threadpool_limits(limits=THREADS):
        # ParameterGrid betgenerate kol combinations el hyperparameters elly fel grid.
        for params in ParameterGrid(grid):
            # 10 initializations; ben5tar el initialization elly 3andaha a2al inertia.
            model = KMeans(n_init=10, random_state=SEED, **params)
            start = perf_counter()
            model.fit(train)  # Kol configuration betet3amel fit 3al full dataset.

            # Ben2ayem 3ala el 3000 tuning rows 3ashan ne5tar a7san k.
            scores = score_fit(model, params, train, tune_at, perf_counter() - start)
            trials.append({**scores, "eligible": eligible("kmeans", scores)})

        # Benfilter el trials w ne5aly el configurations elly 3andaha valid Silhouette bas.
        candidates = [trial for trial in trials if trial["eligible"]]
        if not candidates:
            raise RuntimeError("No eligible KMeans configuration in the parameter grid.")

        # Ben5tar a7san configuration based on a3la tuning Silhouette Score.
        best = max(candidates, key=lambda trial: trial["silhouette"])

        # Ben3alem el winning trial 3ashan ne3raf nezaharo fel results wel search graph.
        for trial in trials:
            trial["selected"] = trial is best

        # Ben3mel refit lel best configuration (k=3) 3al full dataset.
        params = best["params"]
        model = KMeans(n_init=10, random_state=SEED, **params)
        start = perf_counter()
        model.fit(train)

        # El final evaluation 3ala 3000 reporting rows mo5talefeen 3an el tuning rows.
        # El etneen kanet mawgooda fel fitting, fa mesh unseen test set.
        scores = score_fit(model, params, train, report_at, perf_counter() - start)

    # Ben7faz el winning model wel final metrics w results kol el 6 tuning trials.
    # clustering_phase2.py beyload el saved artifact 3ashan yegenerate el outputs.
    save_run("kmeans", "optimized", model, fit_ids, scores, trials)


if __name__ == "__main__":
    main()
