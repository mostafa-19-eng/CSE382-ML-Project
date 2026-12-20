from time import perf_counter

from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import THREADS, eligible, prepare_data, save_run, score_fit


def main():
    # sample_fit=True 3ashan nefit 6000 row bas badal el full dataset 3ashan el computational cost.
    train, fit_ids, tune_at, report_at = prepare_data(sample_fit=True)

    # Each trial cuts a hierarchy built from the same 6,000 bookings.
    # Hangarab 5 cluster counts w 3 linkage methods, ya3ny 15 configurations.
    grid = {"n_clusters": [2, 3, 4, 5, 6], "linkage": ["ward", "average", "complete"]}
    trials = []  # List 3ashan ne7faz results kol experiment.

    with threadpool_limits(limits=THREADS):
        # ParameterGrid betgenerate kol el possible combinations men el grid.
        for params in ParameterGrid(grid):
            model = AgglomerativeClustering(**params)
            start = perf_counter()
            model.fit(train)  # Kol configuration betet3amel fit 3ala nafs el 6000 row.

            # Ben7seb el metrics 3ala el 3000 tuning rows 3ashan ne5tar a7san configuration.
            scores = score_fit(model, params, train, tune_at, perf_counter() - start)
            trials.append({**scores, "eligible": eligible("agglomerative", scores)})

        # Discard cuts with tiny clusters or missing groups in the tuning sample.
        # eligible() fel clustering_common.py betet2aked en kol cluster 1% 3ala el a2al,
        # akbar cluster mayzeedsh 3an 95%, w kol el clusters mawgooda fel tuning sample.
        candidates = [trial for trial in trials if trial["eligible"]]
        if not candidates:
            raise RuntimeError("No eligible AgglomerativeClustering configuration in the parameter grid.")

        # Ben5tar a3la Silhouette Score men el eligible configurations bas.
        best = max(candidates, key=lambda trial: trial["silhouette"])

        # Ben3alem el winning configuration 3ashan nezaharo fel results wel search graph.
        for trial in trials:
            trial["selected"] = trial is best

        # Refit the winning cut before evaluating the separate reporting rows.
        # Ben3mel refit lel best configuration (Ward, k=3) 3ala nafs el 6000 row.
        params = best["params"]
        model = AgglomerativeClustering(**params)
        start = perf_counter()
        model.fit(train)

        # Final evaluation 3ala el 3000 reporting rows, mo5talefeen 3an el tuning rows.
        # El etneen kanet mawgooda fel fitting, fa mesh unseen test set.
        scores = score_fit(model, params, train, report_at, perf_counter() - start)

    # Bent2aked en kol el fitted clusters mawgooda fel reporting sample.
    if scores["scored_clusters"] != scores["n_clusters"]:
        raise RuntimeError("An agglomerative cluster is absent from the reporting sample.")

    # Ben7faz el winning model wel final metrics w results kol el 15 trials.
    # clustering_phase2.py beyload el saved artifact 3ashan yegenerate el outputs.
    save_run("agglomerative", "optimized", model, fit_ids, scores, trials)


if __name__ == "__main__":
    main()
