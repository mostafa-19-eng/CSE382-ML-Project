import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.clustering import (
    agglomerative_baseline, agglomerative_tuning, dbscan_baseline, dbscan_tuning,
    kmeans_baseline, kmeans_tuning,
)
from src.clustering.clustering_common import (
    ARTIFACTS, DATA, FEATURES, MAX_LARGEST_CLUSTER_PCT, MAX_NOISE_PCT, MIN_CLUSTER_PCT,
    RESULTS, SEED, THREADS, TITLES, load_data, metric_samples,
)
from src.clustering.phase2_plots import (
    plot_comparison, plot_dbscan_sample, plot_dendrogram, plot_pca, plot_search,
)

MODEL_MODULES = [kmeans_baseline, kmeans_tuning, agglomerative_baseline, agglomerative_tuning,
                 dbscan_baseline, dbscan_tuning]


# Bet3mel profile le kol cluster 3ashan ne3raf 3adad el bookings w el characteristics beta3to
def profile_clusters(bookings, labels, algorithm, variant):
    profile = bookings.assign(cluster=labels).groupby("cluster").agg(
        bookings=("LeadTime", "size"),
        mean_lead_days=("LeadTime", "mean"),
        median_lead_days=("LeadTime", "median"),
        mean_nights=("Nights", "mean"),
        mean_guests=("TotalGuests", "mean"),
        repeat_guest_pct=("IsRepeatedGuest", "mean"),
        top_market_segment=("MarketSegment", lambda values: values.mode().get(0, "Unknown")),
        top_customer_type=("CustomerType", lambda values: values.mode().get(0, "Unknown")),
    )
    profile["repeat_guest_pct"] *= 100
    profile["share_pct"] = 100 * profile["bookings"] / len(bookings)
    return profile.reset_index().assign(algorithm=algorithm, variant=variant)


# Betgama3 el 6 models el saved w beta3mel el PCA plots w el dendrogram w el comparisons
# Kaman betsaggel el cluster assignments w el profiles w el models ma3 ba3d
def collect():
    keys = [f"{algorithm}_{variant}" for algorithm in TITLES for variant in ("baseline", "optimized")]
    runs = {key: joblib.load(ARTIFACTS / f"{key}.joblib") for key in keys}
    RESULTS.mkdir(parents=True, exist_ok=True)
    bookings, features, preprocessor = load_data()
    bookings["Nights"] = bookings["StaysInWeekNights"] + bookings["StaysInWeekendNights"]
    tune_ids, report_ids = metric_samples(bookings)
    pca = PCA(n_components=2, svd_solver="full").fit(features[report_ids])
    projection = pca.transform(features[report_ids])

    assignments = pd.DataFrame({"row_index": bookings.index, "metric_sample": ""})
    assignments.loc[tune_ids, "metric_sample"] = "tuning"
    assignments.loc[report_ids, "metric_sample"] = "reporting"
    comparisons, searches, profiles, models = [], {}, [], {}

    for key, run in runs.items():
        model, result, fit_ids = run["model"], run["result"], run["fit_ids"]
        algorithm, variant = result["algorithm"], result["variant"]
        models[key] = model
        comparisons.append(result)
        if run["trials"]:
            searches[algorithm] = run["trials"]
        labels = pd.Series(model.labels_, index=fit_ids, dtype="Int64")
        assignments[key] = labels
        profiles.append(profile_clusters(bookings.iloc[fit_ids], model.labels_, algorithm, variant))
        title = f"{TITLES[algorithm]} - {variant}"
        if algorithm == "dbscan":
            title += " - subset of full fit"
            plot_dbscan_sample(features[report_ids], projection, pca.explained_variance_ratio_,
                               result["params"], variant, RESULTS)
        plot_pca(projection, labels.loc[report_ids].to_numpy(dtype=int),
                 pca.explained_variance_ratio_, title, RESULTS / f"pca_{key}.png")

    hierarchical = runs["agglomerative_optimized"]
    dendrogram_ids = np.random.default_rng(SEED).choice(hierarchical["fit_ids"], 60, replace=False)
    method = hierarchical["model"].linkage
    plot_dendrogram(features[dendrogram_ids], dendrogram_ids, method, RESULTS)
    plot_comparison(comparisons, TITLES, RESULTS)
    plot_search(searches, TITLES, RESULTS)

    metadata = {
        "data": DATA.as_posix(),
        "data_rows": len(bookings),
        "features": FEATURES,
        "processed_columns": features.shape[1],
        "seed": SEED, "threads": THREADS,
        "subset_rows": len(hierarchical["fit_ids"]),
        "tuning_rows": len(tune_ids), "reporting_rows": len(report_ids),
        "pca_rows": len(report_ids), "dbscan_visualization_fit_rows": len(report_ids),
        "selection": "Tuning Silhouette for K-Means and agglomerative, penalized score for DBSCAN",
        "dbscan_max_noise_pct": MAX_NOISE_PCT,
        "minimum_cluster_pct": MIN_CLUSTER_PCT, "max_largest_cluster_pct": MAX_LARGEST_CLUSTER_PCT,
        "noise_in_metrics": False,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "dendrogram_linkage": method,
        "dendrogram_rows": len(dendrogram_ids),
    }
    save_results(metadata, comparisons, searches, assignments, profiles)
    joblib.dump({"preprocessor": preprocessor, "pca": pca, "models": models},
                ARTIFACTS / "models.joblib")


# Betsave el metrics w el tuning results w el assignments w el profiles fe JSON w CSV files
def save_results(metadata, comparisons, searches, assignments, profiles):
    payload = {"protocol": metadata, "comparison": comparisons, "search": searches}
    (RESULTS / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    rows = pd.DataFrame(comparisons).drop(columns="cluster_sizes")
    rows["params"] = rows["params"].map(json.dumps)
    rows.to_csv(RESULTS / "comparison.csv", index=False, float_format="%.6f")
    trials = [
        {"algorithm": algorithm, **trial, **trial["params"]}
        for algorithm, entries in searches.items() for trial in entries
    ]
    pd.DataFrame(trials).drop(columns=["params", "cluster_sizes"]).to_csv(
        RESULTS / "parameter_search.csv", index=False, float_format="%.6f",
    )
    assignments.to_csv(RESULTS / "cluster_assignments.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(
        RESULTS / "cluster_profiles.csv", index=False, float_format="%.4f",
    )


# Bet7added law hanrun el 6 models aw negama3 el saved results aw ne3redha bas
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--view", action="store_true", help="Show saved results without fitting.")
    modes.add_argument("--collect", action="store_true", help="Build results from six saved fits.")
    args = parser.parse_args()
    if not args.view:
        if not args.collect:
            for module in MODEL_MODULES:
                module.main()
        try:
            collect()
        except FileNotFoundError as error:
            parser.error(f"Missing saved fit {error.filename}. Run all six models first.")
    if not (RESULTS / "comparison.csv").is_file():
        parser.error("Run python -m src.clustering.clustering_phase2 to generate results first.")
    columns = ["algorithm", "variant", "train_rows", "n_clusters", "noise_pct", "scored_rows",
               "silhouette", "davies_bouldin", "fit_time_s"]
    print(pd.read_csv(RESULTS / "comparison.csv")[columns].round(4).to_string(index=False, na_rep="N/A"))
    print(f"Results and figures: {RESULTS}")


if __name__ == "__main__":
    main()
