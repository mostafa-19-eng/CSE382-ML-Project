"""Figures for the Milestone 2 clustering comparison."""

from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN
from threadpoolctl import threadpool_limits

from src.clustering.clustering_common import THREADS


def save(fig, path):
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    contents = buffer.getvalue()
    if not path.exists() or path.read_bytes() != contents:
        path.write_bytes(contents)
    plt.close(fig)


def plot_pca(projection, labels, explained, title, path):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    clusters, counts = np.unique(labels[labels != -1], return_counts=True)
    palette = plt.get_cmap("tab20").colors
    if len(clusters) > len(palette):
        largest = clusters[np.argsort(-counts, kind="stable")[:8]]
        others = (labels != -1) & ~np.isin(labels, largest)
        ax.scatter(*projection[others].T, s=10, alpha=0.3, color="#9CA8BA",
                   label=f"Other clusters ({len(clusters) - len(largest)})")
        clusters = largest
    noise = labels == -1
    if noise.any():
        ax.scatter(*projection[noise].T, s=10, alpha=0.5, color="#656565",
                   marker="x", label="Noise")
    for i, cluster in enumerate(clusters):
        ax.scatter(*projection[labels == cluster].T, s=10, alpha=0.55,
                   color=palette[i], label=f"Cluster {cluster}")
    ax.set(title=f"{title} ({len(labels):,} shared rows)",
           xlabel=f"PC1 ({explained[0]:.1%} explained)",
           ylabel=f"PC2 ({explained[1]:.1%} explained)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8,
              ncols=max(1, int(np.ceil(len(clusters) / 16))))
    save(fig, path)


def plot_dbscan_sample(features, projection, explained, params, variant, output):
    with threadpool_limits(limits=THREADS):
        labels = DBSCAN(**params).fit_predict(features)
    plot_pca(projection, labels, explained, f"DBSCAN {variant} - separate sample fit",
             output / f"pca_dbscan_{variant}_sample_fit.png")


def plot_dendrogram(features, row_ids, method, output):
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(linkage(features, method=method), labels=[str(row) for row in row_ids],
               leaf_rotation=90, leaf_font_size=7, ax=ax)
    ax.set(title=f"Hierarchical clustering on {len(features)} bookings ({method} linkage)",
           xlabel="Cleaned CSV row index", ylabel="Merge distance")
    save(fig, output / "hierarchical_dendrogram.png")


def plot_comparison(comparisons, titles, output):
    positions = np.arange(len(titles))
    metrics = {
        "silhouette": "Silhouette Score (higher is better)",
        "davies_bouldin": "Davies-Bouldin Index (lower is better)",
        "fit_time_s": "Fit time (seconds)",
    }
    for metric, label in metrics.items():
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for offset, variant, color in [
            (-0.18, "baseline", "#4477AA"), (0.18, "optimized", "#228833"),
        ]:
            values = [
                result[metric] for result in comparisons if result["variant"] == variant
            ]
            ax.bar(positions + offset, [np.nan if v is None else v for v in values],
                   width=0.36, label=variant.capitalize(), color=color)
            for position, value in zip(positions + offset, values):
                if value is None:
                    ax.annotate("N/A", (position, 0), ha="center", va="bottom")
        ax.set_xticks(positions, titles.values())
        ax.set(ylabel=label, title=f"{label} by configuration")
        ax.legend()
        save(fig, output / f"comparison_{metric}.png")


def plot_search(searches, titles, output):
    for algorithm, trials in searches.items():
        fig, ax = plt.subplots(figsize=(8, 4.8))
        x_key = "eps" if algorithm == "dbscan" else "n_clusters"
        metric = "silhouette"
        if algorithm == "dbscan" and "selection_score" in trials[0]:
            metric = "selection_score"
        metric_label = "Tuning Silhouette Score"
        if metric == "selection_score":
            metric_label = "DBSCAN selection score (full-data fits)"
        series_key = {"agglomerative": "linkage", "dbscan": "min_samples"}.get(algorithm)
        series = sorted({trial["params"][series_key] for trial in trials}) if series_key else [None]
        for value in series:
            rows = [trial for trial in trials if series_key is None or trial["params"][series_key] == value]
            x = [trial["params"][x_key] for trial in rows]
            y = [trial[metric] if trial["eligible"] else np.nan for trial in rows]
            (line,) = ax.plot(x, y, marker="o", label=f"{series_key}={value}" if series_key else None)
            for xx, yy, trial in zip(x, y, rows):
                if metric == "silhouette" and not trial["eligible"] and trial["silhouette"] is not None:
                    ax.scatter(xx, trial["silhouette"], marker="x", color=line.get_color())
                if trial["selected"]:
                    ax.scatter(xx, yy, marker="*", s=155, color="black", zorder=4)
        ax.scatter([], [], marker="*", s=100, color="black", label="Selected")
        if metric == "silhouette" and any(not t["eligible"] and t["silhouette"] is not None for t in trials):
            ax.scatter([], [], marker="x", color="gray", label="Ineligible")
        ax.set(title=f"{titles[algorithm]} parameter search", ylabel=metric_label,
               xlabel="Neighborhood radius (eps)" if x_key == "eps" else "Number of clusters")
        ax.legend()
        save(fig, output / f"search_{algorithm}.png")
