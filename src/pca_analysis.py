"""Person B - PCA: explained variance, component choice, supervised models with/without PCA.

Run from the project root:  python -m src.pca_analysis
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.classification_common import (ARTIFACT_DIR, OUT_DIR, SEED, build_classifiers, evaluate,
                                       load_splits, make_preprocessor, save_json)

TARGETS = [0.90, 0.95, 0.99]
VARIANTS = {"no_pca": None, "pca_90": 0.90, "pca_95": 0.95, "pca_99": 0.99}
CHOSEN = 0.95


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()

    # ---- 1) Explained variance (preprocessor and PCA fitted on the training set only) ----
    Z_train = make_preprocessor().fit_transform(X_train)
    pca_full = PCA(random_state=SEED).fit(Z_train)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    needed = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in TARGETS}
    print("Input features:", Z_train.shape[1], "| components needed:", needed)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    k = 30
    ax[0].bar(range(1, k + 1), pca_full.explained_variance_ratio_[:k])
    ax[0].set(xlabel="Component", ylabel="Explained variance ratio", title="Scree plot (first 30)")
    ax[1].plot(range(1, len(cum) + 1), cum)
    for t in TARGETS:
        ax[1].axhline(t, ls="--", color="gray", lw=0.8)
    ax[1].set(xlabel="Number of components", ylabel="Cumulative explained variance",
              title="Cumulative explained variance")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_explained_variance.png", dpi=150)
    plt.close(fig)

    # ---- 2) Supervised models with / without PCA (PCA fitted inside the pipeline -> no leakage) ----
    rows, details = [], []
    for clf_name, make_clf in build_classifiers().items():
        for variant, var in VARIANTS.items():
            steps = [("pre", make_preprocessor())]
            if var is not None:
                steps.append(("pca", PCA(n_components=var, svd_solver="full", random_state=SEED)))
            steps.append(("clf", make_clf()))
            pipe = Pipeline(steps)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - t0
            m = evaluate(pipe, X_val, y_val)
            n_feat = int(pipe[:-1].transform(X_val.iloc[:5]).shape[1])
            details.append({"classifier": clf_name, "variant": variant, "n_features_into_classifier": n_feat,
                            "fit_seconds": fit_seconds, "validation": m})
            rows.append({"classifier": clf_name, "variant": variant, "n_features": n_feat,
                         "f1": m["f1"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                         "accuracy": m["accuracy"], "fit_s": round(fit_seconds, 1)})
            print(rows[-1])

    print(pd.DataFrame(rows).round(4).to_string(index=False))
    save_json({"input_features_after_preprocessing": int(Z_train.shape[1]),
               "components_needed_for_variance": needed,
               "chosen_variance_target": CHOSEN,
               "evaluation_set": "validation (final test untouched)",
               "results": details},
              OUT_DIR / "pca_comparison.json")

    # ---- 3) Keep the fitted transformation (preprocessor + PCA) for the demo ----
    final_tf = Pipeline([("pre", make_preprocessor()),
                         ("pca", PCA(n_components=CHOSEN, svd_solver="full", random_state=SEED))]).fit(X_train)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(final_tf, ARTIFACT_DIR / "preprocessor_pca95.joblib")


if __name__ == "__main__":
    main()