"""Person B - LDA: original vs PCA vs LDA features.

Run from the project root:  python -m src.lda_analysis
"""
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification_common import (ARTIFACT_DIR, OUT_DIR, SEED, build_classifiers, evaluate,
                                       load_splits, make_preprocessor, save_json)

warnings.filterwarnings("ignore", category=UserWarning)  # one-hot columns are collinear -> harmless warning


def steps_for(variant):
    steps = [("pre", make_preprocessor())]
    if variant == "pca_95":
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED)))
    elif variant == "lda":
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))  # 2 classes -> max 1 component
    return steps


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()

    rows, details = [], []
    for clf_name, make_clf in build_classifiers().items():
        for variant in ["original", "pca_95", "lda"]:
            pipe = Pipeline(steps_for(variant) + [("clf", make_clf())])
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)  # LDA is supervised: it must be fitted on training data only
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
    save_json({"evaluation_set": "validation (final test untouched)", "results": details},
              OUT_DIR / "lda_comparison.json")

    # ---- Fitted LDA transformation + 1-D projection plot ----
    lda_tf = Pipeline(steps_for("lda")).fit(X_train, y_train)
    proj = lda_tf.transform(X_val).ravel()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(proj[y_val.values == 0], bins=50, alpha=0.6, label="Not canceled")
    ax.hist(proj[y_val.values == 1], bins=50, alpha=0.6, label="Canceled")
    ax.set(xlabel="LDA component 1", ylabel="Count", title="LDA projection (validation set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "lda_projection.png", dpi=150)
    plt.close(fig)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(lda_tf, ARTIFACT_DIR / "preprocessor_lda.joblib")


if __name__ == "__main__":
    main()