"""Person B - Classification model 3: baseline + tuning.

Run from the project root:
    python -m src.classification_model3 --model hgb
    python -m src.classification_model3 --model hgb --final-test   # once, at the very end
"""
import argparse
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.classification_common import (ARTIFACT_DIR, DATA_PATH, LEAKY_COLUMNS, OUT_DIR, SEED,
                                       evaluate, file_sha256, load_splits, make_preprocessor, save_json)

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

MODELS = {
    "hgb": {
        "name": "HistGradientBoosting Classifier",
        "build": lambda: HistGradientBoostingClassifier(random_state=SEED),
        "space": {
            "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "clf__max_iter": [200, 400, 600],
            "clf__max_leaf_nodes": [15, 31, 63],
            "clf__min_samples_leaf": [20, 50, 100],
            "clf__l2_regularization": [0.0, 0.1, 1.0],
            "clf__class_weight": [None, "balanced"],
        },
    },
    "extra_trees": {
        "name": "ExtraTrees Classifier",
        "build": lambda: ExtraTreesClassifier(n_jobs=-1, random_state=SEED),
        "space": {
            "clf__n_estimators": [200, 400, 600],
            "clf__max_depth": [None, 20, 40],
            "clf__min_samples_leaf": [1, 2, 5],
            "clf__max_features": ["sqrt", 0.3, 0.5],
            "clf__class_weight": [None, "balanced"],
        },
    },
}


def new_pipeline(cfg):
    return Pipeline([("pre", make_preprocessor()), ("clf", cfg["build"]())])


def summarize_cv(res):
    out = {k.replace("test_", ""): {"mean": float(v.mean()), "std": float(v.std())}
           for k, v in res.items() if k.startswith("test_")}
    out["fit_seconds_per_fold"] = float(res["fit_time"].mean())
    return out


def save_curves(model, X, y, title, path):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ConfusionMatrixDisplay.from_estimator(model, X, y, ax=ax[0], cmap="Blues",
                                          display_labels=["Not canceled", "Canceled"])
    RocCurveDisplay.from_estimator(model, X, y, ax=ax[1])
    PrecisionRecallDisplay.from_estimator(model, X, y, ax=ax[2])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="hgb")
    ap.add_argument("--n-iter", type=int, default=12)
    ap.add_argument("--final-test", action="store_true",
                    help="evaluate the tuned model on the reserved test set (do this only once)")
    args = ap.parse_args()
    cfg = MODELS[args.model]

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    common = {
        "task": "Predict IsCanceled at booking creation",
        "dataset": str(DATA_PATH),
        "dataset_sha256": file_sha256(DATA_PATH),
        "rows": {"total": len(X_train) + len(X_val) + len(X_test), "training": len(X_train),
                 "validation": len(X_val), "reserved_final_test": len(X_test)},
        "split_method": "Stratified 80/20 (final test), then stratified 80/20 train/validation of the rest",
        "random_seed": SEED,
        "excluded_leakage_columns": LEAKY_COLUMNS,
        "final_test_evaluated": args.final_test,
    }

    # ---------- Baseline (untuned) ----------
    base = new_pipeline(cfg)
    cv_base = cross_validate(base, X_train, y_train, cv=cv, scoring=SCORING)
    t0 = time.perf_counter()
    base.fit(X_train, y_train)
    base_seconds = time.perf_counter() - t0
    base_val = evaluate(base, X_val, y_val)
    save_json({"experiment": f"{cfg['name']} - baseline (untuned)", **common,
               "cv_5fold_on_train": summarize_cv(cv_base),
               "train_seconds": base_seconds, "validation": base_val},
              OUT_DIR / f"classification_{args.model}_baseline.json")
    print("Baseline validation:", base_val)

    # ---------- Tuning (RandomizedSearchCV on PR-AUC, training set only) ----------
    search = RandomizedSearchCV(new_pipeline(cfg), cfg["space"], n_iter=args.n_iter,
                                scoring="average_precision", cv=cv, random_state=SEED,
                                n_jobs=1, refit=True, verbose=1)
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    tune_seconds = time.perf_counter() - t0
    best = search.best_estimator_
    cv_best = cross_validate(clone(best), X_train, y_train, cv=cv, scoring=SCORING)
    tuned_val = evaluate(best, X_val, y_val)

    result = {"experiment": f"{cfg['name']} - tuned", **common,
              "search_method": f"RandomizedSearchCV, n_iter={args.n_iter}, 5-fold stratified CV, scoring=average_precision",
              "search_space": cfg["space"],
              "best_params": {k: v for k, v in search.best_params_.items()},
              "best_cv_pr_auc": float(search.best_score_),
              "search_plus_refit_seconds": tune_seconds,
              "cv_5fold_on_train": summarize_cv(cv_best),
              "validation": tuned_val}
    eval_X, eval_y, eval_name = X_val, y_val, "validation"
    if args.final_test:
        result["final_test"] = evaluate(best, X_test, y_test)
        eval_X, eval_y, eval_name = X_test, y_test, "final test"
        print("Final test:", result["final_test"])
    save_json(result, OUT_DIR / f"classification_{args.model}_tuning.json")
    print("Best params:", search.best_params_)
    print("Tuned validation:", tuned_val)

    save_curves(best, eval_X, eval_y, f"{cfg['name']} (tuned) - {eval_name} set",
                OUT_DIR / f"classification_{args.model}_curves.png")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(best, ARTIFACT_DIR / f"classification_{args.model}_tuned.joblib")


if __name__ == "__main__":
    main()