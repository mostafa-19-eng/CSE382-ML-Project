"""Runner mirroring Person D's notebook: DT and MLP, baseline + grid-search tuning."""
import argparse
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.classification_common import (ARTIFACT_DIR, DATA_PATH, LEAKY_COLUMNS, OUT_DIR, SEED,
                                       save_json)
from src.preprocessing import build_preprocessor


def load_own_splits():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["IsCanceled"] + [c for c in LEAKY_COLUMNS if c in df.columns])
    y = df["IsCanceled"]
    return train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)


def _pipeline(clf):
    return Pipeline([("pre", build_preprocessor()), ("clf", clf)])


def _evaluate(model, X_test, y_test, label, stage):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # return all rows of column 1 (column of cancelled booking probability)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel() # .ravel() flattens the 2 by 2 array into 1D array
    metrics["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    for key, value in metrics.items():
        print(f"{key:>16}: {value}")

    OUT_DIR.mkdir(parents=True, exist_ok=True) # it creates output folder and any misssing parent folder if it doesnt exist 
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.title(f"{label} {stage} - confusion matrix")
    plt.savefig(OUT_DIR / f"{label}_confusion_matrix_{stage}.png", dpi=150, bbox_inches="tight")
    plt.close()
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title(f"{label} {stage} - ROC")
    plt.savefig(OUT_DIR / f"{label}_roc_{stage}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return metrics


def run_baseline(label, name, make_clf):
    X_train, X_test, y_train, y_test = load_own_splits()
    model = _pipeline(make_clf())

    cv_f1 = cross_val_score(model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"{name} baseline CV F1: {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")
    print(f"{name} baseline CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

    start = time.time()
    model.fit(X_train, y_train)
    fit_seconds = time.time() - start
    train_acc = float(model.score(X_train, y_train))
    print(f"Training time: {fit_seconds:.1f}s | train accuracy: {train_acc:.4f}")

    test = _evaluate(model, X_test, y_test, label, "baseline")
    save_json({
        "experiment": f"{name} - baseline",
        "random_seed": SEED,
        "excluded_leakage_columns": LEAKY_COLUMNS,
        "rows": {"training": len(X_train), "test": len(X_test)},
        "cv_5fold_on_train": {
            "f1": {"mean": float(cv_f1.mean()), "std": float(cv_f1.std())},
            "roc_auc": {"mean": float(cv_auc.mean()), "std": float(cv_auc.std())},
        },
        "fit_seconds": fit_seconds,
        "train_accuracy": train_acc,
        "test": test,
    }, OUT_DIR / f"classification_{label}_baseline.json")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACT_DIR / f"classification_{label}_baseline.pkl")


def run_tuned(label, name, make_clf, param_grid):
    X_train, X_test, y_train, y_test = load_own_splits()
    search = GridSearchCV(_pipeline(make_clf()), param_grid, cv=5, scoring="roc_auc",
                          n_jobs=-1, verbose=1)
    start = time.time()
    search.fit(X_train, y_train)
    search_seconds = time.time() - start

    best = search.best_estimator_
    i = search.best_index_
    cv_std = float(search.cv_results_["std_test_score"][i])
    print(f"GridSearch time: {search_seconds:.1f}s")
    print("Best params:", search.best_params_)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f} +/- {cv_std:.4f}")
    print(f"Refit time: {search.refit_time_:.2f}s")
    train_acc = float(best.score(X_train, y_train))
    print(f"Train accuracy: {train_acc:.4f}")

    test = _evaluate(best, X_test, y_test, label, "tuned")
    save_json({
        "experiment": f"{name} - tuned",
        "random_seed": SEED,
        "excluded_leakage_columns": LEAKY_COLUMNS,
        "rows": {"training": len(X_train), "test": len(X_test)},
        "search_method": f"GridSearchCV, {len(search.cv_results_['params'])} candidates, cv=5, scoring=roc_auc",
        "search_space": param_grid,
        "best_params": search.best_params_,
        "cv_5fold_on_train": {"roc_auc": {"mean": float(search.best_score_), "std": cv_std}},
        "search_total_seconds": search_seconds,
        "refit_seconds": float(search.refit_time_),
        "train_accuracy": train_acc,
        "test": test,
    }, OUT_DIR / f"classification_{label}_tuning.json")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(best, ARTIFACT_DIR / f"classification_{label}_tuned.pkl")


def main(label, name, make_clf, param_grid):
    parser = argparse.ArgumentParser()      # python -m src.classification_mlp --stage tuned
    parser.add_argument("--stage", choices=["baseline", "tuned", "both"], default="both")
    args = parser.parse_args()
    if args.stage in ("baseline", "both"):
        run_baseline(label, name, make_clf)
    if args.stage in ("tuned", "both"):
        run_tuned(label, name, make_clf, param_grid)