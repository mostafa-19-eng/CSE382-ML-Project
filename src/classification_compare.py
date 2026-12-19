"""Three-model comparison, selection by mean 5-fold CV ROC-AUC, and one-time final test."""
import argparse
import json
from os import close

import joblib

from src.classification_common import ARTIFACT_DIR, OUT_DIR, save_json
from src.classification_runner import _evaluate, load_own_splits

TIE_MARGIN = 0.003
SELECTION_PATH = OUT_DIR / "classification_selection.json"
MODELS = [
    ("dt", "Decision Tree", "classification_dt_tuned.pkl"),
    ("mlp", "MLP", "classification_mlp_tuned.pkl"),
    ("hgb", "HistGradientBoosting", "classification_hgb_tuned.joblib"),
]


def _load(name):
    return json.loads((OUT_DIR / name).read_text())


def _cv_auc(d):
    block = d["cv_5fold_on_train"]["roc_auc"]
    if isinstance(block, dict):
        return block["mean"], block.get("std")
    return block, d["cv_5fold_on_train"].get("roc_auc_std")


def _training_rows(d):
    r = d.get("rows", {})
    return r.get("training") or r.get("train")


def build_rows():
    rows = []
    for key, name, artifact in MODELS:
        base = _load(f"classification_{key}_baseline.json")
        tuned = _load(f"classification_{key}_tuning.json")
        base_auc, _ = _cv_auc(base)
        tuned_auc, tuned_std = _cv_auc(tuned)
        rows.append({
            "key": key,
            "model": name,
            "artifact": artifact,
            "baseline_cv_roc_auc": base_auc,
            "tuned_cv_roc_auc": tuned_auc,
            "tuned_cv_roc_auc_std": tuned_std,
            "training_rows": _training_rows(tuned),
            "fit_seconds": tuned.get("refit_seconds",
                                     tuned["cv_5fold_on_train"].get("fit_seconds_per_fold")),
            "search_seconds": tuned.get("search_total_seconds",
                                        tuned.get("search_plus_refit_seconds")),
        })
    return rows

   # select the dictionary with the max cv-roc-auc """
  # gets all the models in the margin and store it in close"""
  # returns the min of close in the refit time (chosen) and all the models in the margin(close) """
def select(rows):
    top = max(r["tuned_cv_roc_auc"] for r in rows)
    close = [r for r in rows if top - r["tuned_cv_roc_auc"] <= TIE_MARGIN]
    return min(close, key=lambda r: r["fit_seconds"]), close


def print_table(rows):
    print(f"{'model':<22}{'base CV AUC':>12}{'tuned CV AUC':>14}{'std':>8}"
          f"{'train rows':>12}{'fit s':>8}{'search s':>10}")
    for r in rows:
        std = f"{r['tuned_cv_roc_auc_std']:.4f}" if r["tuned_cv_roc_auc_std"] is not None else "-"
        print(f"{r['model']:<22}{r['baseline_cv_roc_auc']:>12.4f}{r['tuned_cv_roc_auc']:>14.4f}"
              f"{std:>8}{str(r['training_rows']):>12}{r['fit_seconds']:>8.1f}"
              f"{r['search_seconds']:>10.1f}")


def final_test(sel, force):
    if "final_test" in sel and not force:
        raise SystemExit("Final test already run. Use --force only if you must repeat it.")
    chosen = sel["selected"]
    model = joblib.load(ARTIFACT_DIR / chosen["artifact"])
    _, X_test, _, y_test = load_own_splits()
    print(f"Final test for {chosen['model']} on {len(X_test)} rows")
    metrics = _evaluate(model, X_test, y_test, chosen["key"], "final")
    sel["final_test"] = {"model": chosen["model"], "rows": len(X_test), "metrics": metrics}
    save_json(sel, SELECTION_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.final_test:
        final_test(json.loads(SELECTION_PATH.read_text()), args.force)
        return

    rows = build_rows()
    print_table(rows)
    chosen, close = select(rows)
    print(f"\nCriterion: highest tuned mean 5-fold CV ROC-AUC on training data; "
          f"models within {TIE_MARGIN} of the top are tie-broken by lower fit time.")
    print(f"Within margin: {[r['model'] for r in close]}")
    print(f"Selected: {chosen['model']}")

    sel = {
        "criterion": "mean 5-fold CV ROC-AUC (tuned, training data)",
        "tie_margin": TIE_MARGIN,
        "tie_break": "lower single-fit seconds",
        "models": rows,
        "selected": chosen,
    }
    if SELECTION_PATH.exists():
        old = json.loads(SELECTION_PATH.read_text())
        if "final_test" in old:
            sel["final_test"] = old["final_test"]
    save_json(sel, SELECTION_PATH)


if __name__ == "__main__":
    main()