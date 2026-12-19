"""Sensitivity checks cited in the report (Sections 1.5 and 2.6).

1. Drop the five borderline columns (refit, same hyperparameters, no retuning).
2. Widen the MLP (256,128) -> (512,256) -> (1024,512) with the other settings fixed.

Training rows only, 5-fold CV ROC-AUC. The test set is never touched.
Hyperparameters are read from the tuning JSONs.
    python -m src.classification_sensitivity            # everything
    python -m src.classification_sensitivity --only drop
    python -m src.classification_sensitivity --only wide
"""
import argparse
import json
import time

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.classification_common import OUT_DIR, SEED, load_splits, make_preprocessor, save_json
from src.classification_model3 import MODELS
from src.classification_runner import load_own_splits
from src.preprocessing import build_preprocessor

FIVE = ["DaysInWaitingList", "TotalOfSpecialRequests", "RequiredCarParkingSpaces",
        "ADR", "DepositType"]
WIDTHS = [(256, 128), (512, 256), (1024, 512)]

# loads the parameters of the tuned models 
def _params(name):
    with open(OUT_DIR / f"classification_{name}_tuning.json") as f:
        return {k.replace("clf__", ""): v for k, v in json.load(f)["best_params"].items()}

 # copy of the preprocessed data but with the removed columns
def without(pre, drop):
    """Copy of the preprocessor with the given columns removed from every branch."""
    pre = clone(pre)
    pre.set_params(transformers=[(n, t, [c for c in cols if c not in drop])
                                 for n, t, cols in pre.transformers])
    return pre


def cv_auc(pipe, X, y, cv, tag):
    t = time.time()
    r = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=2)
    out = {"roc_auc_mean": float(r["test_score"].mean()),
           "roc_auc_std": float(r["test_score"].std()),
           "fit_seconds_per_fold": float(r["fit_time"].mean())}
    print(f"{tag:38s} {out['roc_auc_mean']:.4f} +/- {out['roc_auc_std']:.4f}  "
          f"fit/fold {out['fit_seconds_per_fold']:.1f}s  ({time.time() - t:.0f}s)", flush=True)
    return out


def dt_pipe(drop):
    p = _params("dt")
    return Pipeline([("pre", without(build_preprocessor(), drop)),
                     ("clf", DecisionTreeClassifier(random_state=SEED, **p))])


def mlp_pipe(drop, hidden):
    p = _params("mlp")
    p["hidden_layer_sizes"] = hidden
    return Pipeline([("pre", without(build_preprocessor(), drop)),
                     ("clf", MLPClassifier(solver="adam", max_iter=500, early_stopping=True,
                                           random_state=SEED, **p))])


def hgb_pipe(drop):
    return Pipeline([("pre", without(make_preprocessor(), drop)),
                     ("clf", MODELS["hgb"]["build"]())]).set_params(
        **{f"clf__{k}": v for k, v in _params("hgb").items()})


def run_drop():
    res = {}
    X, _, y, _ = load_own_splits()
    print("\n== Drop columns: DT (our 3split, unshuffled 5-fold) ==")
    res["dt_all27"] = cv_auc(dt_pipe([]), X, y, 5, "DT all 27")
    for c in FIVE:
        res[f"dt_drop_{c}"] = cv_auc(dt_pipe([c]), X, y, 5, f"DT drop {c}")
    res["dt_drop_five"] = cv_auc(dt_pipe(FIVE), X, y, 5, "DT drop all five")
    print("\n== Drop all five: MLP (our split, unshuffled 5-fold) ==")
    res["mlp_all27"] = cv_auc(mlp_pipe([], (256, 128)), X, y, 5, "MLP all 27")
    res["mlp_drop_five"] = cv_auc(mlp_pipe(FIVE, (256, 128)), X, y, 5, "MLP drop all five")
    print("\n== Drop all five: HGB (B's split, shuffled 5-fold) ==")
    Xb, _, _, yb, _, _ = load_splits()
    cvb = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res["hgb_all27"] = cv_auc(hgb_pipe([]), Xb, yb, cvb, "HGB all 27")
    res["hgb_drop_five"] = cv_auc(hgb_pipe(FIVE), Xb, yb, cvb, "HGB drop all five")
    return res

 # tries the wider widths of the neural network(the widths are stored in WIDTHS)
def run_wide():
    X, _, y, _ = load_own_splits()
    print("\n== Wider MLP (our split, unshuffled 5-fold) ==")
    return {str(h): cv_auc(mlp_pipe([], h), X, y, 5, f"MLP {h}") for h in WIDTHS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["drop", "wide"])
    a = ap.parse_args()
    out = {"note": "CV ROC-AUC on training rows only; test set not used. "
                   "Fit times depend on the machine, only ratios are meaningful."}
    if a.only != "wide":
        out["drop_columns"] = run_drop()
    if a.only != "drop":
        out["wider_mlp"] = run_wide()
    path = OUT_DIR / "classification_sensitivity.json"
    save_json(out, path)
    print("\nSaved", path)


if __name__ == "__main__":
    main()
