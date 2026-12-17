"""Shared helpers for Person B: data, split, preprocessing, metrics."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.preprocessing import build_preprocessor

DATA_PATH = Path("data/H2_cleaned_deduplicated.csv")
OUT_DIR = Path("outputs/phase2")
ARTIFACT_DIR = Path("artifacts")  # fitted models: local only, excluded from ZIP/git
SEED = 42

# Present in the file but unknown at booking time / set after the booking -> leakage risk
LEAKY_COLUMNS = ["AssignedRoomType", "BookingChanges", "RoomMismatch"]


def load_splits():
    """Stratified 64/16/20 train/validation/final-test split (same sizes as the team's regression split)."""
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["IsCanceled"] + [c for c in LEAKY_COLUMNS if c in df.columns])
    y = df["IsCanceled"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.20, random_state=SEED, stratify=y_tmp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor():
    """Team preprocessor, forced to dense output (PCA, LDA and HistGB need dense)."""
    pre = build_preprocessor()
    pre.set_params(sparse_threshold=0.0)
    return pre


def build_classifiers():
    return {
        "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)