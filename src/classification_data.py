"""Shared data setup for the IsCanceled classification task (Person B, Milestone 2).

Same idea as the regression split: identical input rows are kept together, so a
duplicate booking can never sit in train AND validation/test.

Usage from the project root:
    from src.classification_data import load_classification_splits, make_cv, cv_groups
    X_train, X_val, y_train, y_val, meta = load_classification_splits()

The final test set is NOT returned there. Call load_final_test() once, at the very
end, for the single selected model only.
"""
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "H2_cleaned_deduplicated.csv"
TARGET = "IsCanceled"
RANDOM_SEED = 42
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES + ["ArrivalDateMonth"]


def _load(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    # Group by the INPUTS only (never the label).
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return df, X, y, groups


def _split_indices(X, y, groups):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    dev_idx, test_idx = next(outer.split(X, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    tr, va = next(inner.split(X.iloc[dev_idx], y.iloc[dev_idx], groups[dev_idx]))
    train_idx, val_idx = dev_idx[tr], dev_idx[va]
    assert not set(groups[train_idx]) & set(groups[val_idx])
    assert not set(groups[train_idx]) & set(groups[test_idx])
    assert not set(groups[val_idx]) & set(groups[test_idx])
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(X)
    return train_idx, val_idx, test_idx


def load_classification_splits(data_path=DATA_PATH):
    """Return X_train, X_val, y_train, y_val, metadata. Final test stays hidden."""
    df, X, y, groups = _load(data_path)
    train_idx, val_idx, test_idx = _split_indices(X, y, groups)
    meta = {
        "dataset": "data/H2_cleaned_deduplicated.csv",
        "dataset_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "rows": {"total": len(df), "training": len(train_idx),
                 "validation": len(val_idx), "reserved_final_test_not_evaluated": len(test_idx)},
        "cancel_rate": {"train": round(float(y.iloc[train_idx].mean()), 4),
                        "validation": round(float(y.iloc[val_idx].mean()), 4),
                        "test": round(float(y.iloc[test_idx].mean()), 4)},
        "split_method": "Two-stage GroupShuffleSplit on input-feature hashes",
        "random_seed": RANDOM_SEED,
        "final_test_evaluated": False,
        "input_features": FEATURES,
    }
    return X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx], meta


def load_final_test(data_path=DATA_PATH):
    """Use ONCE, at the very end, for the single selected model."""
    _, X, y, groups = _load(data_path)
    _, _, test_idx = _split_indices(X, y, groups)
    return X.iloc[test_idx], y.iloc[test_idx]


def cv_groups(X):
    """Group ids for cross-validation on a training frame."""
    return pd.util.hash_pandas_object(X[FEATURES], index=False).to_numpy()


def make_cv(n_splits=5):
    """Stratified (keeps cancel rate) + grouped (keeps duplicates together) CV.
    Use as: cross_validate(pipe, X_train, y_train, groups=cv_groups(X_train), cv=make_cv())"""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)


if __name__ == "__main__":
    X_train, X_val, y_train, y_val, meta = load_classification_splits()
    print("rows:", meta["rows"])
    print("cancel rate:", meta["cancel_rate"])
    pre = build_preprocessor()
    Xt = pre.fit_transform(X_train)   # fitted on TRAIN only
    Xv = pre.transform(X_val)
    print("processed train/val shapes:", Xt.shape, Xv.shape)
    print("OK: no group overlap between train / validation / test.")
