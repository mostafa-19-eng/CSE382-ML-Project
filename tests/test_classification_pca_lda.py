import numpy as np
import pandas as pd

from src.classification_data import FEATURES
from src.classification_pca_lda import build_pipeline
from src.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)


def _small_classification_frame():
    rows = []
    for index in range(40):
        row = {feature: float(index % 7) for feature in NUMERICAL_FEATURES}
        row.update({feature: f"category_{index % 3}" for feature in CATEGORICAL_FEATURES})
        row.update({feature: index % 2 for feature in BINARY_FEATURES})
        row["ArrivalDateMonth"] = (
            "January" if index % 2 == 0 else "July"
        )
        rows.append(row)
    frame = pd.DataFrame(rows, columns=FEATURES)
    labels = np.tile([0, 1], 20)
    return frame, labels


def test_pca_and_lda_transformations_stay_inside_fitted_pipeline():
    X, y = _small_classification_frame()

    for reduction in ("pca", "lda"):
        model = build_pipeline("logistic_regression", reduction)
        model.fit(X, y)

        assert "preprocessor" in model.named_steps
        assert "reduction" in model.named_steps
        assert len(model.predict(X)) == len(y)

    assert model.named_steps["reduction"].n_components == 1
