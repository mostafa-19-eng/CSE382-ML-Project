from sklearn.pipeline import Pipeline
from src.classification_common import load_splits
from src.lda_analysis import steps_for


def build(name):
    X, _, _, y, _, _ = load_splits()
    model = Pipeline(steps_for(name))
    return model.fit(X, y if name == "lda" else None), X
