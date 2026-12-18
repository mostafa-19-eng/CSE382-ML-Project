"""Reconstruct the tuned pipelines without invoking search or evaluation."""
import json
from sklearn.tree import DecisionTreeClassifier
from src import classification_common as common
from src import classification_runner as runner
from src.classification_mlp import make_mlp
from src.classification_model3 import MODELS, new_pipeline


def training(name):
    if name == "hgb":
        X, _, _, y, _, _ = common.load_splits()
    else:
        X, _, y, _ = runner.load_own_splits()
    return X, y


def build(name):
    X, y = training(name)
    record = json.loads((common.OUT_DIR / f"classification_{name}_tuning.json").read_text())
    params = record["best_params"]
    if name == "mlp":
        params["clf__hidden_layer_sizes"] = tuple(params["clf__hidden_layer_sizes"])
        model = runner._pipeline(make_mlp())
    elif name == "dt":
        model = runner._pipeline(DecisionTreeClassifier(random_state=common.SEED))
    elif name == "hgb":
        model = new_pipeline(MODELS[name])
    else:
        raise ValueError(name)
    if len(X) != record["rows"]["training"] or X.shape[1] != 27:
        raise ValueError("Classification split or schema changed")
    return model.set_params(**params).fit(X, y), X


def booking_features(X):
    return X.assign(TotalGuests=X.Adults + X.Children + X.Babies)
