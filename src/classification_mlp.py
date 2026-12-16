"""Classification model 2: MLP (baseline + tuned)."""
from sklearn.neural_network import MLPClassifier

from src.classification_common import SEED
from src.classification_runner import main

PARAM_GRID = {
    "clf__hidden_layer_sizes": [(100,), (256,), (128, 64), (256, 128)],
    "clf__alpha": [0.0001, 0.001, 0.01],
    "clf__activation": ["relu", "tanh"],
}


def make_mlp():
    return MLPClassifier(hidden_layer_sizes=(100,), activation="relu", solver="adam",
                         max_iter=500, early_stopping=True, random_state=SEED)


if __name__ == "__main__":
    main("mlp", "MLP", make_mlp, PARAM_GRID)