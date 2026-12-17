"""Classification model 1: Decision Tree (baseline + tuned)."""
from sklearn.tree import DecisionTreeClassifier

from src.classification_common import SEED
from src.classification_runner import main

PARAM_GRID = {
    "clf__max_depth": [5, 10, 15, 20],
    "clf__min_samples_split": [20, 50, 100],
    "clf__min_samples_leaf": [10, 20, 50],
    "clf__criterion": ["gini", "entropy"],
}

if __name__ == "__main__":
    main("dt", "Decision Tree", lambda: DecisionTreeClassifier(random_state=SEED), PARAM_GRID)