"""Person B classification experiments: Random Forest, PCA, and LDA.

Run from the project root with:
    python -m src.classification_pca_lda

All learned preprocessing and dimensionality-reduction steps stay inside each
scikit-learn pipeline, so grouped cross-validation fits them on each fold only.
The reserved final test split is never evaluated by this experiment.
"""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.classification_data import (
    RANDOM_SEED,
    cv_groups,
    load_classification_splits,
    make_cv,
)
from src.preprocessing import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase1" / "person_b_classification_pca_lda.json"
PCA_PLOT_PATH = PROJECT_ROOT / "outputs" / "phase1" / "person_b_pca_explained_variance.png"

PCA_VARIANCE_TARGET = 0.95
CV_FOLDS = 3
N_SEARCH_ITERATIONS = 4
POSITIVE_LABEL = 1
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}
PARAM_DISTRIBUTIONS = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 20],
    "classifier__min_samples_leaf": [1, 3],
    "classifier__max_features": ["sqrt", 0.5],
}


def to_dense_array(features):
    """Convert the one-hot sparse matrix only when PCA or LDA requires it."""
    return features.toarray() if sparse.issparse(features) else np.asarray(features)


def build_classifier(classifier_name):
    """Create one of the supervised models used in the comparison."""
    if classifier_name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)
    if classifier_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
    raise ValueError(f"Unknown classifier: {classifier_name}")


def build_pipeline(classifier_name, reduction=None):
    """Create a leakage-safe classification pipeline.

    ``reduction`` may be ``None``, ``"pca"``, or ``"lda"``. PCA selects the
    smallest component count retaining at least 95% of training-fold variance.
    """
    steps = [("preprocessor", build_preprocessor())]
    if reduction == "pca":
        steps.extend([
            ("densify", FunctionTransformer(to_dense_array, validate=False)),
            ("reduction", PCA(
                n_components=PCA_VARIANCE_TARGET,
                svd_solver="full",
            )),
        ])
    elif reduction == "lda":
        steps.extend([
            ("densify", FunctionTransformer(to_dense_array, validate=False)),
            ("reduction", LinearDiscriminantAnalysis(n_components=1)),
        ])
    elif reduction is not None:
        raise ValueError(f"Unknown dimensionality reduction: {reduction}")
    steps.append(("classifier", build_classifier(classifier_name)))
    return Pipeline(steps)


def validation_metrics(model, X_val, y_val):
    """Return threshold, probability, and class-wise validation metrics."""
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]
    matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    return {
        "accuracy": round(float(accuracy_score(y_val, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_val, predictions)), 4),
        "precision": round(float(precision_score(
            y_val, predictions, pos_label=POSITIVE_LABEL, zero_division=0
        )), 4),
        "recall": round(float(recall_score(
            y_val, predictions, pos_label=POSITIVE_LABEL, zero_division=0
        )), 4),
        "f1": round(float(f1_score(
            y_val, predictions, pos_label=POSITIVE_LABEL, zero_division=0
        )), 4),
        "roc_auc": round(float(roc_auc_score(y_val, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_val, probabilities)), 4),
        "specificity": round(
            float(true_negative / (true_negative + false_positive)), 4
        ) if true_negative + false_positive else 0.0,
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "classification_report": classification_report(
            y_val,
            predictions,
            labels=[0, 1],
            target_names=["Not canceled", "Canceled"],
            output_dict=True,
            zero_division=0,
        ),
    }


def cross_validation_metrics(model, X_train, y_train, groups):
    """Score all requested metrics using grouped folds on training data only."""
    results = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=make_cv(n_splits=CV_FOLDS),
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    scores = {}
    for metric in SCORING:
        fold_scores = results[f"test_{metric}"]
        scores[metric] = {
            "fold_scores": [round(float(score), 4) for score in fold_scores],
            "mean": round(float(np.mean(fold_scores)), 4),
            "std": round(float(np.std(fold_scores)), 4),
        }
    scores["mean_fit_seconds"] = round(float(np.mean(results["fit_time"])), 2)
    return scores


def best_search_cv_metrics(search):
    """Return each metric's fold scores for the selected search candidate."""
    best_index = search.best_index_
    results = search.cv_results_
    metrics = {}
    for metric in SCORING:
        fold_scores = [
            float(results[f"split{fold}_test_{metric}"][best_index])
            for fold in range(CV_FOLDS)
        ]
        metrics[metric] = {
            "fold_scores": [round(score, 4) for score in fold_scores],
            "mean": round(float(results[f"mean_test_{metric}"][best_index]), 4),
            "std": round(float(results[f"std_test_{metric}"][best_index]), 4),
        }
    return metrics


def analyze_pca(X_train):
    """Fit PCA on the outer training partition and record its variance curve."""
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)
    dense = to_dense_array(transformed)
    pca = PCA(n_components=PCA_VARIANCE_TARGET, svd_solver="full")
    pca.fit(dense)

    explained = pca.explained_variance_ratio_.astype(float)
    cumulative = np.cumsum(explained)
    return {
        "variance_threshold": PCA_VARIANCE_TARGET,
        "component_count": int(pca.n_components_),
        "total_explained_variance": round(float(cumulative[-1]), 6),
        "explained_variance_ratio_by_component": [
            round(float(value), 6) for value in explained
        ],
        "cumulative_explained_variance_by_component": [
            round(float(value), 6) for value in cumulative
        ],
    }


def save_pca_plot(pca_analysis):
    """Save the training-only PCA explained-variance curve."""
    cumulative = pca_analysis["cumulative_explained_variance_by_component"]
    component_count = pca_analysis["component_count"]
    components = np.arange(1, len(cumulative) + 1)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(components, cumulative, marker="o", markersize=3)
    axis.axhline(
        PCA_VARIANCE_TARGET,
        color="tab:red",
        linestyle="--",
        label=f"{PCA_VARIANCE_TARGET:.0%} variance target",
    )
    axis.axvline(
        component_count,
        color="tab:green",
        linestyle=":",
        label=f"{component_count} components",
    )
    axis.set(
        xlabel="Number of principal components",
        ylabel="Cumulative explained variance",
        title="Person B PCA component selection (training data only)",
        ylim=(0, 1.02),
    )
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    PCA_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PCA_PLOT_PATH, dpi=160)
    plt.close(fig)


def run_experiments():
    X_train, X_val, y_train, y_val, metadata = load_classification_splits()
    groups = cv_groups(X_train)
    pca_analysis = analyze_pca(X_train)
    save_pca_plot(pca_analysis)

    comparisons = {}
    fitted_models = {}
    comparison_specs = {
        "logistic_regression": (None, "pca", "lda"),
        "random_forest": (None, "pca"),
    }
    for classifier_name, reductions in comparison_specs.items():
        comparisons[classifier_name] = {}
        fitted_models[classifier_name] = {}
        for reduction in reductions:
            model = build_pipeline(classifier_name, reduction)
            cv_scores = cross_validation_metrics(model, X_train, y_train, groups)
            model.fit(X_train, y_train)
            result = {
                "reduction": reduction or "original",
                "cross_validation": cv_scores,
                "validation_metrics": validation_metrics(model, X_val, y_val),
            }
            if reduction == "pca":
                result["fitted_pca_components"] = int(
                    model.named_steps["reduction"].n_components_
                )
            elif reduction == "lda":
                result["fitted_lda_components"] = int(
                    model.named_steps["reduction"].n_components
                )
            comparisons[classifier_name][result["reduction"]] = result
            fitted_models[classifier_name][result["reduction"]] = model

    baseline_model = fitted_models["random_forest"]["original"]
    baseline = {
        "experiment": "Random Forest Classifier - baseline (untuned)",
        "model_parameters": baseline_model.named_steps["classifier"].get_params(
            deep=False
        ),
        **comparisons["random_forest"]["original"],
    }

    tuning_pipeline = build_pipeline("random_forest")
    search = RandomizedSearchCV(
        estimator=tuning_pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=N_SEARCH_ITERATIONS,
        scoring=SCORING,
        refit="f1",
        cv=make_cv(n_splits=CV_FOLDS),
        n_jobs=1,
        random_state=RANDOM_SEED,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )
    start = perf_counter()
    search.fit(X_train, y_train, groups=groups)
    tuning_seconds = perf_counter() - start

    tuned = {
        "experiment": "Random Forest Classifier - hyperparameter tuned",
        "selection_metric": "f1",
        "search": {
            "method": "RandomizedSearchCV",
            "cv": "StratifiedGroupKFold",
            "cv_folds": CV_FOLDS,
            "n_iter": N_SEARCH_ITERATIONS,
            "search_space": PARAM_DISTRIBUTIONS,
            "best_params": search.best_params_,
            "best_cv_metrics": best_search_cv_metrics(search),
            "tuning_and_refit_seconds": round(tuning_seconds, 2),
        },
        "validation_metrics": validation_metrics(search.best_estimator_, X_val, y_val),
    }

    results = {
        "task": "Predict booking cancellation (IsCanceled)",
        **metadata,
        "positive_label": POSITIVE_LABEL,
        "cross_validation": {
            "method": "StratifiedGroupKFold",
            "folds": CV_FOLDS,
            "grouping": "identical input-feature rows kept together",
            "selection_metric_for_tuning": "f1",
        },
        "baseline": baseline,
        "tuned_model": tuned,
        "pca_analysis": pca_analysis,
        "supervised_model_comparisons": comparisons,
        "final_test_evaluated": False,
        "artifacts": {
            "pca_explained_variance_plot": str(PCA_PLOT_PATH.relative_to(PROJECT_ROOT)),
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def main():
    results = run_experiments()
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved PCA plot to: {PCA_PLOT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
