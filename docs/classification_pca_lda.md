# Person B: Classification model 3, PCA, and LDA

## What this experiment does

`src/classification_pca_lda.py` provides:

- An untuned Random Forest classification baseline and a RandomizedSearchCV-tuned Random Forest.
- Grouped cross-validation and validation-set accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, specificity, confusion matrices, and class-wise reports.
- PCA component selection from the training partition, choosing the fewest components that retain at least 95% of its variance.
- Comparisons of Logistic Regression and Random Forest with the original features and PCA features, plus Logistic Regression with LDA features.

The Logistic Regression comparisons are included so the results can be discussed alongside Person D's classifier. All comparisons within this experiment use the same project split and preprocessing.

## Leakage prevention

The experiment uses `load_classification_splits()` and `make_cv()` from `src/classification_data.py`. Identical input rows stay in one split/fold. The reserved final test set is not scored. Imputation, scaling, one-hot encoding, PCA, and LDA are all pipeline steps and are refitted within each cross-validation fold; validation data is transformed by the fitted training pipeline.

PCA's 95% variance threshold is applied separately inside each training fold. LDA is supervised and is likewise fitted only on each training fold. The explained-variance plot uses a separate PCA fit on the outer training partition only; it does not use validation or final-test rows. The validation partition is used only for the final comparison metrics after model fitting.

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.classification_pca_lda
```

The run writes detailed metrics to `outputs/phase1/person_b_classification_pca_lda.json` and the PCA cumulative explained-variance plot to `outputs/phase1/person_b_pca_explained_variance.png`.
