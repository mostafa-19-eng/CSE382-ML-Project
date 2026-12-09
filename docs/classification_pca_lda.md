# Classification Model 3, PCA and LDA (Person B)

## 1. Setup

| Item | Value |
|---|---|
| Task | Predict `IsCanceled` at booking creation |
| Dataset | `data/H2_cleaned_deduplicated.csv` (52,145 rows, 0 duplicate rows) |
| Class balance | 69.8% not canceled / 30.2% canceled |
| Split | Stratified 80/20 for the final test set, then stratified 80/20 train/validation of the remainder |
| Sizes | Train 33,372 / Validation 8,344 / Final test 10,429 (reserved, not evaluated) |
| Seed | 42 |
| Preprocessing | Team pipeline `build_preprocessor()` (median/most-frequent imputation, scaling, one-hot encoding, cyclical month encoding), fitted on training data only inside every pipeline and CV fold. 570 features after preprocessing. |
| Excluded columns | `AssignedRoomType`, `BookingChanges`, `RoomMismatch` (assigned or changed after the booking is made, so they can leak the outcome) |
| Metrics | Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC. Because only 30% of bookings are canceled, F1 and PR-AUC are the main metrics. |

All selection used the training set (5-fold stratified CV) and the validation set. The final test set was not used.

## 2. Third classifier: HistGradientBoosting

HistGradientBoostingClassifier is a boosting ensemble, so it also covers the team requirement of at least one ensemble/boosting model.

### Baseline (default parameters)

Validation: accuracy 0.8194, precision 0.7247, recall 0.6491, F1 0.6848, ROC-AUC 0.8863, PR-AUC 0.7788.
Confusion matrix: TN 5200, FP 622, FN 885, TP 1637.

### Tuning

- Method: RandomizedSearchCV, 12 sampled configurations out of 648 possible, 5-fold stratified CV on the training set, scoring = PR-AUC (`average_precision`).
- Search space:

| Parameter | Values |
|---|---|
| learning_rate | 0.03, 0.05, 0.1, 0.2 |
| max_iter | 200, 400, 600 |
| max_leaf_nodes | 15, 31, 63 |
| min_samples_leaf | 20, 50, 100 |
| l2_regularization | 0.0, 0.1, 1.0 |
| class_weight | None, balanced |

- Best configuration: learning_rate 0.03, max_iter 400, max_leaf_nodes 63, min_samples_leaf 20, l2_regularization 1.0, class_weight None.
- Time: 494 s (about 8.2 minutes) for the search plus the final refit. One fit of the best configuration takes about 18.3 s per fold.

### Results

5-fold CV on the training set (best configuration):

| Metric | Mean | Std |
|---|---|---|
| Accuracy | 0.8193 | 0.0022 |
| Precision | 0.7300 | 0.0059 |
| Recall | 0.6387 | 0.0037 |
| F1 | 0.6813 | 0.0032 |
| ROC-AUC | 0.8905 | 0.0033 |
| PR-AUC | 0.7846 | 0.0048 |

Validation set, baseline vs tuned:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline | 0.8194 | 0.7247 | 0.6491 | 0.6848 | 0.8863 | 0.7788 |
| Tuned | 0.8190 | 0.7225 | 0.6515 | 0.6852 | 0.8884 | 0.7837 |

Tuned confusion matrix: TN 5191, FP 631, FN 879, TP 1643.

Tuning gave a gain of +0.0049 in PR-AUC and +0.0004 in F1. The PR-AUC gain is about the size of the CV standard deviation (0.0048) and the F1 gain is far below its CV standard deviation (0.0032), so the tuned model is not clearly better than the default one. The default parameters of this model were already close to a good solution. Four of the six best values lie at the edge of the search space (learning rate 0.03, 63 leaf nodes, min_samples_leaf 20, l2 1.0), so a wider search might still add a small gain.

The tuned model finds 1,643 of the 2,522 real cancellations (recall 0.65) and 72% of its cancellation predictions are correct (precision 0.72). About 35% of real cancellations are missed.

Plots: `outputs/phase2/classification_hgb_curves.png` (confusion matrix, ROC and precision-recall curves, validation set).

![HistGradientBoosting curves](../outputs/phase2/classification_hgb_curves.png)

## 3. PCA

PCA was fitted on the training set only. It was placed inside the model pipeline for every comparison, so it never sees validation data.

### Explained variance and component choice

The preprocessing produces 570 features. The number of principal components needed:

| Explained variance | Components |
|---|---|
| 90% | 20 |
| 95% | 28 |
| 99% | 72 |

I chose **95% (28 components)** for the saved transformation (`artifacts/preprocessor_pca95.joblib`). It reduces the input by about 20 times while keeping nearly all the variance. The 99% setting (72 components) is also reported, because it comes closer to the original features.

![PCA explained variance](../outputs/phase2/pca_explained_variance.png)

### With vs without PCA (validation set)

| Classifier | Features | Components | F1 | PR-AUC | ROC-AUC | Accuracy | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | No PCA | 570 | 0.5908 | 0.6815 | 0.8360 | 0.7797 | 5.9 |
| Logistic Regression | PCA 90% | 20 | 0.5275 | 0.6201 | 0.7676 | 0.7703 | 3.0 |
| Logistic Regression | PCA 95% | 28 | 0.5701 | 0.6350 | 0.8192 | 0.7712 | 2.9 |
| Logistic Regression | PCA 99% | 72 | 0.5833 | 0.6731 | 0.8319 | 0.7768 | 2.2 |
| Random Forest | No PCA | 570 | 0.6777 | 0.7694 | 0.8813 | 0.8209 | 6.2 |
| Random Forest | PCA 90% | 20 | 0.6051 | 0.6958 | 0.8283 | 0.7929 | 4.5 |
| Random Forest | PCA 95% | 28 | 0.6552 | 0.7408 | 0.8644 | 0.8098 | 4.9 |
| Random Forest | PCA 99% | 72 | 0.6492 | 0.7472 | 0.8671 | 0.8073 | 6.5 |

Both classifiers use default parameters (Logistic Regression `max_iter=2000`, Random Forest 200 trees).

Findings:

- No PCA setting beat the original features for either classifier. At 95%, F1 drops by 0.021 for Logistic Regression and by 0.023 for Random Forest. At 90% the drop is larger (0.063 and 0.073).
- More components recover most of the loss. At 99% the loss is 0.0075 F1 for Logistic Regression and 0.0285 for Random Forest, and the PR-AUC for Random Forest at 99% (0.7472) is higher than at 95% (0.7408).
- PCA keeps the directions with the most variance and ignores the target. Directions that matter for cancellations but carry little variance (for example rare one-hot categories) may be discarded.
- Fit times are small and similar for all variants, so PCA gives no meaningful time saving on this dataset.

## 4. LDA

LDA is supervised, so it was fitted inside the pipeline on training data only. With two classes LDA gives at most one component (n_classes - 1), so every classifier receives a single feature.

### Original vs PCA vs LDA (validation set)

| Classifier | Features | Dim. | F1 | PR-AUC | ROC-AUC | Accuracy | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | Original | 570 | 0.5908 | 0.6815 | 0.8360 | 0.7797 | 5.0 |
| Logistic Regression | PCA 95% | 28 | 0.5701 | 0.6350 | 0.8192 | 0.7712 | 1.7 |
| Logistic Regression | LDA | 1 | 0.5908 | 0.6748 | 0.8304 | 0.7782 | 3.1 |
| Random Forest | Original | 570 | 0.6777 | 0.7694 | 0.8813 | 0.8209 | 5.4 |
| Random Forest | PCA 95% | 28 | 0.6552 | 0.7408 | 0.8644 | 0.8098 | 4.1 |
| Random Forest | LDA | 1 | 0.5145 | 0.5572 | 0.7565 | 0.7061 | 3.1 |

Findings:

- With Logistic Regression, one LDA feature matches all 570 original features in F1 (0.5908 vs 0.5908) and loses only 0.0067 in PR-AUC. This is consistent with both methods being linear: a single LDA direction can keep most of what a linear classifier uses.
- With Random Forest, LDA drops F1 from 0.6777 to 0.5145. A forest depends on nonlinear patterns and feature interactions, and one linear projection removes them.
- On Logistic Regression, LDA is better than PCA 95% (F1 0.5908 vs 0.5701, PR-AUC 0.6748 vs 0.6350) with 1 feature instead of 28, because LDA uses the class labels when it builds its feature.

![LDA projection](../outputs/phase2/lda_projection.png)

The fitted transformation is saved in `artifacts/preprocessor_lda.joblib` (preprocessor + LDA).

## 5. Comparison with reference models (same split, validation set)

| Model | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|
| HistGradientBoosting (tuned) | 0.6852 | 0.7837 | 0.8884 |
| HistGradientBoosting (baseline) | 0.6848 | 0.7788 | 0.8863 |
| Random Forest (default) | 0.6777 | 0.7694 | 0.8813 |
| Logistic Regression (default) | 0.5908 | 0.6815 | 0.8360 |

HistGradientBoosting is the strongest of the models run on this split. The gap to the untuned Random Forest is small (F1 +0.0075, PR-AUC +0.0143), and both are far above Logistic Regression. The Random Forest and Logistic Regression rows use default parameters and come from the PCA/LDA comparison, not from a separate tuning run.

## 6. Reproduction

```
python -m src.classification_model3 --model hgb
python -m src.pca_analysis
python -m src.lda_analysis
```

Outputs are written to `outputs/phase2/` (`classification_hgb_baseline.json`, `classification_hgb_tuning.json`, `classification_hgb_curves.png`, `pca_comparison.json`, `pca_explained_variance.png`, `lda_comparison.json`, `lda_projection.png`). Fitted models are written to `artifacts/` and are not committed.

## 7. Limitations

- All numbers are from the validation set. The final test set (10,429 rows) has not been evaluated.
- Only 12 of the 648 possible HistGradientBoosting configurations were tried, and the best values sit at the edge of the search space.
- The PCA and LDA comparisons use one validation split with default classifier parameters, with no CV, so small differences (below about 0.01 F1) should not be treated as real.
