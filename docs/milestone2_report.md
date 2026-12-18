# CSE382 Milestone 2 report

## City Hotel Booking Demand

HotelIQ integrates three models of booking behavior in one Streamlit application. Regression estimates Average Daily Rate (ADR), classification estimates the probability of cancellation, and unsupervised clustering describes booking segments. The project uses the City Hotel H2 extract throughout. All numerical results below are recorded experiments or descriptive checks on the supplied dataset. The P7 preparation reused those records and regenerated the fitted inference pipelines from the saved configurations. [Team repository](https://github.com/mostafa-19-eng/CSE382-ML-Project) · [Dataset publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

## 1. Data understanding and preparation

H2 contains 79,330 bookings and 31 source variables, with historical arrivals from July 2015 through August 2017. The source covers booking timing, stay length, party size, room, meal, sales channel, booking history, price, and final outcome. H1 Resort Hotel records are outside this analysis. The original source labels, including `ADR` and `IsCanceled`, are retained.

| Dataset | Bookings | Use |
| --- | ---: | --- |
| Original H2 | 79,330 | Data understanding and initial exploratory analysis |
| Cleaned H2 | 78,091 | Milestone 1 baselines and descriptive comparison |
| Deduplicated cleaned H2 | 52,145 | Milestone 2 model and transformation experiments |

Whitespace-padded null tokens were standardized. The original data audit recorded 75,641 missing companies, 8,131 missing agents, 24 missing countries and four missing child counts. Cleaning uses zero for missing `Agent`, `Company` and `Children`, and `Unknown` for missing `Country`. The raw file has 83,800 missing entries after normalization. Zero is an identifier sentinel for agent and company. It does not establish that a booking was made directly. Cleaning removed 1,208 nonpositive ADR rows, one ADR above 1,000, and 30 bookings with no guests. The cleaned file has no missing values and includes 32,972 canceled bookings (42.22%). The deduplicated file contains 15,763 cancellations (30.23%), so metrics from the two populations need separate interpretation. The cleaned ADR ranges from 0.50 to 510.00 and averages 106.88 in dataset units.

The cleaned file retained identical rows for Milestone 1 because repeated feature values can represent separate group bookings. The later deduplicated dataset removes 25,946 exact repeats from that file. This reduces identical rows across partitions at the cost of changing the frequency of repeated bookings. `TotalGuests` sums adults, children and babies. `RoomMismatch` compares reserved and assigned rooms for descriptive analysis and is excluded from fitted predictors. [Cleaning audit](eda_cleaning.md) · [H2 inputs](../data) · [EDA implementation](../src/Eda_first.py)

![Recorded ADR distribution](../outputs/adr_distribution.png)

Supervised pipelines fit median imputation and standardization to numerical columns, most-frequent imputation and one-hot encoding to categorical columns, and cyclical sine and cosine representation to the month. Agent and company are categorical. HGB, PCA and LDA use a dense form of the processed features where required. Regression has its own ADR-safe feature list. Unsupervised pipelines log-transform skewed lead time, weekday nights and historical booking counts before scaling, scale weekend nights and party size, encode trimmed categories with infrequent levels grouped, and use the cyclical month and repeat-guest flag. [Shared preprocessing](preprocessing.md) · [Regression preprocessing](../src/regression/regressionbaseline.py) · [Clustering preprocessing](../src/clustering/clustering_common.py)

## 2. Evaluation protocols

| Experiment | Development data | Reported evaluation |
| --- | --- | --- |
| Regression on deduplicated H2 | Seed 42. Two-stage grouped split by hashes of the 20 original ADR predictors. 33,415 training and 8,333 validation rows. | Grouped training CV and validation guided selection. The selected configurations were later fit on all 41,748 development rows for a single 10,397-row holdout evaluation. |
| Decision Tree and MLP classification | Seed 42. Stratified 41,716-row training partition. | Five stratified training folds, and archived results on the 10,429-row test partition. |
| HGB classification and PCA/LDA comparisons | Seed 42. Stratified 33,372 training, 8,344 validation and 10,429 held-out rows. | HGB tuning used five stratified training folds. HGB and feature representation comparisons in the demo archive use validation. A teammate branch later recorded a one-time final HGB test. |
| Clustering | K-Means and DBSCAN fit all 52,145 rows. Agglomerative fits a seeded 6,000-row sample. | Disjoint 3,000-row tuning and reporting samples from fitted data. DBSCAN separation scores exclude its noise labels. |

The classification holdout indices match across implementations. HGB's training and validation partitions together equal the Tree and MLP training partition. A shared outer split still leaves different development and CV protocols, so validation, training CV, test and unsupervised reporting metrics are labelled separately. Runtime artifacts are local development fits. The live example uses row 8107, which was available to the supervised development pipelines. It demonstrates the interface rather than generalization.

## 3. Regression

The target is ADR. The modelling question is the expected rate for a booking given its contemporaneous recorded attributes. Random Forest, XGBoost and HistGradientBoosting each have baseline and tuned experiments. Linear Regression is retained as a Milestone 1 reference on the earlier cleaned data. The Random Forest and XGBoost results share the main grouped experiment. HistGradientBoosting recorded a historical scikit-learn 1.9.1 environment and its own tuning record.

| Model | Configuration | Validation MAE | RMSE | R² | Archived fit or search plus refit (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Random Forest | Baseline | 10.5051 | 17.2192 | 0.8105 | 133.75 |
| Random Forest | Tuned V1 | 10.3037 | 16.6933 | 0.8219 | 947.06 |
| XGBoost | Baseline | 11.4163 | 17.2819 | 0.8091 | 0.46 |
| XGBoost | Tuned V3 | 9.8344 | 16.4170 | 0.8277 | 414.09 |
| HistGradientBoosting | Baseline | 11.9630 | 17.6305 | 0.8013 | 1.82 |
| HistGradientBoosting | Tuned V1 | 10.8546 | 16.6273 | 0.8233 | 203.74 |
| Voting Regressor | Equal-weight tuned ensemble | 9.9178 | 16.0507 | 0.8353 | 96.28 |
| Hybrid Residual | Voting plus residual correction | 9.8831 | 15.9703 | 0.8370 | — |

The three tuned individual models improved validation MAE over their baselines. XGBoost V3 had the lowest individual MAE. The team selected Hybrid Residual before the holdout evaluation for its lower validation RMSE and higher R² with comparable MAE. The voter averages the three tuned estimators equally. The residual HistGradientBoosting model learns errors from grouped three-fold out-of-fold voting predictions. The final estimate adds half of that learned correction to the vote. [Voting archive](../outputs/phase2/voting_regressor.json) · [Hybrid archive](../outputs/phase2/hybrid_residual_model.json)

| Development refit | Final MAE | Final MSE | Final RMSE | Final R² | Overlap-free MAE | Overlap-free RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 10.3040 | 292.8158 | 17.1119 | 0.8140 | 10.5953 | 17.3239 |
| XGBoost | 9.7355 | 282.9123 | 16.8200 | 0.8203 | 10.0511 | 16.9682 |
| HistGradientBoosting | 10.9822 | 294.4845 | 17.1606 | 0.8129 | 11.1010 | 17.2222 |
| Voting Regressor | 9.9398 | 273.1654 | 16.5277 | 0.8265 | 10.1783 | 16.6742 |
| Hybrid Residual | 9.9103 | 270.8801 | 16.4584 | 0.8279 | 10.1477 | 16.6062 |

The overlap-free diagnosis removes 905 of 10,397 test rows that share a 19-feature vector with development after `Country` is dropped for XGBoost and the residual component. The remaining 9,492 rows preserve both the Hybrid model's lower RMSE and XGBoost's lower MAE in the recorded results. The table describes the completed evaluation and did not determine a new winner. [Final regression record](../outputs/phase2/final_test_regression.json)

## 4. Cancellation classification

The target is `IsCanceled`. The intended use is a booking decision at which the agreed nightly rate is available. A moderate cancellation prevalence makes precision, recall, F1 and ROC-AUC or average precision informative alongside accuracy. The current structured feature set has 27 inputs before expansion. The Logistic Regression notebook is a historical reference, while the three required model families have saved baseline and tuned results.

| Model | Stage | Archive split | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Training CV ROC-AUC mean |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | Baseline | Test | 0.7771 | 0.6323 | 0.6277 | 0.6300 | 0.7357 | — | 0.7314 |
| Decision Tree | Tuned | Test | 0.8008 | 0.6913 | 0.6166 | 0.6518 | 0.8654 | — | 0.8663 |
| MLP | Baseline | Test | 0.8122 | 0.7006 | 0.6613 | 0.6804 | 0.8815 | — | 0.8787 |
| MLP | Tuned | Test | 0.8143 | 0.7335 | 0.6058 | 0.6635 | 0.8813 | — | 0.8837 |
| HistGradientBoosting | Baseline | Validation | 0.8194 | 0.7247 | 0.6491 | 0.6848 | 0.8863 | 0.7788 | 0.8881 |
| HistGradientBoosting | Tuned | Validation | 0.8190 | 0.7225 | 0.6515 | 0.6852 | 0.8884 | 0.7837 | 0.8905 |

| Tuned model and split | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: |
| Decision Tree test | 6,408 | 868 | 1,209 | 1,944 |
| MLP test | 6,582 | 694 | 1,243 | 1,910 |
| HGB validation | 5,191 | 631 | 879 | 1,643 |

Tuning improved the Tree's discrimination and F1. MLP tuning improved its training CV ROC-AUC and recorded test precision, while test recall and F1 declined. HGB tuning improved validation average precision by about 0.005, with little change in F1. HGB missed 879 of 2,522 validation cancellations. These results illustrate the trade-off between false alarms and missed cancellations. [Tree tuning](../outputs/phase2/classification_dt_tuning.json) · [MLP tuning](../outputs/phase2/classification_mlp_tuning.json) · [HGB tuning and CV metrics](../outputs/phase2/classification_hgb_tuning.json)

![Recorded HGB validation confusion matrix and curves](../outputs/phase2/classification_hgb_curves.png)

The classification workstream's commit `89a4d1b` chose tuned HGB by highest mean training CV ROC-AUC, with lower fit time as a tie-break inside 0.003. Its subsequent one-time HGB test recorded accuracy 0.8161, precision 0.7178, recall 0.6454, F1 0.6797 and ROC-AUC 0.8875 on 10,429 rows. The corresponding counts are TN 6,476, FP 800, FN 1,118 and TP 2,035. The HGB fit procedure, saved parameters and feature definition agree with the demo builder. The comparison uses differing CV training sizes and the test result belongs to that unmerged workstream. HGB remains the provisional application default pending team integration confirmation. [Archived classifier selection and final test](https://github.com/mostafa-19-eng/CSE382-ML-Project/blob/89a4d1b177ef4c98e5e774018c967be4ee37c5ef/outputs/phase2/classification_selection.json)

## 5. PCA and LDA

The dimensionality experiments use the HGB team's train/validation partition with Logistic Regression and Random Forest. Preprocessing yields 570 features. PCA 90%, 95% and 99% retain 20, 28 and 72 features respectively. The 95% representation provides a substantial reduction at a moderate validation cost and is the stored PCA transformation. LDA has one supervised discriminant for two classes. Both transformations are inside the fitted pipeline.

| Representation | Features | Logistic Regression F1 | Logistic Regression ROC-AUC | Random Forest F1 | Random Forest ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 570 | 0.5908 | 0.8360 | 0.6777 | 0.8813 |
| PCA 90% | 20 | 0.5275 | 0.7676 | 0.6051 | 0.8283 |
| PCA 95% | 28 | 0.5701 | 0.8192 | 0.6552 | 0.8644 |
| PCA 99% | 72 | 0.5833 | 0.8319 | 0.6492 | 0.8671 |
| LDA | 1 | 0.5908 | 0.8304 | 0.5145 | 0.7565 |

PCA 99% recovered most of Logistic Regression's F1 loss. The LDA discriminant matched its displayed original F1, with a small AUC loss. Random Forest benefited from keeping the original feature space and lost much more on the single LDA feature. These are single-validation experiments using default comparison classifiers, so small differences lack a stability estimate. [PCA records](../outputs/phase2/pca_comparison.json) · [LDA records](../outputs/phase2/lda_comparison.json) · [LDA projection](../outputs/phase2/lda_projection.png)

![Recorded cumulative explained variance](../outputs/phase2/pca_explained_variance.png)

## 6. Unsupervised segmentation

The input includes lead time, weekday and weekend nights, guest count, previous cancellations and completed bookings, repeat-guest status, meal, market, distribution, customer type and cyclical month. These characterize stay patterns, party size, prior behavior and booking channels without using a target. Full pairwise linkage for 52,145 bookings was estimated to require about 10.1 GiB for distances alone. A seeded sample made Agglomerative feasible. K-Means and DBSCAN used the full deduplicated dataset.

| Model | Configuration | Fit rows | Clusters | Reporting rows scored | Fit noise | Silhouette | Davies–Bouldin | Fit time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K-Means | Baseline, k=4 | 52,145 | 4 | 3,000 | 0% | 0.1338 | 1.8429 | 0.952 |
| K-Means | Optimized, k=3 | 52,145 | 3 | 3,000 | 0% | 0.1589 | 1.7759 | 0.580 |
| Agglomerative | Baseline, Ward k=4 | 6,000 | 4 | 3,000 | 0% | 0.1617 | 1.5483 | 1.442 |
| Agglomerative | Optimized, Ward k=3 | 6,000 | 3 | 3,000 | 0% | 0.1568 | 1.8385 | 1.446 |
| DBSCAN | Baseline, eps 1.50, min samples 10 | 52,145 | 11 | 2,927 | 2.54% | 0.2729 | 1.0237 | 8.861 |
| DBSCAN | Optimized, eps 1.50, min samples 20 | 52,145 | 4 | 2,880 | 3.90% | 0.3849 | 0.7339 | 8.699 |

Fit time and metrics above come from the committed comparison CSV used by HotelIQ. DBSCAN's separate full-fit non-noise Davies–Bouldin score changed from 1.0423 to 0.7682. Its optimized largest segment still contains 94.6% of bookings. The Agglomerative baseline had stronger reporting metrics than the tuned selection, whose tuning eligibility rules addressed tiny groups and dominant clusters. The practical live K-Means choice yields a 34,392-booking group with 90-day median lead time, a 17,109-booking group with eight-day median lead time, and a 644-booking group with 96.1% repeat guests and a Corporate modal market. Segments are descriptive and the algorithms' reporting populations differ. K-Means remains the provisional deployed assignment model.

The archived PCA projections use the common reporting sample. The Ward dendrogram illustrates a 60-booking subset. DBSCAN includes both full-fit labels plotted on that sample and a separately identified visualization-only sample fit. Its numerical scores use the full fits. [Comparison CSV](../outputs/clustering/phase2/comparison.csv) · [Profiles](../outputs/clustering/phase2/cluster_profiles.csv) · [Ward dendrogram](../outputs/clustering/phase2/hierarchical_dendrogram.png) · [DBSCAN projection](../outputs/clustering/phase2/pca_dbscan_optimized.png) · [Clustering report](clustering_phase2.md)

![Archived optimized K-Means projection](../outputs/clustering/phase2/pca_kmeans_optimized.png)

## 7. Optimization record

The recorded search files contain the complete candidate spaces, training-time details and validation data. The tables below identify the criterion, candidate count and winning configurations. Regression tuning used three training folds and negative MAE scoring or MAE-based selection. The XGBoost archive reports GroupKFold. The original working-directory splitter discrepancy prevents treating an unaudited reproduction of that tuning as equivalent.

| Model | Search and selection | Winning configuration |
| --- | --- | --- |
| Random Forest regression | Randomized, 8 candidates, best CV MAE 10.9980 | 100 trees, unlimited depth, minimum split 2, leaf 1, feature fraction 0.5 |
| XGBoost V3 | Randomized, 40 candidates, best CV MAE 10.5732 | 1,000 trees, depth 10, learning rate 0.08, subsample 0.90, column sample 0.90, minimum child weight 6, L2 0.5 |
| HistGradientBoosting regression | Randomized, 24 candidates, best CV MAE 11.3116 | 500 iterations, learning rate 0.05, 63 leaves, 40 samples per leaf, unrestricted depth, L2 0.1 |
| Decision Tree | Grid, 72 candidates, 5-fold ROC-AUC, 89.29 s search | Entropy, depth 15, split 100, leaf 10 |
| MLP | Grid, 24 candidates, 5-fold ROC-AUC, 960.99 s search | Hidden layers 256 and 128, tanh, alpha 0.01 |
| HistGradientBoosting classification | Randomized, 12 sampled of 648, 5-fold AP, 494.16 s search plus refit | 400 iterations, learning rate 0.03, 63 leaves, 20 samples per leaf, L2 1.0, no reweighting |
| K-Means | k=3–8; maximize tuning Silhouette | k=3 |
| Agglomerative | k=2–6 × Ward, average and complete; maximize tuning Silhouette among eligible cuts | Ward, k=3 |
| DBSCAN | eps 1.48, 1.50, 1.52 or 1.55 × min samples 10, 15 or 20; penalized internal selection | eps 1.50, min samples 20 |

Agglomerative eligibility requires groups to be represented in the tuning sample, each to cover at least 1% of fitted bookings and the largest to cover at most 95%. DBSCAN eligibility excludes undefined separation scores and fits above 30% noise. The DBSCAN scoring rule penalizes noise, large dominant clusters and very small groups in addition to Davies–Bouldin. [Random Forest space](../outputs/phase2/random_forest_tuning.json) · [XGBoost space](../outputs/phase2/xgboost_tuning.json) · [Regression HGB space](../outputs/phase2/hist_gradient_boosting_tuning.json) · [Clustering trial table](../outputs/clustering/phase2/parameter_search.csv)

## 8. Leakage audit

| Risk and task | Controls and remaining conditions |
| --- | --- |
| Final outcomes across tasks | Cleaning drops `ReservationStatus` and `ReservationStatusDate`. Supervised estimators isolate their target before fitting. Clustering's explicit feature list excludes `ADR`, `IsCanceled`, assigned room, room mismatch and booking changes. |
| ADR target and proxies in regression | Regression excludes `ADR` from inputs. Its inputs are arrival calendar, lead time, originally reserved room, meal, stay mix, party size and historical booking counts, plus market, distribution, deposit, customer type, repeat status and Country where used. Rates are predicted for those known booking attributes. Stay or party amendments and policy changes can invalidate the booking-time assumption for historical measurements. |
| Duplication and residual overfit in regression | Grouped splitting keeps identical 20-feature inputs together. Dropping Country makes additional vectors identical, so the 19-feature overlap diagnosis reports a restricted evaluation. The residual learns from out-of-fold predictions, avoiding a correction trained on in-sample voter errors. Regression's archived final test follows development selection. |
| Cancellation prediction point and booked ADR | Classification excludes assigned room, booking changes and derived room mismatch. Arrival, reserved room, meal, market, distribution, agent/company, party and earlier guest history are usable if known at the scoring point. ADR is usable only as the agreed booked value. The recorded ADR can reflect realized rates, and waiting days, parking, special requests, deposit and party details may reflect later changes. The source snapshot cannot establish as-of availability for all of them. This is a remaining deployment validation requirement. |
| Learnt encoders, scaling and dimensionality | Supervised fit-dependent transforms are bundled with each estimator and fit on its training data or CV fold. PCA is fit within the pipeline and LDA uses labels within its training split only. Validation and holdout data are transformed by the fitted objects. Zero/Unknown during cleaning are fixed rules, not fitted estimates. |
| Unsupervised timeline and scoring | Cluster features are available recorded booking characteristics, with history intended to refer only to earlier bookings. Targets and outcome-dependent fields are excluded from fitting and tuning. The snapshot may include later amendments, so the segmentation is descriptive. Reporting samples are disjoint from tuning samples but drawn from fitted data, and DBSCAN noise exclusions change the scored population. |
| Population and reporting drift | Removing anomalous rates, empty parties and duplicate rows changes the population and cancellation mix. Different classifier training/CV histories and numerical environments limit direct comparisons. The application displays historical metrics under their recorded protocols and uses its locally fitted pipelines for live bookings. |

No reserved data were evaluated during P7. The app never fills the known ADR field from a regression estimate. The holdout records are read-only historical evidence. [Regression split and final evaluation](../src/regression/final_test_regression.py) · [Classification splits](../src/classification_common.py) · [Inference validation](demo_inference.md)

## 9. Deployment and reproducibility

The local package includes the Streamlit entry point, application model registry, saved-source formats and artifact builders. A reviewer can reproduce preprocessing and deploy configured models from the source tree using the exact commands in the [README](../README.md). During the live discussion, use the verified artifacts and the [demo walkthrough](p7/demo_walkthrough.md). Model files stay local and the source ZIP should include the project report, configuration, data and evaluation outputs. The [P7 review](p7/report.md) records Windows reproducibility, tests, clean-checkout evidence, and remaining approvals. The approved repository archive records the exact commit SHA in its README.

## 10. Verifiable team contributions

The entries below tie report components to representative commits and their recorded Git authors. The full history shows individual changes over the two milestones.

| Recorded Git author or handle | Work evidenced in the repository |
| --- | --- |
| Beshoy | H2 exploration, cleaning and missingness parsing, plus HistGradientBoosting regression baseline and tuning. [Cleaning](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/220116b) · [Regression HGB](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/f3a8168) |
| Mostafa Mobasher | Dataset and reusable preprocessing, HGB classification and PCA/LDA experiments. [Preprocessing](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/8b2c142) · [Classification and reductions](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/82bdc80) |
| semaryamr51-prog | Regression baseline, Random Forest/XGBoost tuning, voting and Hybrid Residual, plus HotelIQ application integration. [Hybrid and final regression results](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/2c924be) · [HotelIQ implementation](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/ed58509) |
| Boudy | Logistic Regression baseline, Decision Tree and MLP classification, and the separate HGB selection and final evaluation workstream. [DT/MLP](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/bbb001b) · [Classification selection](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/89a4d1b) |
| saharty7 | Phase 2 clustering methods, optimization, cluster assignment and profiling, with archived plots and analysis. [Phase 2 clustering](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/62f482b) |
