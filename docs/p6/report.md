# HotelIQ P6 handover report

P6 ran on Windows x64 against the team's existing P1–P5 implementation. The full 45-combination inference matrix and the eight supplied Section 13 workflows passed. Two original assertions tied to the Intel macOS example remain failing on the locally fitted Windows artifacts.

## Git and runtime

- Repository `mostafa-19-eng/CSE382-ML-Project`, branch `feature/demo-app`, base commit `26376bd1fe5e410d785b68290036fa79b89e4fc2`. The canonical GitHub URL fetched successfully and the upstream branch matched the local base.
- The original Windows checkout is clean on `main` at `ad4f6ed`. P6 changes are local in the separate `D:\HotelIQ-P6` worktree. The move to `D:` followed an out-of-space error during installation on `C:`.
- Windows 10 Pro 10.0.18362, AMD Ryzen 7 2700X, approximately 16 GiB RAM, CPython 3.12.4 x64 in `.venv-demo`. All 56 pins installed exactly, including Streamlit 1.50.0, Plotly 6.3.0, NumPy 2.0.2, Pandas 2.3.3, scikit-learn 1.6.1, XGBoost 2.1.4, SciPy 1.13.1, and Joblib 1.5.3. Pip resolved the Windows dependencies Colorama 0.4.6 and Watchdog 6.0.0. `python -m pip check` reported no broken requirements.
- The 56 pinned packages each had an eligible CPython 3.12 wheel in the PyPI metadata for Windows x64, Linux x64 with glibc 2.28, and Apple Silicon on macOS 14. Native runtime, training, and browser execution were verified on Windows. Linux and Apple Silicon remain runtime checks. [NumPy 2.0.2](https://pypi.org/project/numpy/2.0.2/) · [scikit-learn 1.6.1](https://pypi.org/project/scikit-learn/1.6.1/) · [SciPy 1.13.1](https://pypi.org/project/scipy/1.13.1/)

## Fitted bundles

`python -m scripts.build_artifacts --all` succeeded in 726.32 seconds. The builder used the existing selected parameters and development or training partitions. No hyperparameter search or reserved supervised holdout evaluation was run. The independent `python -m scripts.verify_artifacts` command passed all seven serialized objects and 16 stored round-trip rows per output.

| Task | Fitted objects | Training rows |
| --- | --- | ---: |
| Regression | Hybrid Residual and Voting bundle with Random Forest V1, XGBoost V3 and HistGradientBoosting V1 | 41,748 |
| Classification | Decision Tree and MLP | 41,716 each |
| Classification | HistGradientBoosting | 33,372 |
| Clustering | Optimized K-Means | 52,145 |
| Transformations | PCA 95% and LDA | 33,372 each |

The K-Means fit matched all 52,145 archived assignments with identity label mapping. System Status reports 11 ready model or transformer entries from the bundles. Agglomerative, DBSCAN and the other three feature representations use the archived analyses.

## Automated tests and reference drift

The original five-suite baseline ran before application changes and returned **87 passed, 2 failed** in 47.02 seconds. The failures were `test_full_workflow_and_direct_parity` and `test_stale_reset_and_missing_rate`. Both stopped at checks for the macOS Hybrid ADR or its displayed string. The original tests and their assertions were preserved.

**Final Windows run** - 177 passed, two original reference failures, zero skipped, 179 collected in 90.56 seconds. All 90 added P6 tests passed. The run used the default Windows decoding environment and produced 14 dependency deprecation warnings. `.cache/p6/baseline.xml` ? `.cache/p6/final.xml`

| Row 8107 result | Previous Intel macOS display | Windows result |
| --- | ---: | ---: |
| Hybrid Residual ADR | 128.92 | 129.28 |
| Three-night accommodation cost | 386.76 | 387.85 |
| Voting ADR | 129.07 | 129.30 |
| XGBoost ADR | 128.03 | 128.87 |
| Random Forest ADR | 128.99 | 128.99 |
| HistGradientBoosting regression ADR | 130.21 | 130.05 |
| HistGradientBoosting cancellation probability | 50.39% | 52.26% |
| Decision Tree cancellation probability | 23.08% | 23.08% |
| MLP cancellation probability | 49.65% | 49.65% |
| K-Means | Cluster 0 | Cluster 0 |

The archived screenshot supplies the macOS member values. The Windows run passed fitted feature parity and direct estimator comparisons on the same booking. The largest voter difference was XGBoost at about +0.84 ADR, with HistGradientBoosting at about −0.16 and Random Forest matching at displayed precision. Those differences account for the roughly +0.23 voting change. The Hybrid Residual correction accounted for the remaining roughly +0.13 ADR. The HGB classifier still predicted cancellation. The exact source of numerical drift between environments remains unverified because the macOS fitted objects were unavailable for controlled comparison. [Archived live comparison screenshot](../screenshots/live-comparisons.png)

## Inference, validation and sessions

- [Full 45-combination matrix](model-matrix.csv). All 45 rows passed regression and classification. K-Means assigned a recorded cluster in 15 rows. The remaining 30 rows returned clustering analysis only. Each matrix row records both supervised outputs and the clustering outcome.
- [Additional bookings and measured outputs](bookings.json). In addition to row 8107, four dataset bookings came from the intersection of regression development and all classification training indices. Three explicitly constructed bookings covered direct family travel, a returning corporate customer, and extrapolation beyond the historical range. All seven had finite ADR and stay costs, valid probabilities, and fitted clusters. The six additional supervised comparisons passed for each scenario.
- The validation matrix exercised empty bookings, missing and invalid dates, missing lead time, negative and fractional counts, zero guests, unknown categories, absent or invalid booked ADR, infinity, and integers above the supported range. A 2026 booking with 700 days of lead time returned an extrapolation warning and valid predictions. The missing-ADR test verified the classifier was never called and the previously valid price and cluster remained available after another explicit submission.
- AppTest checked all 23 shared fields, one API call per explicit Analyze action, result invalidation, model comparison selections, navigation persistence, and example loading without inference. Chrome exercised those flows with separate browser contexts, visited all four Home shortcuts, checked model selections for both historical-only clustering choices, and confirmed that one session's input change left the other independent.
- Fit guards in the original AppTests covered startup, live submission and analytics navigation. The P6 operating and recovery tests used the locally fitted artifacts.

## Recovery and historical analytics

Missing and corrupted bundles, checksum mismatches, invalid manifests, incompatible runtime metadata and mismatched schema were simulated in temporary folders. A failed HGB artifact reported its condition and verification route while keeping regression, K-Means and alternate classifiers available. Missing datasets, reduced or malformed historical metrics, missing historical files, and missing figures used test doubles. The tests checked page-level feedback, System Status reporting and independently available results.

| Page | Source and selection coverage |
| --- | --- |
| Dataset & EDA | Original, cleaned and deduplicated CSVs. All 10 distributions per dataset, row and field totals, missing counts, duplicate counts, and previews. |
| Regression | All six displayed model choices, baseline and tuned comparisons, grouped validation, CV summaries, archived final-test values and overlap-free diagnostics. |
| Classification | All four models and available configurations. Saved test or validation metrics, confusion matrix counts, train CV, and the Logistic Regression notebook output. |
| Clustering | All three algorithms and both configurations. Every segment, assignment counts, profile sizes, sampled reporting, and DBSCAN noise explanations. |
| PCA & LDA | All five representations and six metrics. Recorded validation values, feature counts, and standalone artifact readiness for PCA 95% and LDA. |
| Model Comparison | All task, protocol, algorithm and metric choices. Archived comparison groups kept evaluation protocols separate. |
| Hyperparameters | All nine model or algorithm choices, recorded parameters, candidate counts, scores and available metric choices. |

The archived PNGs decoded successfully. Browser snapshots and rendered data grids complemented CSV, JSON and notebook checks. Analytics read the saved results, including archived final-test results, without scoring the reserved test data.

## Defect register

| Defect | Severity and reproduction | Cause and correction | Regression evidence |
| --- | --- | --- | --- |
| P6-01 Missing historical Logistic Regression CV | Medium. On Windows with the default locale, open Model Comparison, Classification, Historical training CV for Logistic Regression. | The notebook's UTF-8 plus-or-minus character was decoded with the Windows locale, so the saved CV line did not match. Archived JSON and notebooks now use explicit UTF-8. | Notebook test, all comparison protocols, [before](screenshots/logistic-cv-before.png) and [after](screenshots/logistic-cv-after.png). |
| P6-02 Historical metric prevented live result display | High. Remove MAE or F1 from a test-double history record, then analyze a valid booking. | The cards indexed those historical metrics unconditionally. The cards now display a historical summary only when it contains a finite numeric value. | `test_missing_optional_historical_metrics_leave_live_results` verifies all three live cards stay available. |
| P6-03 Malformed history showed as available | Medium. Supply a malformed HGB historical JSON record and visit System Status. | Historical availability checked file presence only. System Status now checks whether the evaluation record loads while preserving fitted-artifact readiness. | `test_system_status_flags_malformed_history_without_hiding_fitted_model`. |
| P6-04 Truncated tuning method | Medium. In laptop or tablet Chrome, expand Classification's five-fold CV and tuning section. The search method ends with an ellipsis. | Streamlit's metric value was confined to one line. Analytics metric values now wrap within their cards. | Browser clipping checks at all four sizes, [before](screenshots/tuning-method-before.png) and [after](screenshots/tuning-method-after.png). |
| P6-05 Browser retained changed models after Reset Form | High. Select XGBoost, MLP and Agglomerative, submit, then reset in Chrome. The booking fields clear while the model selector retains Agglomerative. | Deleting the widget keys failed to propagate the default values to the browser. Reset now explicitly writes all three default model values and switches comparisons off. | Chrome reset after non-default selections, AppTest reset, [before](screenshots/model-reset-before.png) and [after](screenshots/model-reset-after.png). |

## Browser and offline verification

Chrome 159.0.8154.107 passed all ten pages at 1440x900, 1280x800, 768x1024 and 390x844. The browser run exercised the four welcome shortcuts, keyboard activation in the sidebar, labelled controls, local charts and data grids, all fitted entries in System Status, desktop booking flows, and mobile prediction cards. The layout checks found zero page-level horizontal overflow, clipped metric values or unlabelled visible form inputs in the 40 final page visits. Streamlit includes some icon names in its accessible navigation labels. A full screen-reader audit was outside these checks.

The test restricted the Streamlit process to loopback sockets and denied external HTTP and WebSocket connections in the browser context. Deliberate external probes confirmed the restrictions. All pages and live predictions worked locally. The application issued zero blocked external requests after the probes. Network isolation applied only to the test processes.

[Browser results](browser-evidence.json) | `.cache/p6/browser-final/` ? [Mobile predictions](screenshots/mobile-live-results.png) | [Desktop comparisons](screenshots/desktop-live-comparisons.png) | [Tablet EDA](screenshots/tablet-dataset-eda.png) | [System Status](screenshots/desktop-system-status.png)

## Performance

| Measurement | Observed time |
| --- | ---: |
| Fresh Streamlit process to health response | 835 ms |
| First Home render after browser navigation | 1860 ms |
| First browser render of Dataset & EDA | 2959 ms |
| First Live Prediction page, including model readiness | 3656 ms |
| First browser Analyze after loading the form and example | 1734 ms |
| Browser Analyze with all supervised comparisons enabled | 1031 ms |
| First API prediction with empty artifact cache | 3206.28 ms |
| Repeated API prediction, seven samples | 181.28 ms median, 177.71 to 271.57 ms |
| First all-model API comparison after the default call | 534.58 ms |
| Repeated all-model API comparison, seven samples | 477.24 ms median, 464.02 to 485.69 ms |

Desktop analytics navigation after the first dataset render took 373 ms for Dataset & EDA, 147 ms for Regression, 339 ms for Classification, 357 ms for Clustering, 363 ms for PCA & LDA, 248 ms for Model Comparison, and 134 ms for Hyperparameters. The Streamlit worker finished at 627 MiB working set with a 929 MiB peak, excluding Chrome.

These were fresh-process or in-process warm measurements. The operating-system file cache was retained. The browser already loads fitted objects when Live Prediction opens. The first direct API timing started with an empty artifact cache after preparing the example input. Three object loads served the first default request and two further loads served all additional models. Seven warm default calls produced 21 hits without increasing misses, and seven warm comparison calls added 63 hits while total misses stayed at five. No performance-specific patch was needed. [Raw API measurements](api-performance.json)

## Protected-file integrity

The initial build preserved all 107 hashed source files in the datasets, training code, notebooks and archived outputs. P6 preserved those sources and all 18 fitted-artifact files, including manifests and round-trip references. Both comparisons matched exactly for all relevant SHA-256 values. Git also confirmed the five original test modules and all protected source directories matched the checked-out commit. [SHA-256 inventory](protected-sha256.txt)

## Section 13 acceptance

| Requirement | Result | Demonstrated in |
| --- | --- | --- |
| View dataset information and analysis | Pass | Dataset & EDA |
| Load trained models | Pass | System Status and Live Prediction |
| View model comparisons | Pass | Model Comparison and same-booking comparisons |
| Inspect hyperparameter optimization results | Pass | Hyperparameters |
| Obtain ADR predictions | Pass | Live Prediction |
| Obtain IsCanceled predictions | Pass | Live Prediction using the entered booked ADR |
| View clustering analysis | Pass | Clustering and the Live Prediction clustering selection |
| View selected models and evaluation information | Pass | Live results, System Status and the historical model pages |

All eight operations are accessible in the application through the ten-page navigation. The Home page retains the project's welcome and shortcut design.

## Pending decisions and P7 recommendation

The team still needs to confirm the official classification and clustering models and review classification predictors that may be unavailable when a booking is made. Historical classification reports use different evaluation protocols. Some HGB regression experiments recorded scikit-learn 1.9.1 and the verified demo runtime is 1.6.1. The original XGBoost grouped-CV discrepancy remains unresolved. Bookings outside the historical dates are extrapolations.

Before approving P7, review the paired macOS and Windows results and agree on a reproducibility policy for the two strict baseline tests. Recheck native Linux and Apple Silicon if either is a target delivery platform. The Windows P6 evidence is ready for that review.

## Reproduce on this Windows host

From the demo worktree root, use `git -c core.autocrlf=false worktree add` when creating a new checkout so stored data hashes retain LF line endings. On the current host the environment and artifact tree are already ready.

~~~powershell
Set-Location D:/HotelIQ-P6
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MPLCONFIGDIR=Join-Path (Get-Location) '.cache/mpl'
./.venv-demo/Scripts/python.exe -m pip check
./.venv-demo/Scripts/python.exe -m scripts.verify_artifacts
./.venv-demo/Scripts/python.exe -m streamlit run app.py
~~~

For a fresh worktree, create `.venv-demo` with `py -3.12 -m venv .venv-demo`, install `requirements-demo.txt` with `--only-binary=:all:`, and run `python -m scripts.build_artifacts --all` once. To rerun the added checks use `python -m pytest -q tests/test_demo_p6.py`. Run the browser script with port 8501 available, a local Chrome executable, and `HOTELIQ_PLAYWRIGHT` pointing to an installed `playwright-core` package. Then execute `node scripts/p6_browser.cjs .cache/p6/browser`. Run `python -m scripts.p6_performance` in a fresh process for API timings.
