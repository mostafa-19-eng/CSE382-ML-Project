# HotelIQ — Hotel Intelligence System

## Local artifact preparation

Run from the demo worktree root. These commands target the tested Intel macOS environment with Python 3.9.6 and the existing Homebrew OpenMP runtime for XGBoost. The checked-in demo requirements pin the P1 environment. Leave the team's original virtual environment and requirements intact.

```bash
# Only on a fresh checkout
/usr/bin/python3 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install --only-binary=:all: -r requirements-demo.txt
python -m pip check
```

On subsequent runs activate the demo environment and use the following settings.

```bash
source .venv-demo/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.cache/mpl"
python -m scripts.build_artifacts --task regression
python -m scripts.build_artifacts --task classification
python -m scripts.build_artifacts --task clustering
python -m scripts.build_artifacts --task transformations
python -m scripts.verify_artifacts
python -m pytest -q tests/test_demo_artifacts.py
```

Use `python -m scripts.build_artifacts --all` to run the four builds sequentially.
Verification also accepts `--task` with any of the four task names.
Run complete verification before a demo. The pytest suite skips integration cases when optional local directories are absent.

Each task writes to a temporary directory, checks the reloaded models, then publishes to `artifacts/<task>/`. If the destination already exists the builder verifies it and skips fitting. If verification fails, inspect the message, restore the matching environment or move the affected task directory to a separate local backup under the ignored artifacts directory before rebuilding. Do not mix old and new files. Only load trusted local Joblib files. Checksums detect accidental changes and cannot authenticate a malicious replacement manifest.

## Contents and interpretation

Each task has a manifest with dataset and experiment checksums, Python and runtime versions, parameters, input columns and types, training row count and ordered index hash, capabilities and file checksums. Small NPZ files contain the pre-serialization outputs for the first 16 training or development rows. These support deterministic reload checks without rerunning a search or scoring a test set.

| Task | Files under the task directory | Scope |
|---|---|---|
| Regression | final_bundle.joblib | 41,748 development rows. Three tuned voter members, voter and Hybrid Residual |
| Classification | dt.joblib, mlp.joblib | 41,716 stratified training rows. Historical test results |
| Classification | hgb.joblib | 33,372 stratified training rows. Historical validation results |
| Clustering | kmeans.joblib | 52,145 rows, optimized K-Means, fitted preprocessing and historical label map |
| Transformations | pca_95.joblib, lda.joblib | 33,372 training rows. Transformation only |

The regression bundle uses the original grouped three-fold out-of-fold residual targets. Use the fitted voter with the 20 original columns. XGBoost V3 uses 19 columns excluding Country. The residual model uses those 19 columns plus BasePrediction. The final prediction adds half the predicted residual to the vote. Hybrid Residual is the recorded regression selection.

For classification derive TotalGuests from Adults, Children and Babies. Preserve all 27 columns and the original padded categorical values from the fitted encoders. Only trim labels for display. Check the class order before extracting cancellation probabilities. Classification and clustering defaults await team confirmation.

For clustering strip the four categorical columns and month as in the original loader before calling the pipeline. Use the fitted pipeline's historical_labels_ mapping to join predictions to existing profiles. Agglomerative and DBSCAN remain analysis-only. The historical comparisons, profiles and assignments live under `outputs/clustering/phase2/`.

Baseline, tuning, original-feature, PCA and LDA experiments remain in `outputs/phase2/`. Keep historical validation, cross-validation and test results separate. The HGB regression experiment recorded scikit-learn 1.9.1. This environment uses 1.6.1 and the recorded XGBoost 2.1.4. The two historical dataset hashes correspond to LF and CRLF copies of the same CSV. Use the repository LF checkout for the original voter hash check. Round-trip checks establish consistency with these local fits. They do not reproduce historical evaluation scores.

## Submission

Keep `artifacts/`, environments and caches local. To package a reviewed, committed revision later, use `git archive --format=zip --output=../HotelIQ.zip HEAD`. That command excludes ignored untracked files and also omits uncommitted work. Never package the entire working directory. Check the archive contents before submission.
