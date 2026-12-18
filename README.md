# HotelIQ

HotelIQ is the CSE382 Introduction to Machine Learning application for the City Hotel (H2) booking dataset. It estimates Average Daily Rate (ADR), predicts cancellation risk, and assigns a customer segment when Optimized K-Means is selected. The interface also provides dataset exploration and the team's recorded model evaluations and tuning results. [Team repository](https://github.com/mostafa-19-eng/CSE382-ML-Project) · [Milestone 2 project report](docs/milestone2_report.md) · [Original Hotel Booking Demand dataset publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

**Submitted commit SHA** `$Format:%H$`. Git fills this field when an approved commit is exported with `git archive`. The source view on GitHub shows its commit in the repository history.

## Application architecture

| Location | Responsibility |
| --- | --- |
| [app.py](app.py), [demo/views](demo/views), [demo/components](demo/components) | Streamlit navigation, the shared 23-field booking form, live results and historical analysis |
| [demo/inference](demo/inference), [demo/registry](demo/registry) | Booking validation, fitted feature mapping, model capabilities and one analysis call per submitted booking |
| [demo/services](demo/services), [scripts](scripts) | Local artifact and historical result loading, provenance checks, one-time builds and verification |
| [src](src), [data](data), [outputs](outputs) | Original team ML procedures, three H2 dataset versions, and archived scores, tables and figures |
| [tests](tests) | Unit, inference, analytics and application workflow checks |

The ten pages are Home, Live Prediction, Dataset & EDA, Regression, Classification, Clustering, PCA & LDA, Model Comparison, Hyperparameters and System Status. [Inference API](docs/demo_inference.md) · [Artifact format and partitions](docs/demo_artifacts.md)

## Supported models

| Task | Available choices |
| --- | --- |
| ADR regression | Hybrid Residual (official default), Voting Regressor, XGBoost tuned V3, Random Forest tuned V1 and HistGradientBoosting tuned V1 |
| Cancellation classification | HistGradientBoosting tuned (provisional default), Decision Tree tuned and MLP tuned |
| Clustering | Optimized K-Means (provisional default, live assignment), Agglomerative and DBSCAN (historical analysis only) |
| Feature representations | Original Features, PCA 90%, PCA 95%, PCA 99% and LDA. Standalone fitted transformations are available for PCA 95% and LDA. |

## Setup from GitHub

Use Git, a 64-bit Python installation and a modern browser. Set up and build while online. After that, the app runs from its local data, fitted artifacts and archived results. Python 3.12.4 on Windows x64 was verified with the exact pins in [requirements-demo.txt](requirements-demo.txt). The previous Intel macOS handover used Python 3.9.6. Linux x64 and Apple Silicon had compatible wheel metadata in P6 and still need native end-to-end verification. Allow several GB of free disk space for the environment, install cache and artifacts.

### Windows PowerShell

Use the Python launcher to select 3.12. PowerShell activation is optional when calling the virtual environment's Python directly. If XGBoost reports a missing native DLL, install the matching Microsoft Visual C++ Redistributable. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_2.1.0/install.html)

~~~powershell
git clone --branch feature/demo-app https://github.com/mostafa-19-eng/CSE382-ML-Project.git HotelIQ
Set-Location HotelIQ
py -3.12 -m venv .venv-demo
$HotelIQPython = './.venv-demo/Scripts/python.exe'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.cache/mpl'
$env:PYTHONUTF8 = '1'
& $HotelIQPython -m pip install --only-binary=:all: -r requirements-demo.txt
& $HotelIQPython -m pip check
& $HotelIQPython -m scripts.build_artifacts --all
& $HotelIQPython -m scripts.verify_artifacts
& $HotelIQPython -m streamlit run app.py
~~~

### macOS and Linux

Use a native Python 3.12 interpreter for the commands below. On macOS, install an architecture-matched OpenMP runtime such as `brew install libomp` for XGBoost 2.1.4. On Linux x64, use a modern distribution with glibc 2.28 or newer for the checked wheel platform. Check that your system supplies any native library named in an import error. [XGBoost 2.1.4 release notes](https://xgboost.readthedocs.io/en/latest/changes/v2.1.0.html#patch-release-feb-6-2025) · [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_2.1.0/install.html)

~~~bash
git clone --branch feature/demo-app https://github.com/mostafa-19-eng/CSE382-ML-Project.git HotelIQ
cd HotelIQ
python3.12 -m venv .venv-demo
source .venv-demo/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.cache/mpl"
python -m pip install --only-binary=:all: -r requirements-demo.txt
python -m pip check
python -m scripts.build_artifacts --all
python -m scripts.verify_artifacts
python -m streamlit run app.py
~~~

Open [HotelIQ on localhost](http://127.0.0.1:8501). On subsequent launches use the same environment and run Streamlit from the project root. The initial builder fits the recorded configurations once and verifies complete existing bundles. Keep the four local `artifacts/` directories and the same Python and dependency versions for the discussion. Artifact building uses the existing development or training splits. It runs no hyperparameter searches or reserved test-set evaluations.

## Use the app

Start on Home, then use the sidebar or a shortcut. In Live Prediction, fill a booking or load the verified development example. Review **Additional Booking Details**, select the three models, and optionally enable **Compare Models** for additional regression and classification estimators. Click **Analyze Booking** once to obtain the combined results.

The regression card shows ADR and the accommodation estimate for the entered night count. The classification card uses the known booked ADR entered by the user. Clearing it leaves independently valid price and K-Means results available. The historical evaluation sections retain their original protocols. The example uses development row 8107 and illustrates the interface rather than measuring unseen performance. [Live demo walkthrough and manual example](docs/p7/demo_walkthrough.md)

![HotelIQ Home page](docs/screenshots/home.png)

[Live comparisons screenshot](docs/p6/screenshots/desktop-live-comparisons.png) · [Mobile results screenshot](docs/p6/screenshots/mobile-live-results.png) · [System Status screenshot](docs/p6/screenshots/desktop-system-status.png)

## Automated verification

Run from the root with `.venv-demo` active. On Windows without activation, use `& $HotelIQPython` in place of `python`.

~~~text
python -m pip check
python -m scripts.verify_artifacts
python -m pytest -q tests/test_demo_artifacts.py tests/test_demo_inference.py tests/test_demo_ui.py tests/test_demo_live.py tests/test_demo_analytics.py tests/test_demo_p6.py
~~~

For the optional browser QA replay, install Playwright Core and point `HOTELIQ_PLAYWRIGHT` to its module directory, or make it resolvable by Node. Set `HOTELIQ_CHROMIUM` to the local Chrome or Chromium executable when needed. Stop the app or select a free auxiliary port by setting `HOTELIQ_BROWSER_PORT`, then run this command. The browser runner starts its own loopback-only Streamlit process.

~~~text
node scripts/p6_browser.cjs .cache/p7/browser
~~~

The [P6 evidence](docs/p6/report.md) and [P7 verification](docs/p7/report.md) document the Windows re-fit difference on two preserved Intel macOS reference assertions. Confirm that any failures match those documented checks.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Dataset or example checksum mismatch | Use the repository dataset and retain its LF line endings. The checkout rule applies to fresh checkouts. In an older checkout with CRLF, create a new one from the reviewed revision rather than modifying the historical files or fitting against a different copy. |
| Artifact marked unavailable | Use System Status, then run `python -m scripts.verify_artifacts --task regression` or replace `regression` with `classification`, `clustering` or `transformations`. Check the manifest's Python and library versions and use the original `.venv-demo`. Back up an incompatible task directory before any authorized rebuild. |
| Binary dependency installation or DLL error | Confirm your interpreter architecture and native runtime. Use the locked dependency list and a platform with compatible binary wheels. |
| Port 8501 already in use | Use the existing server or run `python -m streamlit run app.py --server.port 8502` and open the port printed by Streamlit. |
| Cancellation card asks for a booked ADR | Supply the agreed nightly rate in that input. Predicted ADR never substitutes for it. |
| Agglomerative or DBSCAN shows analysis only | View the saved profiles and figures in Clustering, or select Optimized K-Means for a live assignment. |

## Academic and technical limitations

- The team selected Hybrid Residual. HistGradientBoosting and Optimized K-Means remain the application's provisional defaults for classification and clustering.
- Archived validation, training CV and final test results reflect their own partitions and protocols. The three classifiers on the demo branch do not share one final evaluation protocol. Review classification input availability at the intended prediction point, including booked ADR and booking fields that can change over time.
- The archived HGB regression experiment recorded scikit-learn 1.9.1. The demo uses 1.6.1. The original XGBoost grouped-CV discrepancy remains open. Local predictions can vary between numerical environments.
- H2 records historical arrivals. The application warns on dates outside the observed range. The end-to-end demo uses development or constructed bookings, and performance claims come from the recorded evaluation protocols.
- Submission packaging and full academic readiness are tracked in the [P7 report](docs/p7/report.md). Local fitted files, environments, caches and credentials stay outside the ZIP.

## Original team research workflows

The following experiment commands and reports are retained for research use. Application setup and inference use the commands above.


## Classification model 3, PCA and LDA (Person B)

Run from the project root with the virtual environment active:

```
python -m src.classification_model3 --model hgb
python -m src.pca_analysis
python -m src.lda_analysis
```

Results and plots are written to `outputs/phase2/`. Fitted models are saved to `artifacts/` (local only, not committed).

## Clustering (Person E)

From the project root, with the project environment active:

```powershell
python -m pip install -r requirements.txt
python -m src.clustering.clustering_phase2
python -m src.clustering.clustering_phase2 --view
```

The training command uses `data/H2_cleaned_deduplicated.csv` (52,145 bookings).
The view command reads the saved comparison in `outputs/clustering/phase2/`.
That directory includes the search results, assignments, cluster profiles,
and two types of DBSCAN PCA plots. The `*_sample_fit.png` plots come from
separate 3,000-row visualization fits. The other DBSCAN PCA plots display
labels from the full-data models. Numerical results use the full-data
models. To build the figures and tables from six saved fits, run
`python -m src.clustering.clustering_phase2 --collect`.
The [Milestone 2 clustering report](docs/clustering_phase2.md) lists the six
independent model commands. Keep `artifacts/` local and exclude it from the
submission ZIP.
