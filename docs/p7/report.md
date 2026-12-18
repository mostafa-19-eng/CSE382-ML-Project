# HotelIQ P7 readiness report

## Release decision

**Application ready for the live discussion. Full academic submission remains pending.** The Windows environment can run the submitted workflows from local fitted artifacts. The release candidate is prepared for team review on `feature/demo-app`.

## P6 handover and application changes

The [P6 report](../p6/report.md) recorded 177 passes and two original Windows reference failures out of 179 tests. It also verified 45 inference combinations, 40 browser page visits and all eight application requirements. This candidate retains the five P6 corrections for UTF-8 historical records, live results when optional metrics are missing, System Status reporting, analytics value wrapping and browser reset.

The ordinary Windows checkout used CRLF for the checksum-sensitive deduplicated CSV. Its hash differed from the LF source used by the artifact builder and example loader. The release adds a narrowly scoped checkout rule to preserve the committed LF bytes. It also gives the offline QA runner a selectable port so the clean repro can run alongside the live discussion server. The ten pages, theme, model registry, shared booking form, inference path, historical experiments and original tests remain the reviewed implementation.

## Git and model integration

- The fetched `feature/demo-app` tip and local `HEAD` are `26376bd1fe5e410d785b68290036fa79b89e4fc2`. Fetched `main` is `ad4f6ed517ee63113130deaefcb867bf0d4b8478`, the merge of PR #19. Their file trees are identical and the feature tip is an ancestor of main. The pending candidate changes are staged for review. The original main checkout remains clean. [PR #19](https://github.com/mostafa-19-eng/CSE382-ML-Project/pull/19)
- **Hybrid Residual** remains the official ADR model. **HistGradientBoosting tuned** and **Optimized K-Means** remain provisional application defaults. K-Means supports live assignment. Agglomerative and DBSCAN retain historical analysis.
- The unmerged classification commit `89a4d1b` adds a comparison script, an HGB inference helper, a selection record and archived final-test figures. Its recorded recommendation uses tuned training CV ROC-AUC with a fit-time tie rule. The HGB pipeline constructor, saved HGB parameters, preprocessing, split code and dataset are unchanged between that commit and the demo base. The current demo builds the same HGB configuration with its own manifest, booking validation and artifact loader.
- A local split-index inspection confirmed that HGB and Decision Tree/MLP use the same 10,429-row holdout, the same ordered feature columns, and different candidate training partitions. HGB uses 33,372 training rows and an 8,344-row validation partition. Tree and MLP use the combined 41,716 training rows for their recorded comparisons. The classification branch has an archived HGB final-test record, and bringing it into the application would require team approval and explicit protocol labelling. No final test was rerun or used to choose a model in P7. [Classification branch commit](https://github.com/mostafa-19-eng/CSE382-ML-Project/commit/89a4d1b177ef4c98e5e774018c967be4ee37c5ef)

## Clean-checkout verification

- The detached checkout was created at `D:/HotelIQ-P7-clean` from the fetched demo tip. P7 applied the staged candidate source independently of the live environment. The fresh Python 3.12.4 x64 virtual environment installed all 56 exact pins plus the automatically resolved Windows dependencies. `pip check` passed. The Windows checkout conversion check retained the expected deduplicated CSV SHA-256 `8822dad045ee42f404534c0531656d52e53eeea654552a24df50a66d975226da`.
- The separate `build_artifacts --all` run finished in 705.73 seconds. The independent `verify_artifacts` run passed all seven fitted objects, their manifest and round-trip checks, and all 52,145 recorded K-Means assignments. The source datasets, code and stored experiments required no alterations or new tuning.
- The full Python demo suite finished in 89.88 seconds with **177 passed, 2 failed and 0 skipped out of 179**. All 90 P6 tests passed. The two original Mac reference assertions failed in the same way on this independent Windows fit. Row 8107 returned 129.2837 ADR, 387.8510 for three nights, 52.2643% cancellation probability and Cluster 0. The 128.92 reference assertions remain in place. The run had 14 dependency deprecation warnings.
- Chrome 159.0.8154.107 exercised all ten pages at desktop, laptop, tablet and mobile viewport sizes. The loopback-only server guard and browser request restrictions were active. The application made no external requests after the deliberate probes. The separate server on port 8502 became healthy in 941 ms and the browser suite passed all 40 page visits, Home shortcuts, a shared submission, model comparisons, reset, navigation persistence, missing booked ADR and independent browser contexts. The original discussion server remains available on port 8501.
- The AppTest rehearsal entered all 23 documented manual fields from an empty form. One Analyze call produced 236.47 ADR, 1418.84 estimated cost for six nights, 0.28% cancellation probability and Cluster 0, with Voting and Decision Tree comparisons. A separate session without the booked ADR returned 129.28 ADR and Cluster 0 while asking for the rate before classification. [Rehearsal evidence](rehearsal.json)

The local clean-worktree logs and full browser screenshots are under `D:/HotelIQ-P7-clean/.cache/p7/`. The original fitted bundles and virtual environment remain in `D:/HotelIQ-P6`. For discussion, use the [README startup instructions](../../README.md) and [local app](http://127.0.0.1:8501).

## Official application acceptance

Section 13 of the 13-page CSE382 project specification is on pages 7–8. All eight application requirements passed on the clean Windows worktree.

| Requirement | Verification in HotelIQ |
| --- | --- |
| View dataset information and analysis | Dataset & EDA displays original, cleaned and deduplicated H2 data and saved analysis |
| Train or load fitted models | System Status verifies the local trained entries; Live Prediction uses their fitted pipelines |
| View model comparison | Model Comparison displays archived comparisons; Live Prediction compares the same booking |
| Inspect hyperparameter tuning | Hyperparameters displays the saved search spaces, methods, candidate counts and results |
| Obtain an ADR prediction | The shared booking produces an ADR estimate and a stay cost |
| Obtain an IsCanceled prediction | The shared booking produces a label and probability using the entered booked ADR |
| View clustering analysis | Clustering displays all three recorded algorithms and K-Means assigns live segments |
| View the selected model and its evaluation | Live results and historical pages show the model, scores and evaluation protocol |

The [discussion walkthrough](demo_walkthrough.md) covers all ten pages, the loaded development example, a manually entered booking and a separate missing-rate scenario. The [README](../../README.md) records the install, artifact build, verification, startup and test commands.

## Official submission review

The course document is titled *CSE382 – End-to-End Machine Learning Project Requirements*. Sections 16–18 and 21 cover the leakage audit, deliverables, submitted repository and individual GitHub history. The specification lists 11 December 2026 as the Milestone 2 submission date and 18–24 December as the discussion period.

| Requirement | Release-candidate evidence or outstanding item |
| --- | --- |
| One ZIP of the submitted repository, with GitHub URL and submitted commit SHA in the README | The README has the repository link. Git's archive substitution will fill the exact commit SHA when exporting an approved revision. The staged source inventory was reviewed. Commit and package authorization are pending. |
| Runnable modular application, environment instructions and dependencies | Streamlit app, original ML source, two dependency files, runtime config, exact setup and reproduction instructions, tests and artifact builders. |
| Saved fitted artifacts available locally for the discussion | The original verified Windows environment retains the four fitted bundles. Only scripts, configuration and reproduction instructions belong in the source ZIP. |
| Evaluation tables, figures and H2 input needed by the app | The candidate keeps all three H2 CSVs, project notebooks, archived figures, metrics, comparisons and configurations in the source tree. |
| Consolidated final report with preprocessing, leakage audit, baseline and tuned work, model selection, clustering interpretation and individual contributions | The consolidated report was written during P7 from the component reports, archived records, figures and Git history. Team review is pending. [Milestone 2 project report](../milestone2_report.md) |
| Consistent model comparison, justified supervised selection and final evaluation | Regression has an archived final evaluation and official selection. The classification branch records an HGB recommendation and final result outside the demo branch. The different classification training and evaluation protocols and the feature-availability audit need team review. |
| Live discussion | The verified fitted environment and rehearsal instructions are available locally. The course requires each team member to explain the workflow and have identifiable GitHub contributions. |

After approval, export the exact reviewed commit with `git archive --format=zip --output=../HotelIQ.zip <approved-commit-sha>`. Compare the ZIP's file list with the approved Git tree, verify the README's expanded SHA and GitHub link, and check the required report, datasets, experiment outputs, config and run instructions. The ZIP contents should exclude model and pipeline binaries, environments, caches, credentials and Git internals. Keep the verified fitted bundles on the discussion machine. [Git archive documentation](https://git-scm.com/docs/git-archive#_attributes)

## Remaining limitations

- The Windows numerical fit varies from the previous Intel macOS reference on the two original live test assertions. The assertions still exercise that exact reference. The team should agree on the expected reproducibility policy before treating the release suite as green.
- Native Linux and Apple Silicon remain unverified. P6 verified wheel availability for the pinned environment on those target platforms.
- Some fields used for cancellation prediction are sensitive to booking-lifecycle timing. Historical HGB regression was recorded with scikit-learn 1.9.1, and the checked runtime is 1.6.1. The archived XGBoost grouped-CV discrepancy remains open. The demo preserves its warnings and archived protocols.
