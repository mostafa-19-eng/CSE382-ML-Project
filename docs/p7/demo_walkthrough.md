# HotelIQ live discussion walkthrough

## Before the discussion

1. Use the local verified HotelIQ worktree and its \`.venv-demo\`. Run \`python -m pip check\` and \`python -m scripts.verify_artifacts\` while setup time is available. Keep the verified bundles in \`artifacts/\`.
2. Run \`python -m streamlit run app.py\`. Open [HotelIQ](http://127.0.0.1:8501) and verify that System Status shows the three datasets and 11 ready entries.
3. Rehearse once with the loopback-only browser check in the [README](../../README.md). Once account access, dependency installation and artifact preparation are complete, the discussion flow uses local data and files. Keep a verified running instance available.

## Main walkthrough

| Step | Show and explain |
| --- | --- |
| 1 | Open **Home**. Show the welcome screen and use **Data Analysis** to open Dataset & EDA. |
| 2 | Switch between **Original**, **Cleaned** and **Deduplicated**. Show missing values, duplicate counts and a rate or lead-time distribution. Explain why the experiments use City Hotel H2. |
| 3 | Open **Live Prediction** and click **Load Example Booking**. Explain that row 8107 was available during model development. |
| 4 | Review arrival and stay, guests, room, meal, customer and known booked ADR. Open **Additional Booking Details** to show the remaining shared inputs. |
| 5 | Select **Hybrid Residual**, **HistGradientBoosting tuned** and **Optimized K-Means**. Identify the two provisional defaults. |
| 6 | Enable **Compare Models**. Keep **Voting Regressor** and **Decision Tree tuned**, or keep all compatible supervised comparisons. |
| 7 | Click **Analyze Booking** once. Read ADR and estimated stay cost, cancellation label and probability, and the fitted customer segment. Show same-booking comparisons and historical evaluation below the results. |
| 8 | In **Regression**, show grouped validation, recorded final-test values and overlap-free diagnostics for Hybrid Residual. Explain the average vote plus half of the fitted residual correction. |
| 9 | In **Classification**, show HGB validation and a Decision Tree test result separately. Point out the confusion matrix and ROC-AUC. |
| 10 | In **Clustering**, inspect optimized K-Means, an Agglomerative projection or dendrogram, and DBSCAN noise. Explain the sampled evaluation and the difference between analysis and live assignment. |
| 11 | In **PCA & LDA**, compare original features, PCA 95% and LDA. Show explained variance and which transformations have local fitted files. |
| 12 | In **Model Comparison**, choose the relevant task and evaluation protocol. In **Hyperparameters**, show the saved search space, selection metric and winning parameters for one model. |
| 13 | Finish in **System Status**. Show fitted availability and the historical-only entries. |

Development row 8107 and the constructed booking below demonstrate model behavior and UI wiring. Use the historical evaluation pages when discussing recorded test performance.

## Manual booking

On Live Prediction, click **Reset Form**. Enter the following constructed booking, open **Additional Booking Details**, and confirm the zero values. Select the same three models and click **Analyze Booking** once. The expected result is a finite rate and stay estimate, a cancellation label and probability, and a live cluster assignment.

| Group | Values |
| --- | --- |
| Arrival and stay | Arrival date **12/05/2017** (12 May), lead time **22**, weekend nights **2**, week nights **4** |
| Guests, room and meal | Adults **3**, children **0**, babies **1**, room type **D**, meal **HB** |
| Customer and rate | Country **PRT**, customer type **Transient**, known booked ADR **165.75**, returning guest **off** |
| Additional booking details | Market **Direct**, distribution **Direct**, deposit **No Deposit**, agent **0**, company **0**, waiting list **0**, previous cancellations **0**, previous uncanceled stays **0**, special requests **1**, parking **1** |

## Independent partial-result booking

Reset again and load row 8107. Keep the default three models, leave comparisons off and clear **Known booked ADR**. Click **Analyze Booking** once. Show that the cancellation card requests the known booked rate while ADR and K-Means remain available. This scenario uses a separate submission from the manual booking. The rate estimated by the regression pipeline remains an output and never fills the classifier input.
