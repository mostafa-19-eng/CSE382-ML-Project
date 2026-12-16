# Milestone 2 clustering

This experiment uses the team's final Phase 2 dataset,
`data/H2_cleaned_deduplicated.csv`. The file contains **52,145 City Hotel
bookings**, 31 columns and zero exact duplicate rows. The inherited cleaning
and deduplication define the population covered by these results. Only the
approved features below are read for training and evaluation.

## Features and leakage audit

| Booking characteristic | Why it is included | Transformation |
| --- | --- | --- |
| `LeadTime` | Booking made close to arrival or far in advance | Log1p, then standardize |
| `StaysInWeekNights`, `StaysInWeekendNights` | Recorded length and weekday/weekend mix | Weeknights log1p then standardize, weekend nights standardize |
| `TotalGuests` | Party size from the existing sum of adults, children and babies | Standardize |
| `PreviousCancellations`, `PreviousBookingsNotCanceled` | Guest history from earlier reservations | Log1p, then standardize |
| `IsRepeatedGuest` | Returning-guest indicator | Keep as 0/1 |
| `Meal`, `MarketSegment`, `DistributionChannel`, `CustomerType` | Meal plan, market, channel and booking type | Strip whitespace and one-hot encode with categories below 1% grouped |
| `ArrivalDateMonth` | Seasonal booking patterns, with December next to January | Existing sine/cosine month encoder |

The analysis describes recorded booking characteristics prior to the final
reservation outcome. H2 provides a single extract. Stay lengths are recorded
as nights booked or stayed, and fields such as party size or meal plan may
reflect amendments. Interpret these clusters as descriptive segments of the
recorded profiles. The extract cannot establish the exact values at initial
booking or support a booking-time deployment claim.

The feature list excludes the targets `IsCanceled` and `ADR`, final status and
date, assigned room and its derived `RoomMismatch`, and `BookingChanges`.
`DaysInWaitingList`, parking and special requests may reflect later booking
activity. `DepositType` can encode a cancellation or payment policy.
`Country`, `Agent`, and `Company` add high-cardinality codes, and the other
calendar fields and reserved room were left out to keep the representation
compact. The script reads only the approved columns.

The selected columns had zero missing values in this cleaned file. The
preprocessor provides median imputation for numeric inputs and most-frequent
imputation for categorical, month and binary inputs. It produces a shared
27-column representation. The total of week and weekend nights is computed in
original units for interpretation.


## Training and selection

- **K-Means** alternates between assigning bookings to the nearest center and
  updating each center to the mean of its bookings. Both fits and every tuning
  trial use all 52,145 rows, 10 initializations and seed 42.
- **Agglomerative clustering** starts with one cluster per booking, then
  merges clusters until the target count is reached. Ward minimizes the
  increase in within-cluster variance. Average and complete use the mean and
  maximum cross-group distance. Section 10 of the official project specification
  permits a justified representative sample for this algorithm. Full unstructured
  linkage would require about 10.1 GiB for the condensed pairwise distances
  alone, above the roughly 5.1 GiB available during inspection. Both final fits
  and all tuning trials therefore use the same uniform sample of 6,000 rows,
  drawn without replacement with `random_state=42`.
- **DBSCAN** connects dense neighborhoods with radius `eps`. A core booking
  must have at least `min_samples` neighbors including itself. Bookings outside
  the discovered clusters are noise. A 1,024-row probe queried neighbors
  against all 52,145 bookings at radius 1.7, above the current grid maximum.
  The mean was about 1,167 neighbors per query, corresponding to an estimated 464 MiB of
  neighbor indices at full scale before overhead. Full fits were practical
  for this grid, so both final fits and all trials use all 52,145 rows.
  Subsampling would reduce the observed density at a given radius and could
  change core membership, cluster sizes and the noise rate.

Each parameter trial fits the estimator on the same rows used by its final
model. The first 3,000 rows drawn for the hierarchical sample are scored during
tuning. The other 3,000 rows form a disjoint common reporting sample. Both
samples come from fitted observations, so the metrics describe the partitions.
Silhouette uses these samples because its pairwise distance work grows
quadratically. Both methods omit DBSCAN noise. The comparison table gives
common-sample Silhouette and Davies–Bouldin scores. For DBSCAN, a separate
column reports Davies–Bouldin on every non-noise label from the full fit.

K-Means selects the highest tuning Silhouette. Agglomerative uses the same
criterion among cuts with all fitted groups represented in the tuning sample,
each group covering at least 1% of fit rows, and the largest covering at most
95%. All fitted agglomerative groups also appear in the reporting sample.

DBSCAN includes the original baseline in its grid. It excludes trials with
undefined metrics or more than 30% noise. Among eligible trials, it maximizes:

```text
Silhouette - 0.25 * DB / (1 + DB) - noise share
           - max(0, largest cluster share - 0.80) - tiny cluster share
```

Here DB is the tuning Davies–Bouldin score. Cluster and noise shares use all
fit rows. The tiny-cluster share sums groups that each cover less than 1% of
fit rows. The bounded Davies–Bouldin term keeps it on a comparable scale.
The other penalties reduce the score by one point per unit share. Dominance
and fragmentation reduce the score gradually. These are experiment choices
used to balance internal metrics with booking segmentation.

Fit time measures one estimator fit with a two-thread library limit.
Undefined scores are JSON null or blank CSV cells. Both winners are refitted
before scoring the separate reporting sample.

| Algorithm | Baseline | Search grid | Selected | Tuning selection score |
| --- | --- | --- | --- | ---: |
| K-Means | k=4 | k=3–8 | k=3 | 0.1574 |
| Agglomerative | Ward, k=4 | k=2–6 × Ward, average, complete | Ward, k=3 | 0.1521 |
| DBSCAN | eps=1.50, min_samples=10 | eps=1.48, 1.50, 1.52, 1.55 × min_samples=10, 15, 20 | eps=1.50, min_samples=20 | 0.1340 |

The prior DBSCAN search ruled out the baseline because its largest cluster
covered 95.3% of bookings, just above the old 95% cap. It also required two
clusters of at least 1% each. The baseline is eligible under the revised
rule and scored -0.0356 on the tuning sample.

## Reporting results

| Algorithm | Configuration | Fit rows | Clusters | Fit noise | Sample rows scored | Sample Silhouette | Sample DB | Full-data DB | Fit time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K-Means | Baseline | 52,145 | 4 | 0 (0.00%) | 3,000 | 0.1338 | 1.8429 | — | 1.0134 |
| K-Means | Selected | 52,145 | 3 | 0 (0.00%) | 3,000 | 0.1589 | 1.7759 | — | 0.6151 |
| Agglomerative | Baseline | 6,000 | 4 | 0 (0.00%) | 3,000 | 0.1617 | 1.5483 | — | 1.4427 |
| Agglomerative | Selected | 6,000 | 3 | 0 (0.00%) | 3,000 | 0.1568 | 1.8385 | — | 1.4289 |
| DBSCAN | Baseline | 52,145 | 11 | 1,324 (2.54%) | 2,927 | 0.2729 | 1.0237 | 1.0423 (50,821 scored) | 8.6800 |
| DBSCAN | Selected | 52,145 | 4 | 2,032 (3.90%) | 2,880 | 0.3849 | 0.7339 | 0.7682 (50,113 scored) | 9.0522 |

The DBSCAN sample scores exclude 73 baseline and 120 selected noise labels
from the 3,000 reporting rows. The full-data column covers all non-noise
observations of each DBSCAN fit. The number and mix of scored rows can
differ because the models flag different bookings as noise.

Every PCA scatter plot uses the same 3,000 reporting bookings, drawn with
`random_state=42`. The two axes explain 24.2% and 15.8% of the variance.
The written project specification permits the 6,000-row hierarchical fit.
Its Ward dendrogram uses 60 of those rows.

The TA separately approved a visualization-only DBSCAN fit in verbal
guidance. The two `pca_dbscan_*_sample_fit.png` plots refit DBSCAN on those
3,000 bookings with the same preprocessed features and each full fit's
parameters. The two `pca_dbscan_baseline.png` and
`pca_dbscan_optimized.png` plots show those same bookings labeled by the
52,145-row models. Dark crosses show noise. Local density changes with the
sample, so the partitions and cluster IDs can differ. All numerical
results, profiles and assignments use the full-data DBSCAN labels.

## What the clusters describe

- **K-Means** gives the clearest broad segmentation. The selected fit has
  34,392 bookings with a 90-day median lead and a 3.84-night mean stay, and
  17,109 with an 8-day median lead and a 1.89-night mean stay. The
  644-booking group is 96.1% repeat guests, with Corporate as its most
  common market segment.
- **Agglomerative** still selects three Ward clusters of 4,895, 966 and
  139 bookings. The 966-booking group has a four-day median lead. The
  two-cluster cuts each put at least 97.7% of bookings in one group, so
  they were ineligible. The four-cluster baseline scores better on both
  reporting metrics and includes a 19-booking group.
- **DBSCAN** improves sampled Silhouette and both Davies–Bouldin comparisons.
  Its largest cluster still contains 49,321 bookings (94.6%). The
  388-booking group is 99.0% repeat guests and has a four-day median lead.
  The 361-booking group has a 150-day median lead and Contract as its most
  common customer type. A fourth group contains 43 bookings. Noise rises
  from 2.54% to 3.90%.

## Reproduce and use in the application

From the repository root, activate the project environment and run:

```powershell
python -m pip install -r requirements.txt
python -m src.clustering.kmeans_baseline
python -m src.clustering.kmeans_tuning
python -m src.clustering.agglomerative_baseline
python -m src.clustering.agglomerative_tuning
python -m src.clustering.dbscan_baseline
python -m src.clustering.dbscan_tuning
python -m src.clustering.clustering_phase2 --collect
python -m src.clustering.clustering_phase2 --view
```

Each model command fits and reports its own configuration and saves its local
artifact. `--collect` rebuilds the combined outputs from the six saved runs.
The Phase 2 command without flags still runs the whole workflow.

The application can read the existing `outputs/clustering/phase2/results.json`
schema or display the CSV tables and PNGs from the same directory. Assignments
use zero-based row indices from the deduplicated CSV. A blank cluster label
means the row was outside that model's fitted sample, and `-1` means DBSCAN
noise. `training_run.txt` records the retained fits and the final reruns.

The fitted preprocessor, PCA and all six estimators are bundled at
`artifacts/clustering/models.joblib` for the local demo. The application can
display the saved cluster analysis directly. Exclude `artifacts/` from the
submitted ZIP.
