# Milestone 2: booking clustering (K-Means, Gaussian Mixture, Ward)

This report documents the Milestone 2 clustering comparison on the City Hotel (H2) data. It supersedes the future-work notes in `reports/clustering_milestone1.md`.

## Scope and verified run

- Code: `src/clustering/candidates.py`, `comparison.py` and `comparison_report.py`.
- Staged command line in `src/clustering/comparison.py`: preflight, init, baseline, optimize, verify.
- Archived run used by the application: `phase4-clustering-20261213-200512-fcb95643`.
- Run outputs (tables, PCA plots, dendrogram, saved models) are written outside the repository, as the submission rules require. The output location is set when the run is initialised; the run ID above identifies the run.
- A fresh run on H2 reproduced the archived comparison tables (timings, parameters and warnings columns excluded).

## Data and features

15 raw booking attributes are allowed: LeadTime, ArrivalDateMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, MarketSegment, DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType and CustomerType. Derived features: TotalNights, WeekendShare, PartySize, HasChildren and HasBabies.

Preprocessing: median imputation, log1p on counts, scaling, cyclic month encoding and one-hot encoding, giving 45 features.

Excluded as outcomes or later events: IsCanceled, ReservationStatus, ReservationStatusDate, ADR, DepositType, AssignedRoomType, BookingChanges, DaysInWaitingList, Country, Agent, Company, RequiredCarParkingSpaces and TotalOfSpecialRequests. No label is used to choose any setting. Seed 42 everywhere.

## Sampling

K-Means, Gaussian Mixture and Ward run on the same 3,000-row sample (seed 42), which keeps hierarchical clustering and the dendrogram computationally practical. K-Means is also run on all 79,330 rows; its silhouette is computed on a sample.

## Search scope and selection rule

- Searched parameter: k in {2, 3, 4, 5}, with k = 3 as the baseline.
- Fixed settings: K-Means uses k-means++, n_init 10, max_iter 300. Gaussian Mixture uses diagonal covariance, n_init 3, max_iter 200, reg_covar 1e-4. Ward uses Ward linkage with Euclidean distance.
- Selection rule: highest silhouette score, then lower Davies-Bouldin index, then candidate order.
- Limitation: the search covers k only. The task plan also mentioned k up to 10, an elbow plot and BIC for the Gaussian Mixture; these were not run. Covariance type, linkage and initialisation were not tuned, and DBSCAN was not evaluated.

## Results

| Group | Baseline k = 3 silhouette / DBI | Selected k = 2 silhouette / DBI |
| --- | --- | --- |
| K-Means (3,000-row sample) | 0.1976 / 1.963 | 0.3339 / 1.364 |
| Gaussian Mixture (sample) | 0.0791 / 3.133 | 0.2061 / 3.114 |
| Ward (sample) | 0.2919 / 1.187 | 0.3485 / 1.740 |
| K-Means (all rows; silhouette on a sample) | 0.1869 / 1.998 | 0.3536 / 1.533 |

k = 2 has the highest silhouette in every group. For Ward the Davies-Bouldin index is worse at k = 2 (1.740) than at k = 3 (1.187), so the two criteria disagree for that algorithm. Figures from the run: two-dimensional PCA projections of the baseline and selected clusterings, and the Ward dendrogram.

## Interpretation (K-Means on all rows, k = 2)

- Small cluster (about 7.3% of bookings): long lead time (median 207 days), 2 nights, about 50% Groups market segment, about 19% repeat guests.
- Large cluster (about 92.7%): median lead time about 70 days, 3 nights, about 52% Online TA.
- Previous cancellations: the small cluster has a median of 1, against 0 for the large cluster.

## Limitations

Silhouette values are low to moderate and the clusters are unbalanced. Ward cannot assign new bookings to a cluster. The clustering preprocessor is fitted on all rows, which is acceptable for descriptive segmentation but gives no out-of-sample validation.

## Verification

Package SHA-256 and manifest verified; the combined test suite passes (see README).
