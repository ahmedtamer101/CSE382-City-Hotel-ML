# Preliminary leakage audit - classification (target: `IsCanceled`)

**Proposed prediction point:** booking confirmation, before arrival. The table and ablations below describe historical experiments. The confirmation-time contract excludes both published DepositType and ADR.

## Already removed upstream (not present in the supplied splits)
Fields that reveal or follow the outcome: `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`,
`BookingChanges`, `RequiredCarParkingSpaces`. Confirm with the team that these stay excluded for all tasks.

## Handled by design
- **Historical grouping:** GroupIds were disjoint. Validation shared 681 default predictor vectors with training. Equal inputs indicate dependence and cannot establish booking identity.
- **`GroupId`** is an identifier, never used as a feature.
- **Preprocessing leakage:** imputers, scalers and encoders are fitted inside the pipeline on train only.
- **Holdout access:** Baseline and ablation scoring used development files. Historical separate EDA reported holdout labels descriptively.

## Features flagged for review
| Feature | Evidence | Concern | Decision for M1 |
|---|---|---|---|
| `DepositType` | `Non Refund` bookings are 99.8% canceled (7,966 train rows); best single feature (val AUC 0.693) | Derived using payments through arrival or cancellation. Confirmation-time availability is unsupported | Kept; reported with and without |
| `ADR` | `ADR = 0` rows cancel 10% vs 42% overall | The published label is transaction-derived, and a booking-time quote would be a distinct feature | Kept; flagged |
| `TotalOfSpecialRequests` | 3rd strongest single feature (AUC 0.679) | Requests can be added after booking is created | Kept; flagged |
| `DaysInWaitingList` | rare (4.8% > 0) | Accumulates over time before confirmation | Kept; flagged |

## Ablation (validation set, untuned)
| Feature set | Dropped | LogReg AUC | HistGB AUC | HistGB F1 |
|---|---|---|---|---|
| all | - | 0.859 | 0.886 | 0.777 |
| no_deposit | DepositType | 0.847 | 0.881 | 0.752 |
| strict_booking_time | DepositType, ADR, TotalOfSpecialRequests, DaysInWaitingList | 0.809 | 0.835 | 0.669 |

Interpretation: performance is robust to dropping `DepositType` (AUC -0.005 for HistGB) but drops noticeably when all
four suspect fields are removed (AUC -0.05). The final model must decide, with the team, which fields are truly
available at the chosen prediction point. Full numbers: `leakage_ablation_val.csv`, `leakage_single_feature_auc.csv`.
