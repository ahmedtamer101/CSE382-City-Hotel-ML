# Milestone 2 aggregate results

These are read-only copies of aggregate results (tables and figures) from the saved evidence folders, which are kept outside the repository. The saved pipelines are not included. Do not edit the files here.

| Subfolder | Contents | Source run |
|---|---|---|
| `regression/` | ADR grouped CV, validation, search, residual and timing tables; actual-vs-predicted and residual plots | `CSE382-Phase2-Regression`, `20261213-184120-bba5c427` |
| `classification/` | cancellation grouped CV, validation, search and timing tables; confusion matrices, ROC and precision-recall curves | `CSE382-Phase3-Classification`, `phase3-classification-20261213-172424-b5675e40` |
| `clustering/` | comparison, candidate, profile and size tables; PCA, dendrogram and profile figures | `CSE382-Phase4-Clustering`, `phase4-clustering-20261213-200512-fcb95643` |
| `dimensionality_reduction/` | PCA/LDA comparison, explained-variance and cost tables and figures | `CSE382-Phase5-Dimensionality-Reduction`, `phase5-dimensionality-reduction-20261213-204111-bd54b747` |
| `final_holdout/` | final holdout comparison tables, metrics and figures | `CSE382-Phase7-Final-Evaluation`, `aggregate-final-holdout` (run `phase7-final-holdout-v1`) |

Manifests, verification indexes, model files and row-level data are left out. The application therefore cannot load these folders through its `CSE382_*` variables; use them for reading only.
