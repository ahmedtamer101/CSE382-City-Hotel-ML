# City Hotel application

Open PowerShell in the repository root. Use the existing verified Python 3.14.7 environment with scikit-learn 1.9.1 and the package versions in `constraints/clustering-milestone1.txt`. The CLI uses the existing scientific packages. The dashboard also needs the application requirements.

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -B -c "import sys, sklearn; print(sys.version); print(sklearn.__version__)"
& $Python -m pip show streamlit
# Run this installation only if Streamlit is missing.
& $Python -m pip install --only-binary=:all: -c .\constraints\clustering-milestone1.txt -r .\requirements-application.txt
& $Python -m pip check
& $Python -B main.py preflight
& $Python -B -m pytest -q -rs tests/test_cli.py tests/test_application.py tests/test_dashboard.py
& $Python -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. Stop the server with **Ctrl+C**. The default demo booking is 1 August 2017, 14 days lead time, BB, Direct market, Direct channel, room A and blank Agent. The verified pipeline estimates ADR at about 106.27 and cancellation probability at 17.6997%, class 0. The predictions describe that synthetic input.

## Evidence and fitted files

The application looks for the original published evidence beside the repository and reads fitted pipeline paths from the verified application manifest. Set an environment variable in the same terminal to point at an exact copy of a published run or fitted artifact. The application checks publication and artifact SHA-256 values against the verified records. Keep the verified application manifest filename and its adjacent verification file together.

| Environment variable | Value |
|---|---|
| `CSE382_STRUCTURAL_EDA` | Verified structural EDA directory with `manifest.json`, tables and figures |
| `CSE382_BASELINE_REVIEW` | Verified baseline `corrected-run-review.json` |
| `CSE382_REGRESSION_RESULTS` | Verified regression aggregate directory, including `SHA256SUMS.txt` |
| `CSE382_CLASSIFICATION_RESULTS` | Verified classification aggregate directory, including `verification.json` |
| `CSE382_CLUSTERING_RESULTS` | Verified clustering aggregate directory, including `manifest.json` |
| `CSE382_REPRESENTATION_MANIFEST` | Verified representation comparison `application-manifest.json`, with `verification.json` and aggregate outputs beside it |
| `CSE382_FINAL_HOLDOUT_RESULTS` | Explicit opt-in to the approved local final holdout publication `aggregate-final-holdout` directory, including `verification.json`, comparison tables and figures |
| `CSE382_REGRESSION_ARTIFACT` | Exact verified tuned regression `hist_gradient_boosting.joblib` |
| `CSE382_CLASSIFICATION_ARTIFACT` | Exact verified tuned classification `hist_gradient_boosting.joblib` |

The dashboard reads historical EDA aggregates from `outputs/eda`. It needs no raw H2 CSV for its normal pages or predictions. Use `main.py analyze` to display saved EDA and `main.py compare`, `main.py evaluate --task classification`, `main.py tune --task regression` and `main.py cluster --view` to inspect saved results. Run `main.py predict --task regression --booking booking.json` or use `--task classification`. The JSON fields are `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth` (English name), `ArrivalDateDayOfMonth`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType` and optional `Agent`.

Set CSE382_FINAL_HOLDOUT_RESULTS explicitly in the authorized local session to enable the **Final holdout** tabs and combined comparisons. With the setting absent, the app shows development evidence. **Model Comparison** and the CLI `compare` and `evaluate` commands show the development and final partitions together. The **Selected by grouped CV** column identifies the pipeline used by the prediction form. Keep access to the final holdout results within the approved release scope.

Keep serialized fitted files, split assignments, row-level outputs and protected data in the restricted local workspace. The source ZIP holds the code, dependency files and documented reproduction commands, not the evidence folders. Copies of the aggregate results are in [`reports/milestone2/results/`](../reports/milestone2/results/) for reading only. Use the archived source and guarded reproduction guides for work bound to the original run manifest. Any newly generated binaries need independent verification and an explicitly updated application publication record before deployment.
