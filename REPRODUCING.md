# Reproducing the experiments

Follow the [README setup](README.md#reproduction-guide) from the repository root. Use Python 3.13 and the packages in [requirements.txt](requirements.txt).

## Check the published results

```bash
python -m src.reproduce verify --output-dir work/verification
```

This command checks the UCI file and the train/test assignments, recomputes scores, contact counts and call-list overlap from the saved predictions, and runs the test suite. See `work/verification/verification.json` for the summary and `work/verification/logs/tests.log` for individual checks.

## Full experimental reproduction

```bash
python -m src.reproduce full --output-root work/full-reproduction --jobs 4
```

Use an empty output directory. This run copies the project to `work/full-reproduction/project/` and rebuilds the model results there. It executes Steven’s notebook and runs the other three analyses from their Python modules. The original notebooks and published files stay in place.

- If the UCI archive is unavailable, append `--raw-data /path/to/bank-additional-full.csv`. The file must match the [published checksum](results/shared/data_provenance.json).
- If Jupyter cannot open local sockets, append `--in-process` to run the notebook with IPython.
- The two forest searches usually take the longest. Check the individual files under `logs/` for progress.

The run writes its commands and timings to `acceptance.json`. Open `project/README.md` for the new results and `project/refit_differences.csv` to compare predicted labels and probabilities with the original fits. See the [macOS and Linux comparison](reports/replication.md) for differences we observed.

## Finding the results

| Question | File |
| --- | --- |
| How did the three classifiers rank the same contacts? | [Random test set](results/shared/model_comparison_random.csv) |
| Did XGBoost work on later records? | [Chronological test set](results/shared/model_comparison_chronological.csv) |
| What happened when we included call duration? | [Models selected by average precision](results/shared/model_comparison_duration_diagnostics.csv) and [models selected by error](results/bobby/leakage_table.csv) |
| What if only ten fields were available? | [Logistic regression comparison](results/steven/sensitivity/comparison.csv) |
| Who made the call list at each budget? | [Counts and rates](results/bobby/targeting/targeting_budget_results.csv) |
| Which contacts did the models agree on? | [Shared and exclusive counts at 10%](results/bobby/targeting/call_list_overlap.csv) |

To regenerate the budget and overlap tables from the saved scores without retraining, run the following from the project root. The report links to the new tables and plots.

```bash
python -m src.bobby.targeting --output-dir work/lists --report-path work/lists/report.md
```

## Running individual analyses

The repository already contains the published results. To run the steps one at a time, first make a separate copy with empty output directories. Run this after verifying the data, choosing a new path under `work/`.

```bash
python -c "from src.reproduce import prepare_full_workspace; prepare_full_workspace('work/manual', raw_data='data/raw/bank-additional-full.csv')"
cd work/manual/project
python -m src.steven.run
python -m src.sensitivity --output-dir results/steven/sensitivity
python -m src.andy.random_forest --output-dir results/andy --jobs 4
python -m src.lucas.xgboost_temporal --protocol both --output-dir results/lucas
python -m src.bobby.leakage --output-dir results/bobby --jobs 4 --retune
python -m src.bobby.integration
python -m src.bobby.targeting
```

The leakage analysis reads the earlier training folds and uses `--retune` to repeat the 36-setting search with duration. To check the comparison, budget and overlap tables without refitting or overwriting them, run the last two commands with `--check`.

The [Python examples](reports/developer_framework.md) show how to load the fixed splits, export predictions and compare another model on the same records.
