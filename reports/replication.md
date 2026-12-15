# What reproduced across machines?

The README reports the original team scores. The ten-input logistic model is a supplementary analysis added on December 15. We kept the published predictions so anyone can check the tables independently of model fitting.

## Two ways to check the results

- **Verify the saved scores.** Follow the [setup instructions](../README.md#reproduction-guide). The verification command checks record IDs, partitions, labels, probabilities and metrics against the saved outputs. It also recomputes the budget results and the ten-input comparison. This is the check that [GitHub Actions](../.github/workflows/verify.yml) runs.
- **Train again.** The [full workflow](../REPRODUCING.md#full-experimental-reproduction) uses the same raw file, split manifest, seeds and training grids in a separate directory. It records the environment and commands in `acceptance.json`. Inspect `project/refit_differences.csv` for per-model label changes and maximum absolute score differences. The copy of the README shows the new model and overlap tables above the published report.

The official data checksum is in [data_provenance.json](../results/shared/data_provenance.json). The [random test results](../results/shared/model_comparison_random.csv) and Bobby’s [compatibility copy](../results/bobby/INTEGRATION_COMPATIBILITY.md) contain the same rows.

## Linux refit on December 15

We used Python 3.13.5 on Linux x86-64 with the [pinned packages](../requirements.txt), including scikit-learn 1.7.2 and XGBoost 3.4.1. We supplied the checksum-verified UCI file and used `--jobs 8 --in-process`. The latter runs the notebook cells through IPython without opening local sockets. Steven’s seven cells generated seven figures and the six-page report. The other three analyses ran through their Python modules.

| Model and holdout | Published AP | Linux AP | Published subscribers in top 824 | Linux subscribers in top 824 | Labels that changed at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, random | 0.4252 | 0.4252 | 383 | 383 | 0 |
| Random Forest, random | 0.4469 | 0.4460 | 410 | 413 | 9 |
| XGBoost, random | 0.4454 | 0.4421 | 407 | 399 | 30 |
| XGBoost, chronological | 0.4631 | 0.4480 | 385 | 422 | 312 |

The primary models above all exclude duration. Each holdout has 8,238 records. The random holdout contains 928 subscribers and the chronological holdout contains 2,540. The ten-input logistic model identified 290 subscribers in the top 824 in both the standalone check and the isolated run.

We also applied the [list comparison](../src/bobby/targeting.py) to the saved Linux refit scores. Random Forest and XGBoost shared 736 of 824 records (89.32%), compared with [749 (90.90%) in the published run](../results/bobby/targeting/call_list_overlap.csv). The two logistic models shared 455 records in both runs. The exact lists can vary across fits, but the tree models agreed more often than the two logistic models in both runs.

The largest difference occurred in chronological XGBoost. Training-fold AP selected depth 4 and minimum child weight 5 on Linux, compared with depth 2 and minimum child weight 2 originally. Both fits used 150 trees at learning rate 0.05. In both environments the later-record ROC-AUC was lower and the top 10% captured a smaller share of subscribers than on the random holdout. The exact counts and the ordering of the two ensembles by random-test ROC-AUC varied.

## Separate duration experiment

Bobby’s paired comparison selects models by classification error. Its scores answer a different question from the AP-selected primary comparison.

| Run | Minimum leaf size with duration | RF error without duration | RF error with duration | Reduction in percentage points |
| --- | ---: | ---: | ---: | ---: |
| [Original](../results/bobby/leakage_bootstrap.csv) | 1 | 10.1117% | 8.4001% | 1.7116 |
| macOS ARM64, December 9 | 5 | 10.1481% | 8.1573% | 1.9908 |
| Linux x86-64, December 15 | 1 | 10.1117% | 8.4001% | 1.7116 |

The December 9 [macOS audit](reproduction_validation.json) used Python 3.13.1 and reproduced the original primary predictions byte for byte. In the separate leakage experiment, 9 labels changed without duration and 38 changed with duration. Refitting the original duration-inclusive settings on that machine still changed 17 labels and gave 8.3394% error. The change in selected leaf size explains only part of the discrepancy.

On Linux the [prediction file](../results/bobby/lecture_model_predictions.csv), [duration-inclusive search grid](../results/bobby/rf_included_cv_error_grid.csv) and [paired bootstrap table](../results/bobby/leakage_bootstrap.csv) matched Bobby’s original files byte for byte. The exact original leakage estimates are therefore reproducible in at least one independent environment.

The original contributors used different Python builds. Lucas’s original XGBoost version and some hardware and build details were not recorded. These comparisons cannot identify the exact cause of the numerical differences. We retain all original estimates and report the refits separately.

## Verification evidence

[GitHub Actions on the experimental revision](https://github.com/stevenhu913/Datasci347_FinalProject/actions/runs/49636118236) verified the saved results and passed all 86 tests. The [earlier audit](reproduction_validation.json) records the macOS check separately.

The [Linux run record](linux_refit.json) summarizes the isolated run at [the code revision tested](https://github.com/stevenhu913/Datasci347_FinalProject/commit/4cccfccc6dbdae1979be2caa5b724d4b79727db2). All nine stages completed in 778 seconds. Of 86 tests, 85 passed and one skipped. The skipped check compares the original presentation counts only when the published prediction hashes match. It passed on the published files. The regenerated predictions still underwent alignment, metric, budget and report checks. The original artifacts remained unchanged.
