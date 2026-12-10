# Customer targeting under fixed contact budgets

Bobby Hu, with the team’s published duration-free Logistic Regression, Random Forest and XGBoost predictions.

## Question and design

How many observed subscribers concentrate in the highest-ranked historical records when calling capacity is limited? This analysis uses the same 8,238 random-test records, including 928 subscribers, for all three models. It performs no training, model selection, calibration or test-based threshold tuning.

We prespecify budgets of 5%, 10%, 20%, 30% and 50%. For each budget, select `ceil(budget × 8,238)` records after sorting predicted probability descending, then row ID ascending. Row-ID tie-breaking is deterministic and independent of outcomes. The resulting budgets are 412, 824, 1,648, 2,472 and 4,119 records.

Precision is subscribers selected divided by records selected. Capture is subscribers selected divided by all 928 subscribers. Expected random subscribers equal records selected times 928 / 8,238. Lift is precision divided by that historical subscription rate. The random baseline is an expectation, not one favorable random draw.

## Results

| Budget | Records selected | Method | Subscribers selected | Precision | Capture | Expected random | Lift |
|---|---:|---|---:|---:|---:|---:|---:|
| 5% | 412 | Random selection (expected) | 46.4 | 11.26% | 5.00% | 46.4 | 1.00× |
| 5% | 412 | Logistic regression | 236 | 57.28% | 25.43% | 46.4 | 5.08× |
| 5% | 412 | Random Forest | 250 | 60.68% | 26.94% | 46.4 | 5.39× |
| 5% | 412 | XGBoost | 245 | 59.47% | 26.40% | 46.4 | 5.28× |
| 10% | 824 | Random selection (expected) | 92.8 | 11.26% | 10.00% | 92.8 | 1.00× |
| 10% | 824 | Logistic regression | 383 | 46.48% | 41.27% | 92.8 | 4.13× |
| 10% | 824 | Random Forest | 410 | 49.76% | 44.18% | 92.8 | 4.42× |
| 10% | 824 | XGBoost | 407 | 49.39% | 43.86% | 92.8 | 4.38× |
| 20% | 1,648 | Random selection (expected) | 185.6 | 11.26% | 20.00% | 185.6 | 1.00× |
| 20% | 1,648 | Logistic regression | 560 | 33.98% | 60.34% | 185.6 | 3.02× |
| 20% | 1,648 | Random Forest | 578 | 35.07% | 62.28% | 185.6 | 3.11× |
| 20% | 1,648 | XGBoost | 574 | 34.83% | 61.85% | 185.6 | 3.09× |
| 30% | 2,472 | Random selection (expected) | 278.5 | 11.26% | 30.01% | 278.5 | 1.00× |
| 30% | 2,472 | Logistic regression | 627 | 25.36% | 67.56% | 278.5 | 2.25× |
| 30% | 2,472 | Random Forest | 647 | 26.17% | 69.72% | 278.5 | 2.32× |
| 30% | 2,472 | XGBoost | 652 | 26.38% | 70.26% | 278.5 | 2.34× |
| 50% | 4,119 | Random selection (expected) | 464.0 | 11.26% | 50.00% | 464.0 | 1.00× |
| 50% | 4,119 | Logistic regression | 735 | 17.84% | 79.20% | 464.0 | 1.58× |
| 50% | 4,119 | Random Forest | 751 | 18.23% | 80.93% | 464.0 | 1.62× |
| 50% | 4,119 | XGBoost | 756 | 18.35% | 81.47% | 464.0 | 1.63× |

At the 824-record budget, Logistic Regression selects 383 observed subscribers, Random Forest 410, and XGBoost 407. Random selection has an expectation of 92.8225. Random Forest’s selected group has 49.76% precision and captures 44.18% of subscribers, a 4.42× concentration relative to random selection. The small RF–XGBoost difference on one holdout does not establish statistical superiority.

At the 1,648-record budget, Random Forest captures 578 observed subscribers. Larger budgets capture more subscribers while admitting lower-ranked records.

![Cumulative gains](../results/bobby/targeting/figures/cumulative_gains.png)

![10% contact-budget comparison](../results/bobby/targeting/figures/targeting_10_percent.png)

## Validation and reproduction

Every prediction group is validated against the checksum-protected shared split manifest for row IDs, true labels, protocol, sample size, unique records, finite probabilities and saved labels at the strict `probability > 0.5` rule. Ranking uses probabilities rather than those binary labels. Source hashes and the rounding/tie rules are recorded in [analysis_metadata.json](../results/bobby/targeting/analysis_metadata.json).

```bash
python -m src.bobby.targeting --check
python -m src.bobby.targeting --output-dir tmp/targeting-reproduction --report-path tmp/targeting-reproduction.md
```

Published data: [all budget results](../results/bobby/targeting/targeting_budget_results.csv). The calculation lives in [src/bobby/targeting.py](../src/bobby/targeting.py).

## Interpretation and limitations

This is retrospective ranking of historically contacted records from one bank. Concentration of observed subscribers is not evidence that contacting these records causes additional subscriptions, four times more sales, profit, or success among previously uncontacted customers. Removing duration does not verify the scoring-time availability of every other predictor. There are no unique customer IDs, no prospective intervention and no targeting uncertainty interval. Budgets are reported together rather than selected to maximize a favorable test result.
