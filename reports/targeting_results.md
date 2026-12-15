# Customer targeting under fixed contact budgets

Bobby Hu

## Ranking contacts

We ranked the same 8,238 contacts by each model’s predicted probability of subscription. All three models excluded call duration. Of these contacts, 928 subscribed.

We took the top 5%, 10%, 20%, 30% and 50% of each list, rounding the number of contacts up and breaking ties by ascending row ID. At 10%, for example, we have room for 824 calls. A random list of that size would contain 824 × 928 / 8,238 ≈ 93 subscribers on average.

Precision tells us what fraction of the list subscribed. Capture tells us what fraction of all 928 subscribers made the list. Lift divides precision by the overall subscription rate.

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

Of the 824 contacts Random Forest picked, 410 subscribed (49.76%). That list included 44.18% of all subscribers. Doubling the list to 1,648 contacts added 168 more.

At 10%, Random Forest and XGBoost picked 410 and 407 subscribers respectively. At 30%, the counts were 647 and 652. We have only one random test set and no uncertainty intervals for these counts.

## Comparing the top 10% lists

The [overlap table](../results/bobby/targeting/call_list_overlap.csv) compares pairs of lists, including a separate logistic regression restricted to ten customer and history fields. We matched records by row ID and divided the shared count by the size of one list. The last three columns count subscribers on both lists, on A alone and on B alone. Each subscribed record counts once per pair.

![Cumulative gains](../results/bobby/targeting/figures/cumulative_gains.png)

![10% contact-budget comparison](../results/bobby/targeting/figures/targeting_10_percent.png)

## Validation and reproduction

We checked each set of predictions against the same test rows and outcomes. The checks cover duplicate IDs, split membership, sample size, valid probabilities and labels at the 0.5 cutoff. We used the probabilities to rank contacts. For file hashes and tie rules, see [analysis_metadata.json](../results/bobby/targeting/analysis_metadata.json).

```bash
python -m src.bobby.targeting --check
python -m src.bobby.targeting --output-dir tmp/targeting-reproduction --report-path tmp/targeting-reproduction.md
```

[All budget results](../results/bobby/targeting/targeting_budget_results.csv) · [Python code](../src/bobby/targeting.py)

## Testing a new calling policy

The bank contacted everyone in these data. High lift is not evidence that calling caused extra subscriptions. To measure that effect, the bank could randomly hold back some contacts on the ranked list and compare subscription rates. It would need customer IDs to avoid assigning the same person to both groups and a record of which inputs were available before each call.
