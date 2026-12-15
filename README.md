# Who should the bank call next?

Emory University · DATASCI 347 · Fall 2026

Steven Hu, Andy Wang, Lucas Huang and Bobby Hu

[Results](#results) · [Run the analysis](#reproduction-guide) · [Code and notebooks](#repository-navigation)

## Abstract

We ranked 8,238 historical bank contacts for a call list with 824 slots. Random Forest and XGBoost agreed on 91% of the list and selected 410 and 407 observed subscribers, respectively. Logistic regression selected 383. When we limited it to customer details and prior campaign history, nearly half the list changed and the count fell to 290.

![Observed subscribers selected at the 10% historical contact budget](results/bobby/targeting/figures/targeting_10_percent.png)

*Each classifier in the chart used 19 predictors. A random list would include about 93 of the 928 subscribers.*

## Introduction

Of the 41,188 contacts in the UCI Bank Marketing data, 4,640 ended in a term-deposit subscription. A model that predicted “no” for everyone would be 89% accurate. It would give the bank no way to decide whom to call first.

We used logistic regression as a baseline. Random Forest and XGBoost can capture interactions between customer history and campaign conditions, so we compared the records each model would put on the list.

Moro, Cortez and Rita (2014) evaluated bank telemarketing models over rolling windows. We tested XGBoost on later records and asked a second question about timing. Beyond call duration, which UCI flags as a source of leakage, what else might be missing when the bank has to choose whom to call?

## Experimental Setup

**Data.** The [UCI Bank Marketing file](data/README.md) contains 20 predictors and a binary outcome, in source order from May 2008 to November 2010. Customer identifiers and exact timestamps are unavailable. We retained all 41,188 records, including 12 excess duplicates.

Every model within a split used the same [32,950 training and 8,238 test records](results/shared/split_manifest.csv).

| Split | How we tuned the models | Subscribers in the test set |
| --- | --- | ---: |
| Random | Five stratified folds on the training set, seed 347 | 928 (11.26%) |
| Chronological | Five expanding windows, each validated on the next block of records | 2,540 (30.83%) |

We retrained XGBoost for the chronological split because the random training set includes some later test records.

Within each fold, we standardized numerical inputs and learned categorical levels on the training rows. We kept literal `unknown` values. We omitted the [first level](results/steven/model_parameters.json) of each categorical feature and encoded unseen levels as all zeros.

UCI describes `pdays=999` as no previous contact, but [4,110 of the 5,625 records with prior contacts](results/shared/contact_history_crosstab.csv) had that code. All 4,110 recorded a previous failure. We used `previous > 0` to identify contact history and gave 999 its own indicator. The indicator does not mean confirmed absence of prior contact.

For the main comparison we chose settings by mean validation average precision (AP). AP rewards placing subscribers near the top of the list. ROC-AUC measures how often a randomly chosen subscriber outranks a nonsubscriber, with half credit for ties. We used `p > 0.5` for the [classification metrics](results/shared/model_comparison_random.csv) and ranked scores directly for the call lists.

| Model | Training search | Settings selected |
| --- | --- | --- |
| L2 logistic regression | Five values of `C` from 0.01 to 100 | `C=1` with and without duration |
| Random Forest | 36 combinations of tree count, depth, leaf size and features per split | 100 trees, depth 8, minimum 10 observations per leaf, half the features per split |
| XGBoost | [Four configurations](src/lucas/xgboost_temporal.py) per split | 150 trees and learning rate 0.05 for both. Depth 4 and child weight 5 for random, depth 2 and child weight 2 for chronological |

We used Python 3.13 with [pinned dependencies](requirements.txt), including scikit-learn 1.7.2 and XGBoost 3.4.1. [Replication notes](reports/replication.md) compare macOS and Linux results.

## Results

### Call duration and test error

When we removed call duration, logistic regression identified 203 of 928 subscribers at the 0.5 cutoff, down from 375. That cost 18.53 percentage points of [recall](results/steven/logistic_metrics.csv), yet accuracy fell just 1.21 points because most contacts did not subscribe.

Bobby repeated the comparison using the lowest cross-validation error to choose settings for each fit. Including duration reduced test error under this rule too.

| Model family | Error without duration | Error with duration | Error reduction | Paired bootstrap SE |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 10.25% | 9.20% | 1.04 percentage points | 0.23 percentage points |
| Random Forest | 10.11% | 8.40% | 1.71 percentage points | 0.27 percentage points |

Differences use unrounded values. The [bootstrap standard errors](results/bobby/leakage_bootstrap.csv) come from 1,000 draws of paired test rows, holding each fitted model fixed. The forest’s error reduction was 1.71 points in the original and Linux runs and [1.99 on macOS](reports/replication.md).

### Restricting the inputs available before a call

We reran logistic regression with just ten customer and prior-campaign fields. We left out the contact channel, month, weekday, current campaign count and five economic indicators. We held the split, penalty setting (`C=1`) and call budget fixed.

| Logistic regression inputs | ROC-AUC | AP | Subscribers in top 824 |
| --- | ---: | ---: | ---: |
| 20 including completed-call duration, diagnostic only | 0.9311 | 0.5866 | 497 |
| 19 excluding duration | 0.7725 | 0.4252 | 383 |
| 10 customer and prior-campaign fields | 0.6818 | 0.3050 | 290 |

This [exploratory comparison](results/steven/sensitivity/comparison.csv) reused the original test set. It measures the combined change from removing nine inputs. The [field-by-field review](reports/feature_availability.md) explains why their availability is uncertain.

### Comparing classifiers on the same contacts

All three models used the same [random test set](results/shared/model_comparison_random.csv) and the 19 predictors that remain after removing duration.

| Model | ROC-AUC | AP | Test error | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Always no | 0.5000 | 0.1126 | 11.26% | 0.00% |
| Logistic regression | 0.7725 | 0.4252 | 10.34% | 21.88% |
| Random Forest | 0.7870 | 0.4469 | 10.15% | 24.35% |
| XGBoost | 0.7868 | 0.4454 | 10.26% | 22.84% |

Tuning the forest raised training error from 0.50% to 9.19%, but [test AP](results/andy/comparison.csv) improved from 0.379 to 0.447. The unrestricted trees had fit the training data more closely and ranked new records less accurately.

### Who made the call list?

We took the highest 10% of scores (824 records), breaking ties by ascending row ID. [Overlap](results/bobby/targeting/call_list_overlap.csv) equals shared records divided by 824. Counts in parentheses are subscribers. Logistic (19) and Logistic (10) use 19 and 10 inputs, respectively.

| Model A | Model B | Shared records | Overlap | Only A | Only B |
| --- | --- | ---: | ---: | ---: | ---: |
| Random Forest | XGBoost | 749 (383) | 90.90% | 75 (27) | 75 (24) |
| Logistic (19) | Random Forest | 676 (341) | 82.04% | 148 (42) | 148 (69) |
| Logistic (19) | Logistic (10) | 455 (242) | 55.22% | 369 (141) | 369 (48) |

Among the 75 records unique to each tree model, Random Forest found three more subscribers. At a [30% budget](reports/targeting_results.md), XGBoost led by five. Changing the logistic regression inputs replaced 369 records, including 141 subscribers. Only 48 subscribers appeared among their replacements.

### The same budget on later records

On later records, XGBoost’s [ROC-AUC](results/shared/model_comparison_chronological.csv) fell from 0.7868 to 0.6683 while AP rose from 0.4454 to 0.4631. Lift divides the subscription rate among the top 824 by the overall rate in each test set.

| Holdout | Subscribers in top 824 | Share of subscribers found | Lift over random selection |
| --- | ---: | ---: | ---: |
| Random | 407 of 928 | 43.86% | 4.38× |
| Later records | 385 of 2,540 | 15.16% | 1.52× |

Even a perfect ranking could reach only 32.44% of the later subscribers with 824 slots. The [Linux refit](reports/replication.md) selected a different tree depth and also showed a drop in lift, from 4.30× to 1.66×.

<details>
<summary>Recompute subscriber capture and lift from the saved predictions</summary>

Run this Python example from the repository root after installing the dependencies.

```python
import pandas as pd

for split in ("random", "chronological"):
    path = f"results/lucas/{split}/xgb_no_duration_{split}_no_duration_predictions.csv"
    scores = pd.read_csv(path).sort_values(
        ["predicted_probability", "row_id"], ascending=[False, True]
    )
    selected = scores.head((len(scores) + 9) // 10)
    hits = selected.true_label.sum()
    total = scores.true_label.sum()
    lift = selected.true_label.mean() / scores.true_label.mean()
    print(split, len(selected), f"{hits}/{total}", f"{hits / total:.2%}", f"{lift:.2f}×")
```

</details>

## Supplementary Results

[Logistic regression](results/steven/logistic_cv_summary.csv) selected `C=1` in both searches. The corresponding mean validation errors were 8.82% with duration and 10.00% without it. [Class weighting](results/andy/weighting_cv.csv) improved forest AP on just two of five folds and lowered the mean by 0.0016, so we kept equal weights.

The [forest search](results/andy/tuning_summary.csv) and XGBoost searches on [random](results/lucas/random/grid_search.csv) and [chronological](results/lucas/chronological/grid_search.csv) records show the results for every setting. The [cumulative gains plot](results/bobby/targeting/figures/cumulative_gains.png) shows how subscriber capture changes as the call list grows.

## Discussion

Call duration tells us something about a conversation that has already happened. Using it to choose whom to call gives the model information the bank cannot have yet. Accuracy hides much of the damage from removing it because almost nine out of ten contacts in the random test set did not subscribe.

The two ensembles learned from the same contacts and inputs. Both ranked the economy-wide employment indicator `nr_employed` first by their respective measures of importance ([forest](results/andy/feature_importance.csv), [XGBoost](results/lucas/random/feature_importance.csv)). Both may have picked up similar patterns across campaign periods. The importance scores use different scales and cannot explain individual selections.

In the 19-field logistic model, previous campaign success was associated with [2.09 times the odds of subscription](results/steven/logistic_coefficients.csv) compared with failure, holding other inputs fixed. Retaining that history while dropping campaign details and economic conditions changed nearly half the list. The availability of those nine fields mattered more here than the choice between the two ensembles.

A higher subscription rate raised the baseline for AP on later records. XGBoost lost much of its advantage over random selection. The training data, tuning choices and test population all changed. Only XGBoost faced this test, so we cannot rank the three models for a future campaign.

[Four test records](results/steven/duplicate_sensitivity.csv) exactly matched training records. Excluding them barely changed the logistic results. Without customer IDs, we cannot rule out repeated contacts.

## Conclusion

For a pilot, we would rank contacts using only fields the bank can verify before calling. If the bank can supply all 19 fields, either tree model is a reasonable starting point. Otherwise, the ten-field logistic model gives a baseline to test. We would randomly hold back part of the selected list to measure how many extra subscriptions calling actually generates.

## References

1. Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306).
2. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. [doi:10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001).
3. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
5. scikit-learn 1.7 documentation: [logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html), [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html), [Random Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
6. XGBoost documentation: [feature-importance definitions](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.get_score). The pinned tree wrapper defaults to normalized average gain when `importance_type` is unset.
7. Emory DATASCI 347 (Fall 2026), course materials and [official project guidelines](https://docs.google.com/document/d/1DwONQ-F60IPUglpuqEIstMyX9YBNX1BJjLjb10ClsWk/edit). [Course-method mapping](reports/course_connections.md).

## Reproduction guide

Use Python 3.13 and an internet connection for the packages and UCI data.

```bash
git clone https://github.com/stevenhu913/Datasci347_FinalProject.git
cd Datasci347_FinalProject
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.reproduce verify --output-dir work/verification
```

This downloads the official data if needed, verifies its checksum and split assignments, recomputes metrics from saved scores and runs the tests. It does not retrain the models.

### Retrain in an isolated directory

```bash
python -m src.reproduce full --output-root work/full-reproduction --jobs 4
```

Use a new directory. The run executes Steven’s notebook, fits the ten-input model and reruns the remaining analyses from source, including list overlap. The other three notebooks display the original analyses. Add `--in-process` if local Jupyter sockets are unavailable or `--raw-data /path/to/bank-additional-full.csv` to use a checksum-verified local file.

Inspect `acceptance.json`, `project/README.md` and `project/refit_differences.csv` inside the output directory. The latter lists changed labels and the maximum score difference by model. [GitHub Actions](.github/workflows/verify.yml) checks the published results. [Replication notes](reports/replication.md) explain platform differences and the [workflow guide](REPRODUCING.md) lists individual commands.

## Repository navigation

| Team member | Analysis | Results |
| --- | --- | --- |
| Steven Hu | [Data exploration and logistic regression](notebooks/steven_analysis.ipynb) | [Report](reports/steven_results.md) · [Tables](results/steven/) |
| Andy Wang | [Random Forest](notebooks/andy_random_forest.ipynb) | [Tuning, weighting and importance](results/andy/) |
| Lucas Huang | [XGBoost and chronological validation](notebooks/lucas_xgboost_temporal.ipynb) | [Report](reports/lucas_methods.md) · [Tables](results/lucas/) |
| Bobby Hu | [Leakage and paired bootstrap](notebooks/bobby_leakage.ipynb) | [Targeting report](reports/targeting_results.md) · [Tables](results/bobby/) |

[Data and cleaning](data/README.md) · [Source code](src/) · [Shared results](results/shared/) · [Tests](tests/) · [Course methods](reports/course_connections.md)
