# Who should the bank call next?

Emory University · DATASCI 347 · Fall 2026

Steven Hu, Andy Wang, Lucas Huang and Bobby Hu

[Results](#results) · [Run the analysis](#reproduction-guide) · [Code and notebooks](#repository-navigation)

## Abstract

Suppose a bank can call 824 of the 8,238 contacts in our test set. How many of the 928 customers who subscribed would each model have put on the list? A random draw would include about 93. Logistic regression picked 383, Random Forest 410 and XGBoost 407. When we restricted logistic regression to customer details and prior campaign history, the count fell to 290. The choice of inputs made a bigger difference than the choice of classifier.

![Observed subscribers selected at the 10% historical contact budget](results/bobby/targeting/figures/targeting_10_percent.png)

*Each model ranked the same random test set using 19 predictors. We left out call duration because the bank would only know it after the call.*

## Introduction

Of the 41,188 contacts in the UCI Bank Marketing data, 4,640 ended in a term-deposit subscription. A model that predicted “no” for everyone would be 89% accurate. It would give the bank no way to decide whom to call first.

We used logistic regression as a baseline and tested whether two tree models could improve the ranking by picking up interactions between customer history and campaign conditions. We also wanted to know how well the rankings held up on later records.

Moro, Cortez and Rita (2014) studied bank telemarketing with rolling evaluation windows. UCI warns that call duration can leak information about the outcome. We took that warning a step further. The data also include the channel used for the last call, the number of calls so far and economic indicators. What happens if the bank cannot supply those values when it builds the list?

## Experimental Setup

**Data.** The [UCI Bank Marketing file](data/README.md) contains 20 predictors and a binary outcome, in source order from May 2008 to November 2010. Customer identifiers and exact timestamps are unavailable. We retain all 41,188 records, including 12 excess duplicates.

We used the same [row assignments](results/shared/split_manifest.csv) for every model in a given experiment. Both splits have 32,950 training records and 8,238 test records.

| Split | How we tuned the models | Subscribers in the test set |
| --- | --- | ---: |
| Random | Five stratified folds on the training set, seed 347 | 928 (11.26%) |
| Chronological | Five expanding windows, each validated on the next block of records | 2,540 (30.83%) |

We trained chronological XGBoost from scratch. Some records in its test period belong to the random training set, so reusing a model or preprocessing from that split would leak later information.

Within each fold, we standardized numerical inputs and learned categorical levels on the training rows. We kept literal `unknown` values. We omitted the [first category](results/steven/model_parameters.json) of each feature and encoded unseen levels as all zeros.

One coding decision mattered for the whole project. UCI describes `pdays=999` as no previous contact, but [4,110 of the 5,625 records with prior contacts](results/shared/contact_history_crosstab.csv) had that code. All 4,110 recorded a previous failure. We used `previous > 0` to identify contact history and gave 999 its own indicator. The indicator does not mean confirmed absence of prior contact.

We picked the settings with the highest mean validation average precision (AP). AP rewards placing subscribers near the top of the list. ROC-AUC measures how often a randomly chosen subscriber outranks a nonsubscriber, with half credit for ties. We used `p > 0.5` for the [classification metrics](results/shared/model_comparison_random.csv) and ranked scores directly for the call lists.

| Model | Training search | Settings selected |
| --- | --- | --- |
| L2 logistic regression | Five values of `C` from 0.01 to 100 | `C=1` with and without duration |
| Random Forest | 36 combinations of tree count, depth, leaf size and features per split | 100 trees, depth 8, minimum 10 observations per leaf, half the features per split |
| XGBoost | [Four configurations](src/lucas/xgboost_temporal.py) per split | 150 trees and learning rate 0.05 for both. Depth 4 and child weight 5 for random, depth 2 and child weight 2 for chronological |

We used Python 3.13 with [pinned dependencies](requirements.txt), including scikit-learn 1.7.2 and XGBoost 3.4.1. [Replication notes](reports/replication.md) compare macOS and Linux results.

## Results

### How much does call duration change the result?

When we removed call duration, logistic regression identified 203 of 928 subscribers at the 0.5 cutoff, down from 375. That cost 18.53 percentage points of [recall](results/steven/logistic_metrics.csv), yet accuracy fell just 1.21 points because most contacts did not subscribe.

Bobby repeated the comparison using the lowest cross-validation error to choose settings for each fit. Including duration reduced test error under this rule too.

| Model family | Error without duration | Error with duration | Error reduction | Paired bootstrap SE |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 10.25% | 9.20% | 1.04 percentage points | 0.23 percentage points |
| Random Forest | 10.11% | 8.40% | 1.71 percentage points | 0.27 percentage points |

We calculated the differences before rounding. The [bootstrap standard errors](results/bobby/leakage_bootstrap.csv) come from 1,000 draws of paired test rows, holding each fitted model fixed. The forest’s error reduction was 1.71 points in the original and Linux runs and [1.99 on macOS](reports/replication.md).

### Which records could the bank rank before a call?

We reran logistic regression with just ten customer and prior-campaign fields. We left out the contact channel, month, weekday, current campaign count and five economic indicators. We held the split, penalty setting (`C=1`) and call budget fixed.

| Logistic regression inputs | ROC-AUC | AP | Subscribers in top 824 |
| --- | ---: | ---: | ---: |
| 20 including completed-call duration, diagnostic only | 0.9311 | 0.5866 | 497 |
| 19 excluding duration | 0.7725 | 0.4252 | 383 |
| 10 customer and prior-campaign fields | 0.6818 | 0.3050 | 290 |

The smaller model still found 290 of 928 subscribers (31.25%). Removing the nine fields together put 93 fewer subscribers on the list. This [exploratory comparison](results/steven/sensitivity/comparison.csv) reused the original test set. We cannot tell which of the nine fields accounts for the difference or [which fields the bank knew before calling](reports/feature_availability.md).

### How much did the tree models add?

All three models used the same [random test set](results/shared/model_comparison_random.csv) and the 19 predictors that remain after removing duration.

| Model | ROC-AUC | AP | Test error | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Always no | 0.5000 | 0.1126 | 11.26% | 0.00% |
| Logistic regression | 0.7725 | 0.4252 | 10.34% | 21.88% |
| Random Forest | 0.7870 | 0.4469 | 10.15% | 24.35% |
| XGBoost | 0.7868 | 0.4454 | 10.26% | 22.84% |

Tuning the forest raised training error from 0.50% to 9.19%, but [test AP](results/andy/comparison.csv) improved from 0.379 to 0.447. The unrestricted trees had fit the training data more closely and ranked new records less accurately.

The two ensembles were close enough that the order changed with the [call budget](reports/targeting_results.md). Random Forest found three more subscribers than XGBoost at 10%. At 30%, XGBoost found five more than Random Forest.

| Share of records selected | Contacts | Logistic regression | Random Forest | XGBoost |
| --- | ---: | ---: | ---: | ---: |
| 10% | 824 | 383 | 410 | 407 |
| 30% | 2,472 | 627 | 647 | 652 |

Entries count observed subscribers. We rounded each budget up to a whole contact and broke score ties by row ID. [All five budgets](results/bobby/targeting/targeting_budget_results.csv) use the same rule.

### Would the same call budget work on later records?

Only XGBoost was tested on later records. Its [ROC-AUC](results/shared/model_comparison_chronological.csv) fell from 0.7868 to 0.6683, even though AP rose from 0.4454 to 0.4631. The baseline for AP also rose because the later records had a much higher subscription rate.

We applied the same 824-contact budget to each XGBoost ranking. Lift compares the subscription rate on the list with the rate in that test set.

| Holdout | Subscribers in top 824 | Share of subscribers found | Lift over random selection |
| --- | ---: | ---: | ---: |
| Random | 407 of 928 | 43.86% | 4.38× |
| Later records | 385 of 2,540 | 15.16% | 1.52× |

The two lists contain similar numbers of subscribers, yet the later list reaches a much smaller share of them. With only 824 slots, even a perfect ranking could reach just 32.44% of the 2,540 later subscribers. The [Linux run](reports/replication.md) selected a different tree depth but showed the same pattern. Lift fell from 4.30× to 1.66×.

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

Previous campaign success was associated with [2.09 times the odds of subscription](results/steven/logistic_coefficients.csv) compared with previous failure, holding other inputs fixed. Customers who had received more calls in the current campaign had lower estimated odds. One possible explanation is that staff called harder-to-reach customers more often. These data cannot tell us whether another call would help.

The five economic indicators accounted for 65.38% of [Random Forest impurity importance](results/andy/feature_importance.csv). They may help identify campaign periods that appear in both parts of the random split. That could make predictions harder on later records. We cannot isolate this explanation because the subscription rate and selected XGBoost settings also changed.

[Four test records](results/steven/duplicate_sensitivity.csv) exactly matched training records. Excluding them barely changed the logistic regression results. We cannot rule out other repeat customers without customer IDs. A new campaign would let the bank check which inputs were available at the time and compare calling policies prospectively.

## Conclusion

We would check the bank’s records before spending more time tuning the classifier. At 824 calls, switching from logistic regression to Random Forest added 27 observed subscribers to the list. Restricting logistic regression to the ten customer and history fields took 93 off it. These counts describe people the bank actually contacted. They cannot tell us how many extra subscriptions a new calling policy would produce.

## References

1. Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306).
2. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. [doi:10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001).
3. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
5. scikit-learn 1.7 documentation: [logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html), [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html), [Random Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
6. XGBoost documentation: [feature-importance definitions](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.get_score). The pinned tree wrapper defaults to normalized average gain when `importance_type` is unset.
7. Emory DATASCI 347 (Fall 2026), course materials and [official project guidelines](https://docs.google.com/document/d/1DwONQ-F60IPUglpuqEIstMyX9YBNX1BJjLjb10ClsWk/edit). [Course-method mapping](reports/course_connections.md).

## Reproduction guide

Use Python 3.13. Initial dependency installation and official data acquisition require internet access. Start in the directory where you want to clone the repository.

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

Use a new directory. The run executes Steven’s notebook, fits the ten-input model, reruns the remaining workflows from source and regenerates the comparison and targeting results. The other three notebooks display the original analyses. Add `--in-process` if local Jupyter sockets are unavailable or `--raw-data /path/to/bank-additional-full.csv` to use a checksum-verified local file.

Inspect `acceptance.json`, `project/README.md` and `project/refit_differences.csv` inside the output directory. The latter lists changed labels and the maximum score difference by model. [GitHub Actions](.github/workflows/verify.yml) checks the published results. [Replication notes](reports/replication.md) explain platform differences and the [workflow guide](REPRODUCING.md) lists individual commands.

## Repository navigation

| Team member | Analysis | Results |
| --- | --- | --- |
| Steven Hu | [Data exploration and logistic regression](notebooks/steven_analysis.ipynb) | [Report](reports/steven_results.md) · [Tables](results/steven/) |
| Andy Wang | [Random Forest](notebooks/andy_random_forest.ipynb) | [Tuning, weighting and importance](results/andy/) |
| Lucas Huang | [XGBoost and chronological validation](notebooks/lucas_xgboost_temporal.ipynb) | [Report](reports/lucas_methods.md) · [Tables](results/lucas/) |
| Bobby Hu | [Leakage and paired bootstrap](notebooks/bobby_leakage.ipynb) | [Targeting report](reports/targeting_results.md) · [Tables](results/bobby/) |

[Data and cleaning](data/README.md) · [Source code](src/) · [Shared results](results/shared/) · [Tests](tests/) · [Course methods](reports/course_connections.md)
