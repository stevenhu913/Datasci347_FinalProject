# Who should the bank call next?

**Predicting term-deposit subscriptions under realistic information constraints**

Emory DATASCI 347, Fall 2026

| Team member | Contribution |
| --- | --- |
| Steven Hu | Data audit, preprocessing, EDA, logistic regression and shared experimental framework |
| Andy Wang | Random Forest, hyperparameter tuning, class weighting, overfitting and feature importance |
| Lucas Huang | XGBoost and chronological generalization |
| Bobby Hu | Information leakage, bootstrap evaluation, results integration and contact-budget targeting |

[Results](#results) · [Reproduction guide](#reproduction-guide) · [Repository navigation](#repository-navigation) · [Course connections](reports/course_connections.md)

## Abstract

If a bank can call only one customer in ten, how many subscribers can it identify? We studied 41,188 historical contacts. Among the top 824 of 8,238 test records, logistic regression identified 383 subscribers without call duration and 290 under stricter information limits. Random selection would average 93. The tree ensembles ranked slightly better than the 19-input logistic model. XGBoost’s advantage over random selection shrank on later records.

![Observed subscribers selected at the 10% historical contact budget](results/bobby/targeting/figures/targeting_10_percent.png)

*Random holdout. The three fitted models use all 19 duration-free inputs. Random selection is an expectation.*

## Introduction

A bank must choose whom to call before it knows how long the conversation will last. Only 4,640 of 41,188 records show a term-deposit subscription. Predicting “no” every time would be 89% accurate and identify no subscribers. We therefore ask three questions.

1. How many subscribers can the bank identify without information recorded during the call?
2. Do tree ensembles improve enough on logistic regression to justify their complexity?
3. Does a fixed call budget work as well on later records?

Logistic regression gives an interpretable baseline. Random Forest allows interactions between customer history and campaign conditions. XGBoost fits trees sequentially to correct earlier errors. We compare all three on the same test records.

Moro, Cortez and Rita (2014) studied targeting and rolling-window evaluation. UCI also flags duration as a source of leakage. Our [extension](reports/course_connections.md) measures how much ranking performance depends on nine additional fields with uncertain recording times. We also check a conflict in the contact history and compare the same budget across two validation designs.

## Experimental Setup

**Data.** The [UCI Bank Marketing file](data/README.md) contains 20 predictors and a binary outcome, in source order from May 2008 to November 2010. Customer identifiers and exact timestamps are unavailable. We retain all 41,188 records, including 12 excess duplicates.

**Validation.** A [fixed manifest](results/shared/split_manifest.csv) records both partitions. Each uses 32,950 training and 8,238 test rows.

| Design | Training and validation | Test subscribers |
| --- | --- | ---: |
| Random | Stratified split and five shared stratified folds, seed 347 | 928 (11.26%) |
| Chronological | Earliest records and five expanding training windows, each validated on the next block | 2,540 (30.83%) |

Some later test records appear in the random training set. We therefore tuned and fitted chronological XGBoost independently.

**Preprocessing.** Each fold learns scaling and one-hot encoding from its training rows. We omit the alphabetically first category, retain literal `unknown` values and encode unseen levels with all zeros. The [logistic regression (LR) settings](results/steven/model_parameters.json) record reference categories. Of the 5,625 records with previous contacts, 4,110 (73.1%) have `pdays=999`. Reading that code as “never contacted” would contradict the recorded history for most of this group. We encode recorded days and a separate flag for 999. The flag does not mean confirmed absence of prior contact. The original fits use 54 encoded inputs with duration and 53 without it.

**Model selection.** We select each primary model by its mean **average precision (AP)** across the training folds. The [feature-availability audit](reports/feature_availability.md) explains why duration exclusion alone does not establish deployment readiness.

| Method | Training search | Selected settings |
| --- | --- | --- |
| L2 logistic regression | `C` = 0.01, 0.1, 1, 10, 100; smaller `C` means stronger shrinkage | `C=1` for both duration feature sets; `lbfgs`, tolerance 1e-7, at most 3,000 iterations |
| Random Forest | 36 combinations: 100/300 trees; depth 8/16/unrestricted; leaf size 1/5/10; square root/50% of encoded features | 100 trees, depth 8, leaf size 10, 50% features, unweighted |
| XGBoost | Four prespecified configurations, evaluated separately for each protocol | Random: 150 trees, depth 4, learning rate 0.05, child weight 5. Chronological: 150 trees, depth 2, learning rate 0.05, child weight 2 |

The complete [XGBoost grid](src/lucas/xgboost_temporal.py) also fixes row/column subsampling at 0.85, L2 tree regularization at 1 and seed 347.

**Evaluation.** AP summarizes precision as recall increases. ROC-AUC measures how often a subscriber outranks a nonsubscriber, with half credit for ties. We also report [confusion counts and classification metrics](results/shared/model_comparison_random.csv) at a fixed `p > 0.5` threshold. For budget decisions we rank scores directly.

**Environment.** We used Python 3.13, scikit-learn 1.7.2, NumPy 2.3.5 and pandas 2.2.3. The [requirements](requirements.txt) include XGBoost 3.4.1. The [replication record](FINAL_SUBMISSION_AUDIT.md) compares macOS and Linux runs.

## Results

### Unavailable duration makes performance look better

Removing duration from logistic regression reduced AP from 0.587 to 0.425 and [recall](results/shared/model_comparison_duration_diagnostics.csv) by 18.53 percentage points. Accuracy fell by only 1.21 points. The large majority of negative outcomes masks the loss in subscriber detection.

In a separate leakage experiment, Bobby minimized mean five-fold classification error for each feature set. Including duration also improved apparent performance under this rule.

| Model family | Error without duration | Error with duration | Error reduction | Paired bootstrap SE |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 10.25% | 9.20% | 1.04 percentage points | 0.23 percentage points |
| Random Forest | 10.11% | 8.40% | 1.71 percentage points | 0.27 percentage points |

The [paired bootstrap](results/bobby/leakage_bootstrap.csv) resampled the same test rows for both fits 1,000 times. Standard errors (SEs) exclude training and selection uncertainty. Settings other than duration can change during retuning. All differences use unrounded estimates.

A Linux refit reproduced Bobby’s published prediction file and the 1.71-point forest error reduction exactly. A macOS refit gave 1.99 points. The [replication record](FINAL_SUBMISSION_AUDIT.md) compares both runs.

### How much signal remains under stricter information limits?

We ran an exploratory follow-up using the ten fields listed in the original [feature definitions](results/shared/feature_sets.json). All three logistic fits use the same split, penalty setting (`C=1`) and budget of 824 records. The smaller model excludes contact channel, month, weekday, current-campaign count and five economic indicators whose availability at scoring time needs verification.

| Logistic regression inputs | ROC-AUC | AP | Subscribers in top 824 |
| --- | ---: | ---: | ---: |
| 20 including completed-call duration, diagnostic only | 0.9311 | 0.5866 | 497 |
| 19 excluding duration | 0.7725 | 0.4252 | 383 |
| 10 customer and prior-campaign fields | 0.6818 | 0.3050 | 290 |

The top 824 contained 93 fewer subscribers after we removed the nine fields together. Even under this restriction, the ranking captured 31.25% of observed subscribers with 10% of the records. This [sensitivity analysis](reports/feature_availability.md#what-happens-if-the-bank-cannot-use-the-nine-uncertain-inputs) reuses a previously examined holdout. The [comparison](results/steven/sensitivity/comparison.csv) measures joint predictive dependence on these fields. It cannot establish which ones the bank actually had at scoring time.

### Tree ensembles offer modest gains on the same random holdout

The [primary comparison](results/shared/model_comparison_random.csv) uses the same random test records and excludes duration.

| Model | ROC-AUC | AP | Test error | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Always no | 0.5000 | 0.1126 | 11.26% | 0.00% |
| Logistic regression | 0.7725 | 0.4252 | 10.34% | 21.88% |
| Random Forest | 0.7870 | 0.4469 | 10.15% | 24.35% |
| XGBoost | 0.7868 | 0.4454 | 10.26% | 22.84% |

Both ensembles improve modestly on logistic regression. Their AP scores differ by only 0.0015 on this holdout, too little evidence to declare a winner. Tuning the forest raised training error from 0.50% to 9.19% while improving test AP from 0.379 to 0.447, consistent with reduced overfitting.

### Later records are a harder generalization test

We tested only XGBoost on later records. [ROC-AUC](results/shared/model_comparison_chronological.csv) fell from 0.7868 to 0.6683. At the fixed threshold the model identified 188 of 2,540 subscribers (7.40%). AP rose from 0.4454 to 0.4631, but its random-ranking baseline also rose from 11.26% to 30.83%. Higher AP here does not establish better performance. [Lucas’s analysis](reports/lucas_methods.md) examines the shift within the later period.

### Rankings concentrate historical subscribers under limited budgets

We selected the highest-scoring 10% of the random holdout, rounding up to 824 contacts and breaking ties by row ID. [Lift](reports/targeting_results.md) divides the selected group’s subscription rate by the holdout rate.

| Method | Observed subscribers selected | Precision | Lift over random selection |
| --- | ---: | ---: | ---: |
| Random selection, expected | 92.8 | 11.26% | 1.00× |
| Logistic regression | 383 | 46.48% | 4.13× |
| Random Forest | 410 | 49.76% | 4.42× |
| XGBoost | 407 | 49.39% | 4.38× |

Random Forest captured 44.18% of subscribers. At a 20% budget, it identified 578 subscribers among 1,648 contacts. The [five budgets](results/bobby/targeting/targeting_budget_results.csv) describe historical rankings. They cannot tell us how many additional sales a call would generate.

**Does the same budget work on later records?** We applied the same rule to the two independently tuned XGBoost fits.

| Holdout | Subscribers in top 824 | Share of subscribers found | Lift over random selection |
| --- | ---: | ---: | ---: |
| Random | 407 of 928 | 43.86% | 4.38× |
| Later records | 385 of 2,540 | 15.16% | 1.52× |

The later holdout has nearly three times as many subscribers. Even a perfect ranking could capture at most 824 of 2,540 (32.44%) at this budget. Both the population and the selected settings changed, so this exploratory comparison cannot isolate the effect of time.

The [Linux refit](FINAL_SUBMISSION_AUDIT.md) selected a different tree depth for the chronological model. Its lift still fell from 4.30× on random records to 1.66× on later records.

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

| Question | Existing evidence |
| --- | --- |
| How was LR regularization selected? | [Five-fold grid results](results/steven/logistic_cv_summary.csv); both feature sets select `C=1` by AP, with CV errors 8.82% and 10.00% |
| Why limit forest complexity? | [Untuned/tuned comparison](results/andy/comparison.csv), [36-configuration grid](results/andy/tuning_summary.csv), [Andy's notebook](notebooks/andy_random_forest.ipynb) |
| Did balanced weighting help? | [Paired training folds](results/andy/weighting_cv.csv): mean AP change −0.0016; improvement in two of five folds; unweighted model retained under the prespecified rule |
| How was boosting selected? | [Random grid](results/lucas/random/grid_search.csv), [chronological grid](results/lucas/chronological/grid_search.csv) and [executed notebook](notebooks/lucas_xgboost_temporal.ipynb) |
| What did models learn? | [LR coefficients](results/steven/logistic_coefficients.csv), [grouped RF importance](results/andy/feature_importance.csv), [random XGBoost importance](results/lucas/random/feature_importance.csv), [chronological importance](results/lucas/chronological/feature_importance.csv) |
| Does the duration conclusion depend on selection metric? | [Bobby's ablation](notebooks/bobby_leakage.ipynb), [AP-selected consistency check](results/bobby/team_model_check.csv) and [bootstrap SEs](results/bobby/leakage_bootstrap.csv) |
| Do exact duplicate matches explain LR performance? | [Duplicate check](results/steven/duplicate_sensitivity.csv): excluding four matched test predictions without refitting has negligible metric effects |
| How reliable are contact-history fields? | [Sentinel audit](results/shared/contact_history_audit.csv), [cross-tabs](results/shared/contact_history_crosstab.csv), [data notes](data/README.md) |
| Do targeting findings depend on budget? | [Cumulative gains](results/bobby/targeting/figures/cumulative_gains.png) and [5%, 10%, 20%, 30%, 50% results](results/bobby/targeting/targeting_budget_results.csv) |

## Discussion

**Prediction and interpretation.** In the duration-free logistic model, previous campaign success was associated with 2.09 times the odds of subscription compared with previous failure. More calls in the current campaign predicted lower odds (coefficient −0.140 per standard deviation). Harder-to-convert customers may simply receive more calls. These associations cannot tell the bank whether another call would help.

**Why later records may differ.** Economic variables rank highly in the tree models. They may identify campaign periods as well as saving conditions. Their role in the decline remains unresolved. Forest Gini importance and XGBoost gain use different scales, and neither establishes direction or causality.

**Before deployment.** The [availability audit](reports/feature_availability.md) explains why even the ten retained fields need dated snapshots. Four test records exactly matched training records. Their exclusion barely changed logistic results, but without customer identifiers we cannot rule out repeat customers. One bank and one holdout per design limit generalization. A prospective test would need to compare outcomes under competing calling policies.

## Conclusion

Which information the bank can use mattered more here than which model it chose. On the random holdout, restricting logistic regression to ten inputs reduced the subscriber count in the top 824 by 93. Switching from the 19-input logistic model to Random Forest added 27. Before adopting the ranking, we would verify input timestamps and test the policy at a fixed budget in a new campaign.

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

Inspect `acceptance.json`, `project/README.md` and `project/refit_differences.csv` inside the output directory. The latter lists changed labels and the maximum score difference by model. [GitHub Actions](.github/workflows/verify.yml) checks the published results. [Replication notes](FINAL_SUBMISSION_AUDIT.md) explain platform differences and the [workflow guide](HANDOFF.md) lists individual commands.

## Repository navigation

| Location | Purpose |
| --- | --- |
| [src/](src/) | Shared data, preprocessing, evaluation, validation, member workflows, integration, targeting and reproduction CLI |
| [notebooks/](notebooks/) | Four executed, individually authored analyses |
| [results/shared/](results/shared/) | Provenance, fixed splits, feature definitions, data-quality audits and canonical final comparisons |
| [results/steven/](results/steven/) | Audit, EDA, logistic CV/metrics/predictions, coefficients and figures |
| [results/andy/](results/andy/) | Forest tuning, weighting, model comparisons, predictions and importance |
| [results/lucas/](results/lucas/) | Separate random and chronological boosting results |
| [results/bobby/](results/bobby/) | CV-error-selected leakage experiment, bootstrap and completed targeting outputs |
| [reports/](reports/) | Member reports, feature availability, course connections, targeting and developer API examples |
| [data/](data/) | Official acquisition and cleaning documentation; raw files remain ignored |
| [tests/](tests/) | Data/split contracts, preprocessing, predictions, metrics, integration, targeting and documentation validation |

The individual reports reflect each author’s original analysis. This README brings the results together.
