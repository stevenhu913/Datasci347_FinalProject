# Bank Marketing: Predicting Term Deposit Subscriptions

Emory DATASCI 347 Machine Learning course project, Fall 2026.

This team project investigates whether machine learning can identify likely
term-deposit subscribers using information available before a marketing call.

Completed contributions cover Steven Hu's data audit, preprocessing, EDA, logistic regression and shared framework; Andy Wang's Random Forest analysis; Bobby Hu's leakage analysis; and Lucas Huang's XGBoost and temporal evaluation. Contact-budget targeting remains a separate team task.

## Abstract

We use UCI Bank Marketing data to study whether historical call records can
help rank likely term-deposit subscribers. The completed work includes a data
audit, reusable preprocessing, training EDA, paired L2 logistic regression, and
a tuned Random Forest. Both models use the same committed split, with
duration-inclusive runs reserved for retrospective diagnosis. The shared
results include held-out scores for team integration.

## Introduction

Can pre-call information identify likely term-deposit subscribers? Call duration
is known after a call and is reserved for a retrospective diagnostic. Removing
it alone does not certify that all remaining inputs are available before scoring.
Steven owns preprocessing, EDA, and LR; teammates retain their assigned models,
temporal analysis, leakage integration, and targeting evaluation.

Development takes place on feature branches, with reviewed contributions
integrated into `main` as the team completes each part of the project.

## Experimental Setup

Tested with Python 3.13.1. From this project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The final command validates shared contracts and published metrics. To reproduce
Steven’s analysis, run `python -m src.steven.run` in a separate copy: it executes the
notebook and regenerates analysis outputs, Markdown and PDF. The loader downloads
the exact official nested UCI variant if missing and rejects a checksum mismatch.
Initial installation and missing-data acquisition require internet access.
See [data acquisition and cleaning](data/README.md). Raw data and virtual environments
are excluded from Git; generated CSVs, figures, and reports document the experiments.

Protocol: stratified 80/20 random split, seed 347; five stratified shuffled training
folds shared across input sets; chronological 80/20 manifest for Lucas. LR uses
L2, lbfgs, max_iter=3000, tol=1e-7, C=[0.01,0.1,1,10,100], selecting by mean CV AP.
All learning of scaling and one-hot categories occurs inside each fitted pipeline.
Steven’s logistic runs use unweighted training and the fixed rule `p > 0.5`.

The random and chronological protocols overlap in records and must be developed
separately. Random training includes some chronological-test records. Do not use
random-model fits, random CV folds, or choices made from random test results to
develop or tune the chronological experiment. Use forward-chaining validation
inside chronological training and keep its later period held out.

## Shared Experimental Framework and Team Handoff

See [HANDOFF.md](HANDOFF.md) for executable teammate examples, model exports,
availability limits, integration and reproduction instructions. The shared API is:

```python
from src.experiment import load_experiment, load_predictions
from src.config import RESULTS

random = load_experiment('random', 'no_duration')
chronological = load_experiment('chronological', 'no_duration')
assert random['X_train'].shape == (32950, 19)
assert chronological['train_positions'].max() < chronological['test_positions'].min()
predictions = load_predictions(RESULTS / 'logistic_predictions.csv',
                              model_ids=['majority', 'lr_duration', 'lr_precall'])
```

`src/data.py` verifies raw SHA-256 before assigning IDs and loads the immutable
manifest. `src/experiment.py` supplies ordered data/targets/IDs, partitions and CV
positions: committed stratified folds for random experiments, forward-chaining
folds within chronological training for temporal experiments. `src/evaluation.py`
provides shared metrics, sample CV SD and the six-column prediction schema;
`src/validation.py` checks alignment, protocols, folds and exports. These checks
cannot prove the absence of every kind of leakage.

[Canonical feature sets](results/shared/feature_sets.json) are `full` (20 inputs,
retrospective only), `no_duration` (the existing 19-input LR experiment) and
`conservative_precall_candidate` (10 inputs, a proposed sensitivity analysis).
The candidate excludes duration, contact/date/current-contact fields and five
economic indicators; remaining inputs still require pre-call snapshots. It has
not been modeled. The existing LR transformer supports only full/no_duration.
Trees can use appropriate fold-local preprocessing with the same raw features.

[Random comparisons](results/shared/model_comparison_random.csv) contain verified
majority/LR results and model slots for Andy and Lucas. Andy’s completed row is
available in the Random Forest handoff below. [Chronological comparisons](results/shared/model_comparison_chronological.csv)
contain only pending temporal work. Record protocol, feature set, threshold and
hyperparameters alongside each model ID. `export_result`, `result_row` and
`combine_results` validate contributions; unavailable metrics stay blank.
Bobby can validate saved predictions without retraining. Targeting remains
retrospective ranking among contacted customers, not causal lift; the majority's
constant zero score is not an estimated probability.

## Results

See [actual findings, tables and figures](reports/steven_results.md) and
[analysis PDF](reports/Steven_Analysis_Report.pdf). Machine-readable results are in
`results/steven/`; reusable partition and schema artifacts are in `results/shared/`.
The full metrics distinguish training error, five-fold CV error (sample SD), and
held-out error. AP is correctly labeled and is not trapezoidal PR-AUC.

| Model | Test error | ROC-AUC | Average precision | Recall at 0.5 |
| --- | --- | --- | --- | --- |
| Always no | 11.26% | 0.500 | 0.113 | 0.00% |
| LR with duration | 9.13% | 0.931 | 0.587 | 40.41% |
| LR without duration | 10.34% | 0.773 | 0.425 | 21.88% |

Both feature sets selected C=1 by training CV AP. The required five-fold CV
classification errors were 8.82% +/- 0.10 percentage points with duration and
10.00% +/- 0.26 percentage points without duration. These are retrospective
random-split results; the duration-inclusive fit is not a pre-call model.

## Random Forest Analysis

The [Random Forest notebook](notebooks/andy_random_forest.ipynb) compares an untuned
and tuned forest with Steven's published baselines on the same random holdout.
The selected unweighted forest uses 100 trees, depth 8, at least 10 samples per
leaf, and half the encoded columns as split candidates. Its mean training CV
average precision (AP) was 0.482, compared with 0.421 for the untuned forest.
On the holdout it reached 0.447 AP and 0.787 ROC-AUC. Duration-free logistic
regression reached 0.425 AP and 0.773 ROC-AUC. These differences describe one
holdout. The duration-inclusive forest
reached 0.667 AP as a retrospective diagnostic. Duration is available after the
call. The duration-free results still depend on checking what the bank knows at
scoring time.

From the repository root, use the project environment installed from
`requirements.txt` and the data setup above. The benchmark uses only training CV.
Trees train in parallel, and scoring sums their probabilities in a fixed order.
Supply a new output directory for each full run.

```bash
python -m src.andy.random_forest --benchmark
python -m src.andy.random_forest --output-dir tmp/andy-rf
```

The notebook reads the published tables and figures by default. To inspect a
new run, set `DATASCI347_RF_RESULTS=tmp/andy-rf` in the notebook environment.
The [comparison table](results/andy/comparison.csv) includes the baseline, tuned,
and diagnostic rows. For the targeting handoff, use the primary
[held-out scores](results/andy/rf_no_duration_random_no_duration_predictions.csv)
and [result row](results/andy/rf_no_duration_random_no_duration_result.csv).
For integration, replace only the pending `rf_no_duration` row with that result
row, following [HANDOFF.md](HANDOFF.md#bobby--customer-targeting-and-results-integration).
The handoff contains only the selected duration-free forest.

## Leakage Analysis: How Much Does Call Duration Inflate Performance?

`duration` (the length of the last call) is recorded only after a call ends, when
the outcome is already known, so a model that uses it cannot decide whom to call.
The [leakage notebook](notebooks/bobby_leakage.ipynb) measures how much it inflates
performance by feature ablation: each model family is fitted with `duration`
included and excluded and scored on the shared random test set of 8,238 contacts.
"Duration excluded" is not the same as verified pre-call: other inputs still need
the availability audit described in the Discussion.

This analysis uses lecture methods only. Hyperparameters are chosen by minimum
5-fold training CV classification error (Lecture 7), separately for each model and
feature set, over Steven's grid of C values and Andy's 36-setting forest grid.
This differs from the teammates' published models above, which were selected by
CV average precision; their saved CV folds also record classification error, so
only the never-tuned duration-included forest needed a new grid. Evaluation uses
test classification error and the always-"no" baseline (Lecture 3), confusion
tables (Lectures 6 and 12), bootstrap standard errors with the `boot_SE` recipe and
1,000 resamples of the test rows (Lecture 8), and out-of-bag (OOB) error and Gini
variable importance (Lectures 13 and 14).

| Model family | Measure (course source) | Duration excluded | Duration included | Change (bootstrap SE) |
| --- | --- | --- | --- | --- |
| Logistic regression | Selected C (L7) | 0.01 | 10 | |
| Logistic regression | Training 5-fold CV error (L7) | 9.90% | 8.81% | -1.09 pts |
| Logistic regression | Test classification error (L3) | 10.25% | 9.20% | -1.04 pts (0.23) |
| Logistic regression | Subscribers caught, of 928 (L6) | 186 | 375 | +189 |
| Logistic regression | False positives (L6) | 102 | 205 | +103 |
| Random forest | Training 5-fold CV error (L7) | 9.77% | 8.29% | -1.47 pts |
| Random forest | Out-of-bag error (L13) | 9.80% | 8.34% | -1.47 pts |
| Random forest | Test classification error (L3) | 10.11% | 8.40% | -1.71 pts (0.27) |
| Random forest | Subscribers caught, of 928 (L12) | 226 | 497 | +271 |
| Random forest | False positives (L12) | 131 | 261 | +130 |

The always-"no" classifier has a test error of 11.26%. The selected forests both use
`max_features=0.5` and `max_depth=8`, with 100 trees and minimum leaf size 10
without duration and 300 trees and leaf size 1 with it
([selection table](results/bobby/cv_error_selection.csv)).

![Test classification error with duration included and excluded](results/bobby/figures/leakage_inflation.png)

Main findings:

- **Including `duration` lowers test error for both models**, by 1.04 percentage
  points for logistic regression and 1.71 for the random forest, about 4.6 and 6.3
  bootstrap standard errors. These SEs resample the test rows with the fitted
  models held fixed, so they show the drops are unlikely to be test-sample noise;
  they do not include variability from refitting on a different training set.
- **Most of each model's gain over always-"no" depends on `duration`.** With duration
  included, test error is 2.06 (logistic regression) and 2.86 (random forest)
  points below the baseline; with it excluded, only 1.02 and 1.15. That is, 51% and
  60% of the improvement is lost when duration is removed.
- **Error rate and the confusion table should be read together.** With duration, the
  forest catches 497 of 928 subscribers instead of 226, but its false positives
  also rise from 131 to 261; logistic regression shows the same pattern. Because
  89% of contacts never subscribe, both changes move the error rate only slightly.
- **Training CV and OOB error also improve when `duration` is included** (by 1.09
  points for logistic regression CV, and 1.47 for both random forest CV and OOB,
  versus 1.04 and 1.71 on the test set). These methods estimate performance for
  whatever inputs they are given. Because `duration` is present in every training
  and validation row, they favor the duration-included model and give no
  indication that the variable is unavailable when the call decision is made.
  Leakage has to be checked by asking when each variable is recorded.
- **In this comparison, the random forest gained more than logistic regression,**
  by 0.67 percentage points (SE 0.23). One plausible reason is that trees can split
  on `duration` repeatedly and combine it with other variables, while logistic
  regression uses one linear term; a comparison of two models does not establish a
  general rule.
- **The duration-included forest relies heavily on `duration`.** It has the largest
  Lecture 13 Gini importance, 44% of the total, twice the next variable
  ([figure](results/bobby/figures/variable_importance_duration.png)). Gini
  importance can favor continuous variables with many possible split points, so
  this ranking is descriptive.
- **The conclusion does not depend on the selection rule.** For the teammates'
  published models (selected by CV average precision), including duration lowers
  test error by 1.21 points for logistic regression and 1.91 for the random forest
  ([consistency check](results/bobby/team_model_check.csv)).

Recommendation: report duration-excluded results for the leakage comparison.
Further feature-availability checks are needed before using any of these models for
real pre-call targeting; removing duration is necessary but may not be sufficient.

Reproducibility: logistic regressions are fitted with Steven's pipeline (refitting
his C = 1 models here reproduces his saved probabilities within 0.0001 and his 0/1
predictions exactly) and forests with Andy's specification plus `oob_score=True`,
which computes OOB error after fitting and does not change the trees. Forest and
`lbfgs` results can differ slightly between computers because of floating-point
arithmetic, which is why the duration-excluded forest's test error here (10.11%)
differs slightly from Andy's published 10.15% for the same setting. The forest grid
is saved in [`rf_included_cv_error_grid.csv`](results/bobby/rf_included_cv_error_grid.csv)
and reused; pass `--retune` to rerun it (about 5 minutes). The
[integrated comparison](results/bobby/model_comparison_random_integrated.csv)
combines the teammates' completed random-split results through the team's
validator; the shared templates in `results/shared/` are left unchanged so export
adapters keep working. Reproduce from the repository root with the data setup above:

```bash
python -m src.bobby.leakage
python -m unittest tests.test_bobby -v
```

Outputs are the [leakage table](results/bobby/leakage_table.csv),
[confusion tables](results/bobby/confusion_tables.csv),
[bootstrap standard errors](results/bobby/leakage_bootstrap.csv),
[variable importance](results/bobby/variable_importance.csv), and the four models'
[test predictions](results/bobby/lecture_model_predictions.csv), all on the random split.

## XGBoost and Temporal Generalization

Lucas's XGBoost analysis uses the same duration-excluded features and committed random test split as the team's logistic regression and random forest benchmarks, plus a separately tuned chronological experiment that trains on earlier records and tests on later records. Hyperparameters are selected using five-fold stratified CV for the random protocol and forward-chaining CV for the chronological protocol, with **average precision** as the selection metric. The model code is in `src/lucas/xgboost_temporal.py`, the executed notebook is in `notebooks/lucas_xgboost_temporal.ipynb`, and the full [methods, results, limitations, and figures](reports/lucas_methods.md) are documented separately.

| Duration-excluded model / protocol | Test ROC-AUC | Test average precision | Recall at p > 0.5 |
|---|---:|---:|---:|
| Logistic regression, random split | 0.773 | 0.425 | 21.88% |
| Random forest, random split | 0.787 | 0.447 | — |
| XGBoost, random split | **0.7868** | **0.4454** | **22.84%** |
| XGBoost, chronological split | **0.6683** | **0.4631** | **7.40%** |

XGBoost performed about as well as random forest on the random holdout. Its ROC-AUC was substantially lower on later records, where the subscription rate rose from **6.37%** in chronological training to **30.83%** in testing. The chronological AP cannot be compared directly with random AP without acknowledging these very different class prevalences. Only call duration was excluded; the remaining predictors have **not** been certified fully available before calling customers. The chronological test consists of later ordered records, not verified separate campaigns.

To reproduce the analysis from the project root, install XGBoost in addition to the shared requirements, then run `python -m src.lucas.xgboost_temporal --protocol both --output-dir results/lucas_reproduction` (a new output directory avoids overwriting published results). Published machine-readable outputs and figures are in `results/lucas/`.


## Discussion

Figure 2 now defines recorded prior history as `previous>0`. The full-file audit
found 4,110 records with `pdays=999`, positive previous contacts, and a failure
outcome; the source's sentinel wording is therefore not universally consistent
with these fields. The model flag is neutrally named `pdays_sentinel_999`.
See [the cross-tabulation and correction](data/README.md#prior-contact-discrepancy-and-correction).

Contact plans, current contact counts, and release dates of economic indicators
need an as-of availability audit. Random splitting mixes economic regimes;
Lucas's chronological protocol addresses a different generalization question.
Unknown categories, numerical extremes, and 12 excess identical records are
retained and documented. No customer ID is available for repeated-client grouping.
Coefficients are conditional predictive associations, not causal effects.

Four random-test records exactly match training records across all original fields
and target. Excluding their saved predictions, without refitting, changes ROC-AUC
by at most 0.0000112 and AP by at most 0.0000727; recall and F1 are unchanged.
The effect is negligible relative to the duration comparison. Primary results retain all
records. See [duplicate sensitivity results](results/steven/duplicate_sensitivity.csv).

## Conclusion

The tuned duration-free Random Forest and XGBoost performed similarly on the shared random holdout, both achieving slightly higher average precision than logistic regression. Including call duration improved apparent performance for logistic regression and Random Forest, illustrating the importance of feature availability. XGBoost also showed weaker discrimination on later observations, with ROC-AUC decreasing from 0.7868 on the random split to 0.6683 on the chronological split. These results highlight the importance of preventing data leakage and considering temporal generalization when applying machine learning to historical marketing data. Contact-budget targeting remains a separate team contribution. See the [team handoff](HANDOFF.md).

Repository layout: `src/` contains shared code and model modules, and
`notebooks/` contains the executed analyses. [Data setup](data/README.md)
documents acquisition. `results/shared/` contains provenance, feature
definitions, and split assignments. `results/steven/` holds Steven’s results
and verification, and `results/andy/` holds Random Forest metrics, figures,
and held-out scores. `results/bobby/` contains leakage analysis outputs, and `results/lucas/` contains XGBoost metrics, figures, and prediction files. `reports/` contains Steven's written analysis and Lucas's XGBoost report.

## References

- [UCI Bank Marketing, DOI 10.24432/C5K306](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- [Moro, Cortez, and Rita (2014), Decision Support Systems 62, 22-31](https://doi.org/10.1016/j.dss.2014.03.001).
- [Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.](https://doi.org/10.1023/A:1010933404324)
- Xiong (2026), DATASCI 347 Lectures 3, 7, and 9; course project pp. 3-4 and team proposal p. 2.
- [scikit-learn logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
  and [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html).
