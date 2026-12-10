# Who should the bank call next?

**Predicting term-deposit subscriptions under realistic information constraints**

Emory DATASCI 347, Fall 2026

| Team member | Contribution |
| --- | --- |
| Steven Hu | Data audit, preprocessing, EDA, logistic regression and shared experimental framework |
| Andy Wang | Random Forest, hyperparameter tuning, class weighting, overfitting and feature importance |
| Lucas Huang | XGBoost and chronological generalization |
| Bobby Hu | Information leakage, bootstrap evaluation, results integration and contact-budget targeting |

**Start here:** [reproduction guide](#reproduction-guide), [repository navigation](#repository-navigation), [completed experiment handoff](HANDOFF.md), and [final acceptance audit](FINAL_SUBMISSION_AUDIT.md).

## Abstract

Banks have limited telephone-marketing resources and want to identify likely term-deposit subscribers. We study 41,188 UCI Bank Marketing records using logistic regression, Random Forest and XGBoost. The models share fixed partitions and training-fold preprocessing. Duration-free tree ensembles modestly improve random-holdout ranking over logistic regression, but XGBoost provides no clear improvement over Random Forest. Including completed-call duration substantially inflates apparent pre-call performance. Independently tuned chronological XGBoost has lower ROC-AUC on later records despite higher average precision, which is affected by the changed subscription rate. Ranking saved duration-free predictions also concentrates observed subscribers within fixed historical contact budgets. These are retrospective findings from one bank. Remaining predictor availability, customer independence and prospective performance require verification.

## Introduction

Our intended decision is whom to call before a campaign contact takes place. Only 4,640 of 41,188 records are positive, so an always-negative classifier achieves approximately 89% accuracy while identifying no subscribers. We therefore evaluate ranking, minority-class detection and contact budgets alongside classification error. Actual call duration is known only after the conversation and cannot support the intended pre-call decision.

We ask:

1. Do flexible tree ensembles improve on an interpretable logistic baseline under matched evaluation?
2. How much does unavailable duration inflate performance, and does the conclusion depend on the model-selection metric?
3. Does ranking remain useful on later records and when only a fraction of historical contacts can be selected?

Logistic regression provides a regularized linear baseline with conditional coefficient interpretations. Random Forest can capture nonlinear relationships and interactions through independently fitted bootstrap trees; XGBoost tests whether sequential, regularized tree fitting adds useful ranking performance. The mix of numerical and categorical bank records suits these tabular methods. Shared test records and training-only model selection make their comparison meaningful; additional complexity is useful only if held-out performance improves.

Moro, Cortez and Rita (2014) already studied bank telemarketing prediction, targeting and rolling-window evaluation. UCI also warns about duration. We do not introduce a new algorithm or claim superiority over studies with different data and protocols. Our extensions bring information availability, sentinel-quality checks, selection-metric comparisons, chronological validation and fixed-budget targeting into one reproducible project. The [course connections](reports/course_connections.md) explain how the methods address these questions.

## Experimental Setup

**Data.** We use `bank-additional-full.csv`, with 20 original predictors and the binary subscription outcome. UCI describes records ordered from May 2008 to November 2010. There are 4,640 positive and 36,548 negative outcomes. Complete timestamps and unique customer identifiers are unavailable. Financial variables describe credit default and loans; this variant has no account-balance or income predictor. [Acquisition notes](data/README.md) identify the exact nested official file and verified SHA-256.

**Partitions.** The committed [manifest](results/shared/split_manifest.csv) fixes seed-347 stratified random training/test assignments of 32,950/8,238 records, with 928 test subscribers. Random tuning uses five shared stratified folds. Chronological evaluation independently trains on the earliest 32,950 source records and tests on the last 8,238, using five expanding forward-chaining folds within its training partition. Source order is preserved without inventing dates or campaign boundaries. Random training contains some chronological-test observations, so fits, preprocessing and tuning decisions cannot transfer between protocols.

**Preprocessing.** Each fold fits its own numerical standardization and one-hot encoding. The alphabetically first training category is omitted; literal `unknown` categories remain, and unseen categories encode to zero indicators. The [LR settings](results/steven/model_parameters.json) record reference categories. We retain all records, including numerical extremes and 12 excess exact duplicates. A full-file audit finds 4,110 records with `pdays=999` despite recorded previous contacts. We represent recorded days and the sentinel separately; the sentinel flag does not mean confirmed absence of previous contact. These transformations produce 54 inputs with duration and 53 without it.

**Models and training selection.** The primary models maximize mean training-validation **average precision (AP)**. The [feature-availability audit](reports/feature_availability.md) explains why duration exclusion alone does not establish deployment readiness.

| Method | Training search | Selected settings |
| --- | --- | --- |
| L2 logistic regression | `C` = 0.01, 0.1, 1, 10, 100; smaller `C` means stronger shrinkage | `C=1` for both duration feature sets; `lbfgs`, tolerance 1e-7, at most 3,000 iterations |
| Random Forest | 36 combinations: 100/300 trees; depth 8/16/unrestricted; leaf size 1/5/10; square root/50% of encoded features | 100 trees, depth 8, leaf size 10, 50% features, unweighted |
| XGBoost | Four prespecified configurations, evaluated separately for each protocol | Random: 150 trees, depth 4, learning rate 0.05, child weight 5. Chronological: 150 trees, depth 2, learning rate 0.05, child weight 2 |

The complete [XGBoost grid](src/lucas/xgboost_temporal.py) also fixes row/column subsampling at 0.85, L2 tree regularization at 1 and seed 347. Bobby's leakage experiment instead minimizes mean five-fold **classification error**, selecting settings separately for each feature set. It is reported separately from the AP-selected primary models.

**Evaluation.** Positive labels use the fixed rule `p > 0.5`; a score exactly equal to 0.5 is negative. Error is the fraction misclassified; accuracy is one minus error. Precision measures subscribers among predicted positives, recall measures identified subscribers among actual subscribers, and F1 is their harmonic mean. ROC-AUC evaluates discrimination across thresholds. AP is recall-increment-weighted precision, not fixed-threshold precision or trapezoidal PR-AUC. Confusion counts accompany the [canonical comparisons](results/shared/model_comparison_random.csv). No threshold is chosen using test outcomes.

**Environment.** Original contributors captured different Python 3.13 patch versions with scikit-learn 1.7.2, NumPy 2.3.5 and pandas 2.2.3. [Requirements](requirements.txt) pin the libraries, including XGBoost 3.4.1 and matplotlib 3.10.7. Lucas's original installed version was not separately captured. The [acceptance audit](FINAL_SUBMISSION_AUDIT.md) records the environment, execution times and outcomes of the final clean-environment checks rather than assuming all original machines were identical.

## Results

### Unavailable duration makes performance look better

The AP-selected LR comparison changes ROC-AUC from 0.931 with duration to 0.773 without it, and AP from 0.587 to 0.425. Accuracy falls by only 1.21 percentage points, while recall falls by 18.53 points. Class imbalance therefore conceals substantial changes in ranking and subscriber detection. The [duration diagnostic table](results/shared/model_comparison_duration_diagnostics.csv) separates duration-inclusive results from the primary comparison.

Bobby's **CV-error-selected** ablation gives the following different, valid comparison:

| Model family | Error without duration | Error with duration | Error reduction | Paired bootstrap SE |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 10.25% | 9.20% | 1.04 percentage points | 0.23 percentage points |
| Random Forest | 10.11% | 8.40% | 1.71 percentage points | 0.27 percentage points |

The [bootstrap results](results/bobby/leakage_bootstrap.csv) use 1,000 paired test-row resamples with fitted models held fixed. These SEs quantify conditional test-sample variability, excluding refitting and model-selection uncertainty. They are not confidence intervals. Retuning can change other fitted settings as well as duration inclusion. Approximately 51% and 60% of the improvements over always predicting no disappear when duration is excluded. CV and out-of-bag evaluation cannot determine whether a supplied input exists at prediction time.

**Reproduction check.** The final clean-environment run reproduced all primary prediction files exactly. Bobby’s independently retuned forests differed: the duration-inclusive leaf setting changed, and the RF error reduction was 1.99 rather than 1.71 points. The table above preserves the original presented experiment. The [acceptance audit](FINAL_SUBMISSION_AUDIT.md) reports both runs and the remaining exact-replication limitation.

### Tree ensembles offer modest gains on the same random holdout

All trained models below exclude duration and use identical test records. The [canonical random table](results/shared/model_comparison_random.csv) is the authoritative final comparison; contributor files retain the original experiments and provenance.

| Model | ROC-AUC | AP | Test error | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Always no | 0.5000 | 0.1126 | 11.26% | 0.00% |
| Logistic regression | 0.7725 | 0.4252 | 10.34% | 21.88% |
| Random Forest | 0.7870 | 0.4469 | 10.15% | 24.35% |
| XGBoost | 0.7868 | 0.4454 | 10.26% | 22.84% |

Tree ensembles improve ranking modestly over LR. RF and XGBoost are very similar; these differences from one holdout do not establish statistical superiority. RF's improved training fit is not the explanation: tuning raises its training error from 0.50% to 9.19% while improving test AP from 0.379 to 0.447.

### Later records are a harder generalization test

Only XGBoost has completed chronological evaluation. Its independently tuned [chronological result](results/shared/model_comparison_chronological.csv) has ROC-AUC 0.6683 versus 0.7868 randomly. Subscription prevalence changes from 6.37% in chronological training to 30.83% in testing. Recall is 7.40%: 188 of 2,540 subscribers are identified at 0.5. AP rises numerically from 0.4454 to 0.4631, but AP depends on prevalence, so that increase does not demonstrate better generalization. Different populations and selected settings prevent attributing the whole gap to time alone. [Lucas's report](reports/lucas_methods.md) provides the full metric comparison and later-record analysis.

### Rankings concentrate historical subscribers under limited budgets

The [targeting analysis](reports/targeting_results.md) ranks existing duration-free scores with a fixed, outcome-independent row-ID tie-break. At the 10% budget, all methods select 824 of the same 8,238 test records:

| Method | Observed subscribers selected | Precision | Lift over random selection |
| --- | ---: | ---: | ---: |
| Random selection, expected | 92.8 | 11.26% | 1.00× |
| Logistic regression | 383 | 46.48% | 4.13× |
| Random Forest | 410 | 49.76% | 4.42× |
| XGBoost | 407 | 49.39% | 4.38× |

RF captures 44.18% of observed subscribers at this budget. At 20%, it selects 578 subscribers among 1,648 records. [All five predetermined budgets](results/bobby/targeting/targeting_budget_results.csv) use `ceil(budget × n)` and report contact count, subscriber capture, precision, expected random capture and lift. This is retrospective enrichment among historically contacted records, not causal marketing lift, extra subscriptions, profitability or outcomes among previously uncontacted customers.

![Observed subscribers selected at the 10% historical contact budget](results/bobby/targeting/figures/targeting_10_percent.png)

## Supplementary Results

| Question | Existing evidence |
| --- | --- |
| How was LR regularization selected? | [Five-fold grid results](results/steven/logistic_cv_summary.csv); both feature sets select `C=1` by AP, with CV errors 8.82% and 10.00% |
| Why limit forest complexity? | [Untuned/tuned comparison](results/andy/comparison.csv), [36-configuration grid](results/andy/tuning_summary.csv), [Andy's notebook](notebooks/andy_random_forest.ipynb) |
| Did balanced weighting help? | [Paired training folds](results/andy/weighting_cv.csv): mean AP change −0.0016; improvement in two of five folds; unweighted model retained under the prespecified rule |
| How was boosting selected? | [Random grid](results/lucas/random/grid_search.csv), [chronological grid](results/lucas/chronological/grid_search.csv) and [executed notebook](notebooks/lucas_xgboost_temporal.ipynb) |
| What did models learn? | [LR coefficients](results/steven/logistic_coefficients.csv), [grouped RF importance](results/andy/feature_importance.csv), [random XGBoost importance](results/lucas/random/feature_importance.csv), [chronological importance](results/lucas/chronological/feature_importance.csv) |
| Does the duration conclusion depend on selection metric? | [Bobby's ablation](notebooks/bobby_leakage.ipynb), [AP-selected consistency check](results/bobby/team_model_check.csv) and [bootstrap SEs](results/bobby/leakage_bootstrap.csv) |
| Do exact duplicate matches explain LR performance? | [Existing sensitivity analysis](results/steven/duplicate_sensitivity.csv): excluding four matched test predictions without refitting has negligible metric effects |
| How reliable are contact-history fields? | [Sentinel audit](results/shared/contact_history_audit.csv), [cross-tabs](results/shared/contact_history_crosstab.csv), [data notes](data/README.md) |
| Do targeting findings depend on budget? | [Cumulative gains](results/bobby/targeting/figures/cumulative_gains.png) and [5%, 10%, 20%, 30%, 50% results](results/bobby/targeting/targeting_budget_results.csv) |

## Discussion

**What the predictors suggest.** Previous campaign success has a duration-free LR coefficient of +0.737 and conditional odds ratio 2.09 relative to previous failure. Recorded current-campaign contact count has coefficient −0.140 per training standard deviation. Training EDA also shows lower subscription rates at higher recorded contact counts. Previous engagement may reflect continued interest; repeated calls may reflect fatigue or customers who were already harder to convert. These explanations are hypotheses, and an odds ratio is not a probability ratio or a causal effect.

Economic indicators and engagement history receive prominent fitted importance in the tree models. Correlated economic inputs may capture saving conditions or historical campaign periods. We did not test whether economic features caused the chronological AUC decline. RF reports grouped Gini importance, whereas XGBoost exports normalized average split gain for encoded features. Neither has a direction or causal meaning, and their numerical magnitudes cannot be compared directly with each other or with LR coefficients. Correlation, split opportunities and encoding affect these summaries.

**What prevents a deployment claim.** Removing duration leaves planned contact/date fields, the current contact count and economic release dates requiring as-of verification. The [20-predictor audit](reports/feature_availability.md) documents each concern. The ten-input `conservative_precall_candidate` is an untrained feature proposal, not an evaluated or certified-safe model. Unknown labels may describe the recording process rather than the unobserved customer characteristic.

Historical data from one bank and the lack of unique customer IDs limit transportability and prevent confirming customer-level independence. Four random-test records exactly match training records; the small saved-prediction sensitivity effect does not resolve repeated-customer leakage. Source ordering lacks exact timestamps. No causal or prospective experiment, separate probability-calibration study, or subgroup uncertainty study establishes intervention benefits. One held-out partition per protocol and conditional bootstrap SEs do not cover model-selection or future-distribution uncertainty.

## Conclusion

Duration-free models can rank observed subscribers above a constant-score baseline, and tuned tree ensembles give modest improvements over logistic regression on matched random records. XGBoost does not clearly improve on RF. Duration-inclusive results answer a retrospective question and overstate performance for deciding whom to call. Independently tuned chronological XGBoost discriminates less well on later records. Fixed-budget ranking concentrates historical subscribers, but future decisions still need valid pre-call snapshots and prospective evaluation. The practical lesson is to match the information, validation protocol and metric to the bank's intended decision.

## References

1. Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306).
2. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. [doi:10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001).
3. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
5. scikit-learn 1.7 documentation: [logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html), [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html), [Random Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
6. XGBoost documentation: [feature-importance definitions](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.get_score). The pinned tree wrapper defaults to normalized average gain when `importance_type` is unset.
7. Emory DATASCI 347 (Fall 2026), course materials and [official project guidelines](https://docs.google.com/document/d/1DwONQ-F60IPUglpuqEIstMyX9YBNX1BJjLjb10ClsWk/edit). [Course-method mapping](reports/course_connections.md).

## Reproduction guide

Use Python 3.13. Initial dependency installation and official data acquisition require internet access. Run from a fresh clone:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.reproduce verify --output-dir work/verification
```

Quick verification recomputes metrics from committed predictions, checks canonical comparisons and targeting outputs, verifies the official raw checksum and manifest/CV contracts, and runs the automated tests. The first invocation may download the ignored official data. It does not retrain models. To run the test suite independently or reproduce every experiment separately from published artifacts:

```bash
python -m unittest discover -s tests -v
python -m src.reproduce full --output-root work/full-reproduction --jobs 4
```

Use a new, empty output root. Full reproduction acquires and checksum-verifies the official dataset, copies the project into an isolated `project/` directory, executes Steven's notebook workflow, reruns Andy/Lucas/Bobby through their supported source workflows, and regenerates integration and targeting. The other three display notebooks retain their original executed outputs; this command does not claim to re-execute them. Logs, per-step timing and environment details are recorded under the output root. An optional `--raw-data /path/to/bank-additional-full.csv` supplies an existing official-checksum-validated CSV. Never change the checksum to accept modified data.

The member commands and output contracts are documented in [HANDOFF.md](HANDOFF.md). Original member CLIs may write into the current checkout; the project-level full command isolates those writes. Model fitting can take several minutes and floating-point/platform differences may slightly affect probabilities or threshold ties. The [final acceptance audit](FINAL_SUBMISSION_AUDIT.md) distinguishes saved-artifact verification from experiments actually rerun, with actual test counts and execution times. Full reproduction status is determined by that audit, not by the presence of a command example. The [GitHub Actions workflow](.github/workflows/verify.yml) runs automated verification without expensive model retraining.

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

Member reports preserve their original scope and authorship. References to future teammate work within an original report are historical context; the canonical tables and this README describe the completed team submission.
