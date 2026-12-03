# Bank Marketing: Predicting Term Deposit Subscriptions

Emory DATASCI 347 Machine Learning course project, Fall 2026.

This team project investigates whether machine learning can identify likely
term-deposit subscribers using information available before a marketing call.

Completed contributions cover Steven Hu's data audit, preprocessing, EDA,
logistic regression and shared framework, and Andy Wang's Random Forest
analysis. XGBoost, temporal generalization and targeting remain separate team tasks.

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

The tuned duration-free Random Forest had higher average precision than
duration-free logistic regression on the shared random holdout. Including call
duration improved apparent performance for both models, illustrating the
importance of when a feature becomes available. These results describe
historical contacted records. XGBoost, temporal evaluation, and contact-budget
analysis are separate team contributions. See the [team handoff](HANDOFF.md).

Repository layout: `src/` contains shared code and model modules, and
`notebooks/` contains the executed analyses. [Data setup](data/README.md)
documents acquisition. `results/shared/` contains provenance, feature
definitions, and split assignments. `results/steven/` holds Steven’s results
and verification, and `results/andy/` holds Random Forest metrics, figures,
and held-out scores. `reports/` contains Steven’s written analysis.

## References

- [UCI Bank Marketing, DOI 10.24432/C5K306](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- [Moro, Cortez, and Rita (2014), Decision Support Systems 62, 22-31](https://doi.org/10.1016/j.dss.2014.03.001).
- [Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.](https://doi.org/10.1023/A:1010933404324)
- Xiong (2026), DATASCI 347 Lectures 3, 7, and 9; course project pp. 3-4 and team proposal p. 2.
- [scikit-learn logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
  and [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html).
