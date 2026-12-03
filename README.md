# Bank Marketing: Predicting Term Deposit Subscriptions

Emory DATASCI 347 Machine Learning course project, Fall 2026.

This team project investigates whether machine learning can identify likely
term-deposit subscribers using information available before a marketing call.

Completed contributions currently cover Steven Hu's data audit, preprocessing,
EDA, logistic regression and shared experimental framework. Random Forest,
XGBoost, temporal generalization and targeting analyses remain with their
assigned teammates.

## Abstract

This contribution implements the data audit, reusable preprocessing, training EDA,
and paired L2 logistic regression experiments with and without call duration.
It includes real UCI-data results, common split assignments, and test probabilities
for team integration. [The full written analysis](reports/steven_results.md) follows
the professor's required structure and contains the measured findings.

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
the analysis, run `python -m src.steven.run` in a separate copy: it executes the
notebook and regenerates analysis outputs, Markdown and PDF. The loader downloads
the exact official nested UCI variant if missing and rejects a checksum mismatch.
Initial installation and missing-data acquisition require internet access.
See [data acquisition and cleaning](data/README.md). Raw data and virtual environments
are excluded from Git; generated CSVs, figures, and reports document the experiments.

Protocol: stratified 80/20 random split, seed 347; five stratified shuffled training
folds shared across input sets; chronological 80/20 manifest for Lucas. LR uses
L2, lbfgs, max_iter=3000, tol=1e-7, C=[0.01,0.1,1,10,100], selecting by mean CV AP.
All learning of scaling and one-hot categories occurs inside each fitted pipeline.
Threshold is p > 0.5. No class balancing, test tuning, or temporal model was added.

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
majority/LR results and pending Andy/Lucas rows. [Chronological comparisons](results/shared/model_comparison_chronological.csv)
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

This contribution makes Steven's work reproducible and supplies consistent
inputs for the team's remaining analyses. See [teammate usage examples](HANDOFF.md).

Repository layout: `src/` contains reusable logic; `notebooks/` contains the
executed analysis; `data/README.md` documents acquisition; `results/shared/`
contains schema, provenance, contact-history cross-tabs, and partition assignments;
`results/steven/` contains statistical outputs and verification; `reports/`
contains the report and its Markdown source. Raw data, review materials, archives,
credentials, environments, and temporary files are excluded.

## References

- [UCI Bank Marketing, DOI 10.24432/C5K306](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- [Moro, Cortez, and Rita (2014), Decision Support Systems 62, 22-31](https://doi.org/10.1016/j.dss.2014.03.001).
- Xiong (2026), DATASCI 347 Lectures 3, 7, and 9; course project pp. 3-4 and team proposal p. 2.
- [scikit-learn logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
  and [average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html).
