# Shared Experimental Framework and Team Handoff

Steven owns preprocessing, training EDA and paired logistic regression. Andy owns
Random Forest; Lucas owns XGBoost and temporal generalization; Bobby owns targeting
and integration. The examples below run from the repository root. They load data
and define export adapters; they do not fit teammates' models.

## Shared Experimental Framework and Team Handoff

### Setup and reproduction

Use Python 3.13 (analysis originally tested on 3.13.1):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`load_data()` downloads `bank-additional-full.csv` from the official nested
[UCI archive](https://archive.ics.uci.edu/dataset/222/bank+marketing) only if missing.
Before parsing or assigning IDs it checks the bytes against
[committed provenance](results/shared/data_provenance.json):
`74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.
A mismatch raises `ValueError`; use the correct original CSV, never update the
checksum to accept edited/reordered data. Raw inputs and environments are ignored.
Network access is needed for installation and initial acquisition.

```python
from src.data import load_data, load_manifest, cv_indices
from src.validation import validate_raw_data
from src.config import RAW

df = load_data()  # 41,188 rows, 4,640 positives; original values, y encoded 0/1
checksum = validate_raw_data(RAW)
manifest = load_manifest(df)
train_positions, random_folds = cv_indices(manifest)
assert len(train_positions) == 32950
assert len(random_folds) == 5
```

`row_id` is the string `bank_` plus five-digit source row number, not customer
identity. Normalized column names map dots to underscores. `y` and `row_id` are
never predictors. The committed [manifest](results/shared/split_manifest.csv) is
the source of truth; [its checksum](results/shared/split_manifest.sha256) guards
accidental changes. `make_manifest(df)` remains available but now loads these
assignments. The legacy `save_shared` validates rather than overwriting them.
Random test rows have `random_cv_fold=-1`; training folds are 0–4.

To reproduce Steven's complete original analysis, run `python -m src.steven.run`
in a separate working copy after installing dependencies. This executes the
notebook and regenerates CSVs, seven figures, Markdown and PDF. It preserves the
manifest/provenance, but overwrites analysis artifacts in that copy. Compare its
statistics to the published outputs before replacing any reviewed artifact.
The notebook is [here](notebooks/steven_analysis.ipynb); the detailed report is
[here](reports/steven_results.md) and the [PDF](reports/Steven_Analysis_Report.pdf).

## Features and availability

[feature_sets.json](results/shared/feature_sets.json) lists ordered raw predictors:

| Identifier | Inputs | Interpretation |
| --- | --- | --- |
| `full` | All 20 | Retrospective diagnostic; includes post-call duration |
| `no_duration` | Existing 19 | Exact existing LR input set; availability unverified |
| `conservative_precall_candidate` | 10 | Proposed sensitivity analysis, not established deployment-safe |

The candidate excludes duration, contact, month, day_of_week, campaign and all
five economic indicators (emp_var_rate, cons_price_idx, cons_conf_idx, euribor3m,
nr_employed). Its remaining customer and historical campaign variables still
require valid pre-call snapshots. No candidate-feature model has been fitted.
Duration measures the completed call and leaks post-call information into a
pre-call prediction. Removing duration alone cannot establish deployment readiness:
contact plans, current-contact counts, economic release dates/revisions and
customer snapshots still need as-of verification. Reuse the
[data dictionary and availability audit](results/shared/data_dictionary.csv) and
[data notes](data/README.md).

Fit preprocessing independently inside each training fold, then refit on the
chosen protocol's entire training partition. Otherwise learned scaling, imputation
or category definitions can expose validation observations. The existing
`make_preprocessor(include_duration=False)` supports `no_duration`, and `True`
supports `full`; it does **not** support the reduced candidate. For the candidate,
teammates must supply an appropriate transformer before modeling. Trees may use
appropriate encoding without LR standardization, while preserving declared raw
features, sentinel semantics and fold-local fitting.

## Andy — Random Forest

```python
from src.experiment import load_experiment, export_result
from src.preprocessing import make_preprocessor

andy = load_experiment('random', 'no_duration')
X_train, y_train = andy['X_train'], andy['y_train']
X_test, y_test = andy['X_test'], andy['y_test']
folds = andy['cv']  # positions relative to X_train.iloc, never the full data frame
for fit, valid in folds:
    X_fit, X_valid = X_train.iloc[fit], X_train.iloc[valid]
    y_fit, y_valid = y_train.iloc[fit], y_train.iloc[valid]
    assert len(X_fit) + len(X_valid) == 32950
# Available if appropriate: put a fresh make_preprocessor(False) inside a pipeline.
# Andy supplies his estimator and training-only hyperparameter search.

def export_andy(fitted_pipeline, selected_cv_metrics, selected_parameters, output_dir):
    return export_result(
        andy, fitted_pipeline, selected_cv_metrics,
        model_id='rf_no_duration', model_name='Random Forest',
        selected_hyperparameters=selected_parameters, output_directory=output_dir)
```

`selected_cv_metrics` has exactly one row per fold of the selected configuration:
`fold`, `classification_error`, `average_precision` (additional fields allowed).
Compute each row with `evaluate(y_valid, probabilities)` below. Do not pass all
hyperparameter trials together. The fitted pipeline passed to the adapter must
be freshly fitted using only this random training partition.

## Lucas — XGBoost and Temporal Generalization

```python
from src.experiment import load_experiment, export_result

ahead = load_experiment('chronological', 'no_duration', n_splits=5)
assert ahead['train_positions'].max() < ahead['test_positions'].min()
for fit, valid in ahead['cv']:
    assert fit.max() < valid.min()  # expanding training window, later validation
    X_fit = ahead['X_train'].iloc[fit]
    y_fit = ahead['y_train'].iloc[fit]
    X_valid = ahead['X_train'].iloc[valid]
    y_valid = ahead['y_train'].iloc[valid]
# Lucas supplies fresh per-fold preprocessing/model fits and training-only tuning.

def export_lucas(fitted_pipeline, selected_cv_metrics, selected_parameters, output_dir):
    return export_result(
        ahead, fitted_pipeline, selected_cv_metrics,
        model_id='xgb_no_duration', model_name='XGBoost temporal generalization',
        selected_hyperparameters=selected_parameters, output_directory=output_dir)
```

The earlier 32,950 rows train (6.37% positive); the later 8,238 rows test (30.83%).
Keep source order; no exact dates are inferred. Forward-chaining CV is restricted
to chronological training. Instantiate fresh transforms/models for every fold and
final fit. Do not transfer random-trained models, fitted preprocessing, random CV
folds or decisions informed by random test results into chronological development.
Random training includes later chronological-test observations. The two protocols
overlap in records and answer different questions. To run a separate random XGBoost
experiment, Lucas can use Andy's random-loading pattern and `result_row`; its
results belong only in the random table. No XGBoost/temporal model is implemented here.

## Common evaluation and exports

```python
from src.evaluation import evaluate, summarize_cv, prediction_frame
from src.validation import validate_predictions

# Small metric-contract example, not a fitted experiment or test-threshold search.
metrics = evaluate([0, 1, 0, 1], [0.1, 0.5, 0.8, 0.9])
assert metrics['classification_error'] == 0.5
assert [[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]] == [[1, 1], [1, 1]]
```

`evaluate` returns classification error, accuracy, balanced accuracy, precision,
recall, F1, ROC-AUC, AP and tn/fp/fn/tp. The confusion matrix rows are actual labels
and columns predicted labels, both ordered 0,1. Positive means `p > threshold`,
with default 0.5 (exactly 0.5 is negative). Declare any alternate threshold chosen
using training/validation observations before test evaluation. `summarize_cv`
returns mean and sample SD (`ddof=1`); SD measures fold variability, not a confidence
interval. AP is recall-weighted precision, **not** trapezoidal PR-AUC. A one-class
fold has undefined ROC-AUC (NaN); report it explicitly. AP is 0 if no positives,
1 if all positives; undefined precision/recall/F1 use 0.

`prediction_frame(ids, y, p, model_id, split_id, threshold=0.5)` builds the exact
existing six-column format:

| Column | Contract |
| --- | --- |
| row_id | Unique source ID within a model and experiment |
| true_label | Correct manifest y, binary 0/1 |
| split_id | `random_test` or `chronological_test` |
| model_id | Identifies one model/configuration/feature set within a protocol |
| predicted_probability | Finite score in [0,1] |
| predicted_label | 1 iff score strictly exceeds declared threshold |

Record `model_id`, `protocol`, `feature_set`, `threshold`, selected hyperparameters
(JSON object) and sample sizes together in the companion comparison row. Reuse
one ID for at most one feature/configuration within a protocol, and use a new ID
for threshold variants. Legacy IDs map to `full` for `lr_duration`, `no_duration`
for `lr_precall`; `majority` ignores features and is recorded under `no_duration`.
The majority's zero score is a constant ranking score, not an estimated probability.
Its AP equals held-out prevalence and its ROC-AUC is 0.5; tied rankings cannot
identify a preferred customer. LR scores are fitted estimates, not certified calibration.

`export_result` evaluates train/test probabilities from an already fitted pipeline
(classes must be 0,1), validates predictions, and exports prediction/result CSVs
under a protocol/feature-qualified filename. It never fits models or chooses settings.
It refuses existing filenames. `result_row` accepts predictions directly when an
estimator does not expose sklearn `predict_proba`; `combine_results` validates and
combines rows without writing files. Remove the matching pending template row
explicitly before replacing it with a completed result. See
[random comparison](results/shared/model_comparison_random.csv) and
[chronological comparison](results/shared/model_comparison_chronological.csv).
Blank cells mean unavailable; pending results contain no measured performance.

## Bobby — Customer Targeting and Results Integration

```python
from src.config import RESULTS, SHARED
from src.experiment import load_predictions, combine_results
from src.data import load_manifest
import pandas as pd

manifest = load_manifest()
predictions = load_predictions(
    RESULTS / 'logistic_predictions.csv', manifest=manifest,
    model_ids=['majority', 'lr_duration', 'lr_precall'])
held_out = manifest.loc[manifest.random_partition.eq('test'), ['row_id', 'y']]
joined = predictions.merge(held_out, on='row_id', validate='many_to_one')
assert joined.true_label.eq(joined.y).all()
assert len(predictions) == 24714
random_comparison = pd.read_csv(SHARED / 'model_comparison_random.csv')
validated_comparison = combine_results([random_comparison], protocol='random')

def read_future_predictions(path, model_id, protocol='random', threshold=0.5):
    return load_predictions(path, manifest=manifest, protocol=protocol,
                            threshold=threshold, model_ids=[model_id])

def integrate_completed_result(result_path, model_id, protocol='random'):
    template = pd.read_csv(SHARED / f'model_comparison_{protocol}.csv')
    incoming = pd.read_csv(result_path)
    if not incoming.model_id.eq(model_id).all():
        raise ValueError('Unexpected model in result file')
    remaining = template.loc[~(template.model_id.eq(model_id) & template.status.eq('pending'))]
    tables = [incoming] if remaining.empty else [remaining, incoming]
    return combine_results(tables, protocol=protocol)
```

For a future model, read its companion result row to obtain protocol, feature set
and threshold before calling `read_future_predictions`. Compare on identical rows
within the same protocol and compatible feature sets. Do not combine chronological
and random metrics. No retraining is needed. Targeting analysis is retrospective
ranking among **contacted** records, not causal marketing lift or evidence about
customers never contacted. Duration-inclusive scores are diagnostic only. Bobby
chooses and documents his own ranking/tie handling and budget analysis.

## Validation, preserved findings and layout

`validation.py` checks byte identity, ID/target alignment, partitions, CV indices,
feature definitions and complete model predictions (including bounds/thresholds).
The experiment interface checks protocol-specific row alignment. It cannot prove
the absence of all leakage or establish when a fitting/tuning decision was made;
those remain methodological responsibilities. Expected model IDs must be supplied
to detect an entirely absent model in a multi-model prediction file.

The contact-history audit distinguishes `pdays=999` from `previous>0`: 4,110 rows
have the sentinel despite positive previous contacts and `poutcome=failure`.
Keep `pdays_sentinel_999`, not `never_contacted`. Figure 2 uses `previous>0`.
See [audit tables](results/shared/contact_history_audit.csv) and
[the correction](data/README.md#prior-contact-discrepancy-and-correction).
Four random-test records exactly match training records across original fields
and target. Excluding their saved predictions without refitting changes ROC-AUC
by at most 0.0000112 and AP by at most 0.0000727; recall/F1 are unchanged.
Primary metrics retain all observations; see
[duplicate sensitivity](results/steven/duplicate_sensitivity.csv).

- `src/data.py`, `experiment.py`, `evaluation.py`, `validation.py`: shared interfaces.
- `src/preprocessing.py`: existing fold-local LR preprocessing.
- `src/steven/`: Steven's EDA, LR, reporting and verification workflow.
- `tests/`: metric regression, valid/invalid shared contracts and documentation checks.
- `results/shared/`: immutable splits/provenance, dictionary, audits, feature sets and comparison templates.
- `results/steven/`: published audit, CV, metrics, coefficients, probabilities, verification and seven figures.
- `notebooks/`, `reports/`: executed analysis and the instructor-structured written report.
- `data/README.md`, `requirements.txt`: acquisition/cleaning and pinned dependencies.
