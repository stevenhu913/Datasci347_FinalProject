# Shared artifacts for Andy, Lucas, and Bobby

These shared artifacts provide consistent inputs and evaluation partitions for
the team's models. Steven's implementation covers preprocessing, EDA, and logistic
regression; the remaining analyses stay with their assigned owners.

## Andy: reuse the random experiment

```python
from src.data import load_data, cv_indices
from src.config import SHARED, FEATURES
import pandas as pd

df = load_data()
manifest = pd.read_csv(SHARED / 'split_manifest.csv')
assert df.row_id.equals(manifest.row_id)
train_positions, folds = cv_indices(manifest)
train = df.iloc[train_positions]
test = df.loc[manifest.random_partition.eq('test')]
X_train, y_train = train[FEATURES].drop(columns='duration'), train.y
# folds contain relative positions into this ordered training frame.
```

`random_cv_fold` is 0-4 for training records and -1 for test records. Validation
fold k is held out while fitting on all other training folds. Use the same fold
IDs and untouched test records. Fit model-specific preprocessing inside each
training fold. Random Forest may use preprocessing appropriate to trees; preserve
the declared raw feature set and document any changes. The shared logistic
preprocessor is available as `src.preprocessing.make_preprocessor()`.

## Lucas: reuse chronological partitions

```python
temporal_train = df.loc[manifest.chronological_partition.eq('train')]
temporal_test = df.loc[manifest.chronological_partition.eq('test')]
assert temporal_train.index.max() < temporal_test.index.min()
```

There are 32,950 earlier training records (6.37% positive) and 8,238 later test
records (30.83% positive). Preserve order. If tuning, use forward-chaining folds
inside temporal_train, refit preprocessing in each fold, and keep temporal_test
untouched. Do not reuse the random CV fold column or the random-trained LR fits
as temporal development: random training contains records from the later period.
The two protocols overlap in records and must be developed separately. Random
training includes chronological-test records. Do not transfer random CV folds,
fitted transforms/models, or choices informed by random test results into temporal
development. Temporal choices must use only the earlier training period and its
forward-chaining validation; the later test period stays held out.
Steven did not fit temporal models or implement XGBoost.

## Bobby: predictions without retraining

`results/steven/logistic_predictions.csv` contains one row per random-test record
per model (24,714 rows total):

| Field | Meaning |
| --- | --- |
| row_id | Stable source record ID; not customer ID |
| true_label | no=0, yes=1 |
| split_id | random_test |
| model_id | majority, lr_duration, or lr_precall |
| predicted_probability | Fitted subscription score; majority score is always 0 |
| predicted_label | 1 when score > 0.5, otherwise 0 |

Join on row_id, validating many-to-one against the manifest. Compare models on
identical rows. duration-inclusive scores are retrospective diagnostics only.
The duration-free scores still need a prediction-time availability contract.
Any targeting evaluation is retrospective ranking among contacted records, not
causal marketing lift or evidence about customers never contacted. Steven does
not choose a call-budget threshold or perform Bobby's targeting analysis.

Four random-test records exactly match training records. Re-scoring the existing
predictions after excluding these four, without refitting, changes ROC-AUC by at
most 0.0000112 and AP by at most 0.0000727; recall and F1 do not change. This is
negligible relative to the duration comparison. Primary metrics retain all observations;
`results/steven/duplicate_sensitivity.csv` supplies the full comparison.

## Outputs

The contact-history audit in `results/shared/contact_history*.csv` distinguishes
the pdays sentinel from recorded previous contacts. Figure 2 uses `previous>0`;
4,110 full-file records have pdays=999 despite previous>0 and poutcome=failure.
Use the neutral pdays_sentinel_999 name, not never_contacted, for that model flag.

- `results/shared/`: data dictionary, original-column mapping and SHA-256,
  split assignments and partition counts.
- `results/steven/`: complete audit, training subgroup summaries and correlations,
  per-fold CV metrics, CV summaries, selected parameters and reference categories,
  train/test metrics, test predictions, coefficients, environment, verification.
- `results/steven/figures/`: seven grayscale figures, with style/markers distinguishing curves.
- `reports/`: analysis PDF and editable Markdown with the instructor's structure.
- `notebooks/steven_analysis.ipynb`: executed notebook, using the same src functions.

Reproduce from the project root with `python -m src.steven.run` after installing
`requirements.txt`. Raw data are automatically acquired only if absent.
