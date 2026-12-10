# Developer API examples

This page preserves useful export-adapter examples from the original team handoff. All member analyses are now complete. These snippets demonstrate shared contracts without fitting a model; they are exercised by the documentation tests. Use the [project reproduction workflow](../HANDOFF.md) for the final experiments and [canonical integration](../src/bobby/integration.py) for published tables.

Run examples from the repository root after acquiring the official data. `load_experiment` verifies the raw checksum and reads the committed partitions; it does not fit an estimator.

```python
from pathlib import Path
import pandas as pd
from src.experiment import (
    load_experiment, export_result, load_predictions, combine_results,
    COMPARISON_COLUMNS,
)
from src.config import SHARED

andy = load_experiment('random', 'no_duration')
ahead = load_experiment('chronological', 'no_duration', n_splits=5)
assert len(andy['X_train']) == 32950
assert len(andy['X_test']) == 8238
assert ahead['train_positions'].max() < ahead['test_positions'].min()
for fit, valid in ahead['cv']:
    assert fit.max() < valid.min()
```

The next adapters accept an **already fitted** pipeline and one validation-metric row per fold for its selected configuration. A fresh pipeline must have been trained only on the declared protocol's training observations. No test-informed threshold or hyperparameter selection is permitted. Export refuses an existing filename.

```python
def export_andy(fitted_pipeline, selected_cv_metrics, selected_parameters, output_dir):
    return export_result(
        andy, fitted_pipeline, selected_cv_metrics,
        model_id='rf_no_duration', model_name='Random Forest',
        selected_hyperparameters=selected_parameters, output_directory=output_dir)


def export_lucas(fitted_pipeline, selected_cv_metrics, selected_parameters, output_dir):
    return export_result(
        ahead, fitted_pipeline, selected_cv_metrics,
        model_id='xgb_no_duration', model_name='XGBoost temporal generalization',
        selected_hyperparameters=selected_parameters, output_directory=output_dir)


def read_predictions(path, model_id, protocol='random', threshold=0.5):
    return load_predictions(
        path, manifest=andy['manifest'], protocol=protocol,
        threshold=threshold, model_ids=[model_id])


def replace_result_in_memory(result_path, model_id, protocol='random'):
    incoming = pd.read_csv(result_path)
    if len(incoming) != 1 or not incoming.model_id.eq(model_id).all():
        raise ValueError('Expected exactly one declared model result')
    published = pd.read_csv(SHARED / f'model_comparison_{protocol}.csv')
    # Legacy exporter schema validates metric contracts; canonical provenance
    # columns are managed by src.bobby.integration, not this in-memory example.
    remaining = published.loc[~published.model_id.eq(model_id), COMPARISON_COLUMNS]
    tables = [incoming] if remaining.empty else [remaining, incoming]
    return combine_results(tables, protocol=protocol)
```

The in-memory example explicitly replaces a declared model row and validates the combined protocol; it does not write canonical files or manufacture provenance. Production integration recomputes metrics from the contributor predictions and keeps source metadata.

## Metric and prediction contract

```python
from src.evaluation import evaluate

metrics = evaluate([0, 1, 0, 1], [0.1, 0.5, 0.8, 0.9])
assert metrics['classification_error'] == 0.5
assert [[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]] == [[1, 1], [1, 1]]
```

The threshold rule is strict `p > 0.5`. Confusion rows are actual labels and columns predicted labels, ordered 0,1. AP summarizes ranked scores; it is not precision at 0.5 or trapezoidal PR-AUC. CV sample SD measures fold variability, while Bobby's bootstrap SE resamples test rows with fitted models fixed.

Prediction exports have six columns: `row_id`, `true_label`, `split_id`, `model_id`, `predicted_probability`, `predicted_label`. IDs and labels must match the declared manifest partition, probabilities must be finite in [0,1], and each model must contain the full unique test set. `random_test` and `chronological_test` are separate experiments. A constant zero baseline score is a ranking score, not an estimated calibrated probability.

Random and chronological records overlap across protocols. Instantiate fresh transformations and models for chronological training; never transfer a random-trained model, its validation folds, or random-test-informed decisions.
