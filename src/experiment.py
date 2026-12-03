"""Small, explicit interfaces for separate random and chronological experiments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .data import load_data, load_manifest, feature_sets, cv_indices
from .evaluation import evaluate, summarize_cv, prediction_frame
from .validation import (validate_features, validate_predictions, validate_cv_indices,
                         PROTOCOLS, validate_manifest)

COMPARISON_COLUMNS = [
    'model_id', 'model_name', 'protocol', 'feature_set', 'n_train', 'n_test',
    'selected_hyperparameters', 'train_classification_error', 'cv_error_mean',
    'cv_error_sd', 'cv_ap_mean', 'cv_ap_sd', 'test_classification_error',
    'test_accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'roc_auc',
    'average_precision', 'threshold', 'status']


def load_experiment(protocol='random', feature_set='no_duration', n_splits=5):
    """Load raw data, IDs, targets, fixed partitions and training-only CV positions.

    All frames retain source order. CV indices refer to X_train.iloc positions.
    This supplies no fitted models/transforms; fit a fresh pipeline for each fold.
    """
    if protocol not in PROTOCOLS:
        raise ValueError('Choose random or chronological protocol')
    definitions = feature_sets()
    if feature_set not in definitions:
        raise ValueError('Unknown feature set')
    columns = validate_features(definitions[feature_set]['features'], feature_set)
    df = load_data()
    manifest = load_manifest(df)
    train = np.flatnonzero(manifest[protocol+'_partition'].eq('train'))
    test = np.flatnonzero(manifest[protocol+'_partition'].eq('test'))
    if protocol == 'random':
        if n_splits != 5:
            raise ValueError('Random protocol uses the five committed folds')
        _, folds = cv_indices(manifest)
    else:
        folds = list(TimeSeriesSplit(n_splits=n_splits).split(train))
        validate_cv_indices(folds, len(train), protocol)
    return dict(protocol=protocol, feature_set=feature_set, data=df, manifest=manifest,
                train_positions=train, test_positions=test,
                X_train=df.iloc[train][columns], y_train=df.y.iloc[train],
                X_test=df.iloc[test][columns], y_test=df.y.iloc[test],
                train_ids=df.row_id.iloc[train], test_ids=df.row_id.iloc[test], cv=folds)


def result_row(experiment, predictions, *, model_id, model_name,
               selected_hyperparameters, train_classification_error,
               cv_metrics, threshold=0.5):
    """Build one comparison row from validated held-out predictions.

    Supply metrics from the selected configuration's training validation folds,
    never test-tuned settings. Programmatic checks cannot certify decision history.
    """
    validate_experiment(experiment)
    protocol = experiment['protocol']
    validate_predictions(predictions, experiment['manifest'], protocol, threshold, [model_id])
    validate_cv_metrics(cv_metrics, experiment)
    summary = summarize_cv(cv_metrics)
    test = evaluate(predictions.true_label, predictions.predicted_probability, threshold)
    row = dict(model_id=model_id, model_name=model_name, protocol=protocol,
               feature_set=experiment['feature_set'], n_train=len(experiment['X_train']),
               n_test=len(experiment['X_test']),
               selected_hyperparameters=json.dumps(selected_hyperparameters, sort_keys=True),
               train_classification_error=train_classification_error,
               cv_error_mean=summary['classification_error_mean'],
               cv_error_sd=summary['classification_error_sd'],
               cv_ap_mean=summary['average_precision_mean'],
               cv_ap_sd=summary['average_precision_sd'],
               test_classification_error=test['classification_error'],
               test_accuracy=test['accuracy'], threshold=threshold, status='complete')
    row.update({key: test[key] for key in ['balanced_accuracy','precision','recall','f1','roc_auc','average_precision']})
    output = pd.DataFrame([row], columns=COMPARISON_COLUMNS)
    validate_comparison(output, protocol)
    return output


def validate_cv_metrics(metrics, experiment):
    needed = ['fold', 'classification_error', 'average_precision']
    if not set(needed).issubset(metrics.columns) or len(metrics) != len(experiment['cv']):
        raise ValueError('Supply one selected-configuration metric row per training CV fold')
    if sorted(metrics.fold.tolist()) != list(range(len(experiment['cv']))):
        raise ValueError('Missing or duplicated CV folds')
    values = metrics[needed[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Invalid CV metrics')


def validate_comparison(table, protocol):
    """Check a single-protocol results table; pending rows have no metrics."""
    if protocol not in PROTOCOLS or list(table.columns) != COMPARISON_COLUMNS or table.empty:
        raise ValueError('Invalid results schema or protocol')
    if not table.protocol.eq(protocol).all():
        raise ValueError('Do not combine random and chronological results')
    for name in ['model_id', 'model_name']:
        if not table[name].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError('Model identifiers and names must be nonempty strings')
    keys = ['model_id','protocol']
    if table[keys].isna().any().any() or table.duplicated(keys).any():
        raise ValueError('Missing or duplicate experiment identifiers')
    if not table.feature_set.isin(feature_sets()).all() or not table.status.isin(['pending','complete']).all():
        raise ValueError('Unknown feature set or experiment status')
    if not table.n_train.eq(32950).all() or not table.n_test.eq(8238).all():
        raise ValueError('Sample sizes disagree with shared protocol')
    complete = table.status.eq('complete')
    # CV AP is optional for an experiment without AP tuning; all test metrics required.
    numeric = COMPARISON_COLUMNS[7:20]
    required = ['train_classification_error', 'test_classification_error', 'test_accuracy',
                'balanced_accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']
    if table.loc[complete, required].isna().any().any():
        raise ValueError('Complete results require training error and all test metrics')
    if table.loc[~complete, numeric].notna().any().any():
        raise ValueError('Pending experiments must leave metrics blank')
    if not np.allclose(table.loc[complete, 'test_accuracy'].astype(float),
                       1-table.loc[complete, 'test_classification_error'].astype(float), atol=1e-12):
        raise ValueError('Test accuracy and error disagree')
    for column in numeric:
        values = pd.to_numeric(table[column], errors='raise')
        present = values.notna()
        if not np.isfinite(values[present]).all() or not values[present].between(0, 1).all():
            raise ValueError('Invalid metric: ' + column)
        if column not in ['cv_ap_mean','cv_ap_sd'] and values[complete].isna().any():
            raise ValueError('Incomplete metric in completed experiment: ' + column)
        if values[~complete].notna().any():
            raise ValueError('Pending rows must not contain performance metrics')
    thresholds = pd.to_numeric(table.threshold, errors='raise')
    if not np.isfinite(thresholds).all() or not thresholds.between(0,1).all():
        raise ValueError('Invalid declared threshold')
    for value in table.loc[complete, 'selected_hyperparameters']:
        if not isinstance(json.loads(value), dict):
            raise ValueError('Hyperparameters must be a JSON object')
    return table


def combine_results(tables, protocol):
    """Combine complete model result rows; reject duplicate experiment IDs.

    Replace a pending template row explicitly before combining a finished result.
    No files are written by this function.
    """
    for table in tables:
        validate_comparison(table, protocol)
    return validate_comparison(pd.concat(tables, ignore_index=True), protocol)


def load_predictions(path, *, manifest=None, protocol='random', threshold=0.5,
                     model_ids=None):
    manifest = load_manifest() if manifest is None else manifest
    return validate_predictions(pd.read_csv(path), manifest, protocol, threshold, model_ids)


def validate_experiment(experiment):
    """Detect changed row order/targets, feature metadata and mixed protocols."""
    protocol = experiment['protocol']
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown experimental protocol')
    df, manifest = experiment['data'], experiment['manifest']
    validate_manifest(manifest, df)
    columns = validate_features(experiment['X_train'].columns, experiment['feature_set'])
    validate_features(experiment['X_test'].columns, experiment['feature_set'])
    for part in ('train', 'test'):
        positions = np.flatnonzero(manifest[protocol+'_partition'].eq(part))
        if not np.array_equal(experiment[part+'_positions'], positions):
            raise ValueError('Experiment positions do not match the declared protocol')
        expected = df.iloc[positions]
        try:
            pd.testing.assert_frame_equal(experiment['X_'+part], expected[columns])
            pd.testing.assert_series_equal(experiment['y_'+part], expected.y)
            pd.testing.assert_series_equal(experiment[part+'_ids'], expected.row_id)
        except AssertionError as exc:
            raise ValueError('Experiment predictors, IDs or targets are misaligned') from exc
    validate_cv_indices(experiment['cv'], len(experiment['X_train']), protocol)
    if protocol == 'random':
        _, canonical = cv_indices(manifest)
        if any(not np.array_equal(a, b) for actual, fixed in zip(experiment['cv'], canonical)
               for a, b in zip(actual, fixed)):
            raise ValueError('Random CV differs from committed fold assignments')
    return experiment


def export_result(experiment, fitted_model, cv_metrics, *, model_id, model_name,
                  selected_hyperparameters, output_directory, threshold=0.5):
    """Evaluate an already fitted model and export predictions plus one result row.

    No training occurs here. The caller must fit only this protocol's training
    observations and supply selected-configuration CV results. Use a fresh model
    and fresh preprocessing for a chronological experiment.
    """
    validate_experiment(experiment)
    if not np.array_equal(fitted_model.classes_, [0, 1]):
        raise ValueError('Model predict_proba columns must correspond to classes [0, 1]')
    predictions = prediction_frame(experiment['test_ids'], experiment['y_test'],
        fitted_model.predict_proba(experiment['X_test'])[:, 1], model_id,
        experiment['protocol']+'_test', threshold)
    train = evaluate(experiment['y_train'],
        fitted_model.predict_proba(experiment['X_train'])[:, 1], threshold)
    result = result_row(experiment, predictions, model_id=model_id, model_name=model_name,
        selected_hyperparameters=selected_hyperparameters,
        train_classification_error=train['classification_error'], cv_metrics=cv_metrics,
        threshold=threshold)
    # IDs may be descriptive; forbid path traversal in an output filename.
    if not model_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in model_id):
        raise ValueError('Export model ID must use letters, digits, underscores or hyphens')
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    stem = model_id+'_'+experiment['protocol']+'_'+experiment['feature_set']
    prediction_path, result_path = destination/(stem+'_predictions.csv'), destination/(stem+'_result.csv')
    if prediction_path.exists() or result_path.exists():
        raise FileExistsError('Use a new model ID or output directory to preserve previous results')
    predictions.to_csv(prediction_path, index=False)
    result.to_csv(result_path, index=False)
    return predictions, result
