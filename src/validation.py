"""Checks for the agreed records and protocols; these cannot rule out all leakage."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW, SHARED
from .evaluation import PREDICTION_COLUMNS

PROTOCOLS = ('random', 'chronological')


def validate_raw_data(path=RAW):
    """Check bytes before attaching source-position IDs. Never rewrite provenance."""
    expected = json.loads((SHARED / 'data_provenance.json').read_text())
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected['sha256']:
        raise ValueError('Raw dataset SHA-256 does not match committed data_provenance.json')
    return digest


def read_manifest():
    path = SHARED / 'split_manifest.csv'
    expected = (SHARED / 'split_manifest.sha256').read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Committed split manifest checksum mismatch')
    return pd.read_csv(path)


def validate_manifest(manifest, df=None):
    """Require source order, targets and all assignments to match the shared manifest."""
    reference = read_manifest()
    cols = list(reference.columns)
    if not set(cols).issubset(manifest.columns) or len(manifest) != 41188:
        raise ValueError('Incomplete split manifest')
    if not manifest.row_id.is_unique or manifest[cols].isna().any().any():
        raise ValueError('Missing or duplicate manifest identity')
    if not np.array_equal(manifest[cols].to_numpy(), reference[cols].to_numpy()):
        raise ValueError('Manifest row, target or assignment differs from shared source of truth')
    if not np.array_equal(manifest.source_row, np.arange(1, 41189)):
        raise ValueError('Invalid source positions')
    expected_ids = [f'bank_{i:05d}' for i in range(1, 41189)]
    if manifest.row_id.tolist() != expected_ids or manifest.y.sum() != 4640:
        raise ValueError('Invalid row IDs or targets')
    for protocol in PROTOCOLS:
        partitions = manifest[protocol + '_partition']
        if set(partitions) != {'train', 'test'} or (partitions == 'train').sum() != 32950:
            raise ValueError('Invalid train/test partition')
    random_train = manifest.random_partition.eq('train')
    if (not manifest.loc[~random_train, 'random_cv_fold'].eq(-1).all()
            or set(manifest.loc[random_train, 'random_cv_fold']) != set(range(5))):
        raise ValueError('Invalid random CV assignments')
    if not manifest.chronological_partition.iloc[:32950].eq('train').all() or not manifest.chronological_partition.iloc[32950:].eq('test').all():
        raise ValueError('Chronological source order was changed')
    if df is not None:
        if (len(df) != len(manifest) or not df.row_id.is_unique
                or not np.array_equal(df.row_id, manifest.row_id)
                or not np.array_equal(df.y, manifest.y)):
            raise ValueError('Data row IDs or targets do not align with manifest')
    return manifest


def validate_cv_indices(folds, n_train, protocol='random'):
    """Indices are positions relative to the protocol's ordered training frame."""
    if protocol not in PROTOCOLS or len(folds) < 2:
        raise ValueError('Unknown protocol or insufficient CV folds')
    validations = []
    previous_end = -1
    for fit, valid in folds:
        fit, valid = np.asarray(fit), np.asarray(valid)
        for a in (fit, valid):
            if (a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or len(a) == 0
                    or len(np.unique(a)) != len(a) or a.min() < 0 or a.max() >= n_train):
                raise ValueError('Invalid CV positions')
        if np.intersect1d(fit, valid).size:
            raise ValueError('CV training/validation overlap')
        if protocol == 'random':
            if not np.array_equal(np.sort(np.r_[fit, valid]), np.arange(n_train)):
                raise ValueError('Random fold must partition all training positions')
        else:
            if (not np.array_equal(fit, np.arange(valid.min()))
                    or not np.array_equal(valid, np.arange(valid.min(), valid.max()+1))
                    or valid.min() <= previous_end):
                raise ValueError('Chronological CV must use forward-chaining source order')
            previous_end = valid.max()
        validations.extend(valid)
    if protocol == 'random' and (len(folds) != 5 or not np.array_equal(np.sort(validations), np.arange(n_train))):
        raise ValueError('Random validation positions must occur exactly once in five folds')
    return folds


def validate_features(columns, feature_set):
    from .data import feature_sets
    definitions = feature_sets()
    if feature_set not in definitions:
        raise ValueError('Unknown feature set')
    columns = list(columns)
    if len(columns) != len(set(columns)) or {'row_id', 'y'} & set(columns):
        raise ValueError('Duplicate or forbidden predictors')
    if columns != definitions[feature_set]['features']:
        raise ValueError('Predictors must match the declared feature set and order')
    if feature_set != 'full' and 'duration' in columns:
        raise ValueError('Duration in duration-free predictors')
    return columns


def validate_predictions(predictions, manifest, protocol='random', threshold=0.5,
                         model_ids=None):
    """Require complete held-out predictions per model, in any row order.

    Each call is for one protocol and one declared threshold. model_ids optionally
    asserts the expected models, including ones entirely absent from the file.
    """
    validate_manifest(manifest)
    if protocol not in PROTOCOLS or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid protocol or threshold')
    if not set(PREDICTION_COLUMNS).issubset(predictions.columns) or predictions.empty:
        raise ValueError('Missing prediction schema or rows')
    if predictions[PREDICTION_COLUMNS].isna().any().any():
        raise ValueError('Missing prediction values')
    if not predictions.split_id.eq(protocol + '_test').all():
        raise ValueError('Prediction split does not match declared protocol')
    if not predictions.model_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Invalid model ID')
    if model_ids is not None and set(predictions.model_id) != set(model_ids):
        raise ValueError('Missing or unexpected models')
    expected = manifest.loc[manifest[protocol+'_partition'].eq('test'), ['row_id','y']]
    for _, group in predictions.groupby('model_id'):
        if not group.row_id.is_unique or set(group.row_id) != set(expected.row_id):
            raise ValueError('Missing, duplicate or wrong held-out prediction IDs')
        joined = group.merge(expected, on='row_id', validate='one_to_one')
        if not np.array_equal(joined.true_label, joined.y):
            raise ValueError('Prediction targets are misaligned')
    try:
        p = predictions.predicted_probability.to_numpy(dtype=float)
        labels = predictions.predicted_label.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('Prediction values must be numeric') from exc
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilities must be finite and within [0, 1]')
    if not np.array_equal(labels, (p > threshold).astype(int)):
        raise ValueError('Predicted labels disagree with declared threshold')
    return predictions
