"""Acquire the exact UCI variant and preserve immutable source row identities."""
import hashlib
import io
import json
import ssl
import zipfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import certifi

from .config import RAW, SHARED, SEED, FEATURES, UCI_URL


def acquire_data():
    """Only download if absent; extract the correct nested archive without path traversal."""
    if RAW.exists():
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(UCI_URL, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
        content = response.read()
    with zipfile.ZipFile(io.BytesIO(content)) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read('bank-additional.zip'))) as inner:
            for basename in ['bank-additional-full.csv', 'bank-additional-names.txt']:
                member = next(n for n in inner.namelist() if n.endswith('/' + basename))
                (RAW.parent / basename).write_bytes(inner.read(member))
    acquisition = {
        'method': 'official_uci_download', 'download_url': UCI_URL,
        'archive_member': 'bank-additional.zip/bank-additional/bank-additional-full.csv',
        'sha256': hashlib.sha256(RAW.read_bytes()).hexdigest()}
    (RAW.parent / 'acquisition.json').write_text(json.dumps(acquisition, indent=2) + '\n')
    return RAW


def load_data():
    """IDs are 1-based source row numbers with a prefix, never model predictors."""
    path = acquire_data()
    from .validation import validate_raw_data
    validate_raw_data(path)
    df = pd.read_csv(path, sep=';')
    assert df.shape == (41188, 21), 'Wrong UCI variant or corrupted input'
    df.columns = df.columns.str.replace('.', '_', regex=False)
    assert set(df.columns) == set(FEATURES + ['y'])
    assert set(df.y.unique()) == {'no', 'yes'}
    df['y'] = df.y.map({'no': 0, 'yes': 1}).astype('int8')
    assert int(df.y.sum()) == 4640
    df.insert(0, 'row_id', [f'bank_{i:05d}' for i in range(1, len(df) + 1)])
    return df


def feature_sets():
    """Canonical raw predictor names; no fitted transformation state."""
    return json.loads((SHARED / 'feature_sets.json').read_text())


def load_manifest(df=None):
    from .validation import read_manifest, validate_manifest
    return validate_manifest(read_manifest(), df)


def make_manifest(df):
    """Backward-compatible name: load committed assignments; never regenerate."""
    return load_manifest(df)


def cv_indices(manifest):
    """Return random training positions and fold indices relative to that frame."""
    from .validation import validate_manifest, validate_cv_indices
    validate_manifest(manifest)
    train = np.flatnonzero(manifest.random_partition.eq('train'))
    folds = manifest.iloc[train].random_cv_fold.to_numpy()
    indices = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    validate_cv_indices(indices, len(train), 'random')
    return train, indices


def save_shared(df, manifest):
    """Legacy entry point: validate immutable shared assignments and provenance.

    Existing committed summaries are preserved. New experiments must not replace
    the team's provenance or split assignments.
    """
    from .validation import validate_raw_data, validate_manifest
    validate_raw_data()
    validate_manifest(manifest, df)


def data_dictionary(df):
    meanings = {
        'age': 'Age in years', 'job': 'Occupation', 'marital': 'Marital status; divorced includes widowed',
        'education': 'Education level', 'default': 'Credit in default', 'housing': 'Housing loan',
        'loan': 'Personal loan', 'contact': 'Communication channel of last contact',
        'month': 'Month of last contact', 'day_of_week': 'Weekday of last contact',
        'duration': 'Last call length in seconds', 'campaign': 'Current campaign contact count including current contact',
        'pdays': 'Recorded days since prior campaign contact; source labels 999 not previously contacted, but 4110 sentinel rows have previous>0 and poutcome=failure; unresolved source semantics',
        'previous': 'Number of contacts before current campaign', 'poutcome': 'Previous campaign outcome',
        'emp_var_rate': 'Quarterly employment variation rate', 'cons_price_idx': 'Monthly consumer price index',
        'cons_conf_idx': 'Monthly consumer confidence index', 'euribor3m': 'Daily 3-month Euribor rate',
        'nr_employed': 'Quarterly number of employees indicator (source units)',
        'row_id': 'Stable source record identity; not a customer identity', 'y': 'Term deposit subscription (yes=1, no=0)'}
    rows = []
    for col in df:
        if col == 'duration':
            availability = 'Unavailable until call ends; retrospective diagnostic only'
        elif col in ['contact', 'month', 'day_of_week']:
            availability = 'Known only if channel/date planned before scoring; recorded values describe last contact'
        elif col == 'campaign':
            availability = 'Includes current contact; must reconstruct as-of count for intended scoring time'
        elif col in ['emp_var_rate', 'cons_price_idx', 'cons_conf_idx', 'euribor3m', 'nr_employed']:
            availability = 'Requires release-date/as-of join; contemporaneous quarterly/monthly values may be unavailable or revised'
        elif col == 'y':
            availability = 'Outcome; exclude from predictors'
        elif col == 'row_id':
            availability = 'Join key; exclude from predictors; row order proxies time'
        else:
            availability = 'Potentially available in bank records; verify snapshot precedes current call'
        transform = ('One-hot; drop alphabetically first training category; retain unknown; unseen=all zero'
                     if col in ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week', 'poutcome']
                     else 'Standardize using training mean and SD')
        if col == 'pdays':
            transform = '999 -> pdays_days_or_zero=0 plus pdays_sentinel_999=1; other days unchanged; standardize both in training; history is previous>0, not this sentinel'
        if col in ['y', 'row_id']:
            transform = 'No model transformation; excluded from X'
        rows.append(dict(feature=col, meaning=meanings[col], dtype=str(df[col].dtype),
                         transformation=transform, availability=availability))
    pd.DataFrame(rows).to_csv(SHARED / 'data_dictionary.csv', index=False)
