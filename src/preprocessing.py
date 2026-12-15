"""Fold-local preprocessing with a deterministic representation of the pdays sentinel."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from .config import NUMERIC, CATEGORICAL, SEED


def split_pdays(X):
    a = np.asarray(X, dtype=float)
    sentinel = a[:, 0] == 999
    # The sentinel conflicts with previous>0 in some records; do not call it never contacted.
    return np.column_stack([np.where(sentinel, 0, a[:, 0]), sentinel.astype(float)])


def pdays_names(transformer, input_features):
    return np.array(['pdays_days_or_zero', 'pdays_sentinel_999'])


def make_preprocessor(include_duration=False, *, conservative=False):
    numeric = [c for c in NUMERIC if c != 'pdays' and (include_duration or c != 'duration')]
    categorical = CATEGORICAL
    if conservative:
        if include_duration:
            raise ValueError("The conservative input set excludes duration")
        from .data import feature_sets
        fields = feature_sets()['conservative_precall_candidate']['features']
        numeric = [c for c in numeric if c in fields]
        categorical = [c for c in categorical if c in fields]
        if set(numeric + ['pdays'] + categorical) != set(fields):
            raise ValueError("Unexpected conservative feature definition")
    pdays = Pipeline([('sentinel', FunctionTransformer(split_pdays, feature_names_out=pdays_names)),
                      ('scale', StandardScaler())])
    return ColumnTransformer([
        ('numeric', StandardScaler(), numeric), ('pdays', pdays, ['pdays']),
        ('categorical', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical)
    ], remainder='drop', verbose_feature_names_out=False)


def make_pipeline(include_duration=False, C=1, *, conservative=False):
    return Pipeline([('preprocess', make_preprocessor(include_duration, conservative=conservative)),
                     ('model', LogisticRegression(C=C, penalty='l2', solver='lbfgs',
                         max_iter=3000, tol=1e-7, random_state=SEED))])
