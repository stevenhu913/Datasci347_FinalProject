"""Common binary metrics and the team's six-column prediction format.

Labels are positive only when probability > threshold (including at 0.5).
Average precision (AP) is sklearn's recall-weighted precision, not trapezoidal
area under a precision-recall curve. Choose thresholds on training/validation
observations before evaluating the held-out test partition.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

PREDICTION_COLUMNS = [
    'row_id', 'true_label', 'split_id', 'model_id',
    'predicted_probability', 'predicted_label',
]


def _validated_inputs(y_true, probabilities, threshold):
    """Validate positional arrays; row/target joins belong in validation.py."""
    y = np.asarray(y_true)
    try:
        p = np.asarray(probabilities, dtype=float)
        threshold = float(threshold)
    except (ValueError, TypeError) as exc:
        raise ValueError('Probabilities and threshold must be numeric') from exc
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError('Labels and probabilities must be nonempty aligned 1D arrays')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be binary 0/1 without missing values')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilities must be finite and within [0, 1]')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be finite and within [0, 1]')
    return y.astype(int), p, threshold


def evaluate(y_true, probabilities, threshold=0.5):
    """Return scalar metrics and confusion counts (rows=true, columns=predicted).

    The confusion matrix is [[tn, fp], [fn, tp]]. Undefined precision/recall/F1
    use 0. With a one-class target, ROC-AUC is NaN; AP is 0 without positives
    and 1 with only positives. Balanced accuracy averages recall over observed
    target classes, following sklearn. Report one-class folds explicitly.
    """
    y, p, threshold = _validated_inputs(y_true, probabilities, threshold)
    pred = (p > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y, pred)
    # Avoid sklearn's warning for a class predicted but absent from y_true.
    balanced = (balanced_accuracy_score(y, pred) if len(np.unique(y)) == 2
                else float(np.mean(pred == y)))
    ap = average_precision_score(y, p) if y.sum() else 0.0
    return dict(
        classification_error=1-accuracy, accuracy=accuracy,
        balanced_accuracy=balanced, precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        roc_auc=roc_auc_score(y, p) if len(np.unique(y)) == 2 else float('nan'),
        average_precision=ap, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def summarize_cv(frame, metrics=('classification_error', 'average_precision')):
    """Summarize one model/configuration's fold metrics with sample SD (ddof=1).

    Require at least two folds and finite values; do not silently drop undefined
    fold metrics. Filter model/configuration rows before calling this function.
    """
    if len(frame) < 2:
        raise ValueError('CV sample SD requires at least two folds')
    summary = {}
    for metric in metrics:
        if metric not in frame:
            raise ValueError(f'Missing CV metric: {metric}')
        try:
            values = np.asarray(frame[metric], dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'CV metric must be numeric: {metric}') from exc
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f'CV metric must contain finite fold values: {metric}')
        summary[metric + '_mean'] = float(np.mean(values))
        summary[metric + '_sd'] = float(np.std(values, ddof=1))
    return summary


def prediction_frame(row_ids, y_true, probabilities, model_id, split_id, threshold=0.5):
    """Build an export; validate against the manifest before saving/sharing it.

    Record protocol, feature_set and threshold alongside model_id in the model
    comparison table. Each model_id identifies exactly one configuration within
    a protocol. This preserves compatibility with logistic_predictions.csv.
    """
    y, p, threshold = _validated_inputs(y_true, probabilities, threshold)
    ids = pd.Series(row_ids, dtype='object').reset_index(drop=True)
    if (len(ids) != len(y) or ids.isna().any() or ids.duplicated().any()
            or not ids.map(lambda value: isinstance(value, str) and bool(value.strip())).all()):
        raise ValueError('row_ids must be aligned, unique, nonempty strings')
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError('model_id must be a nonempty string')
    if split_id not in ('random_test', 'chronological_test'):
        raise ValueError('split_id must be random_test or chronological_test')
    return pd.DataFrame({
        'row_id': ids, 'true_label': y, 'split_id': split_id, 'model_id': model_id,
        'predicted_probability': p, 'predicted_label': (p > threshold).astype(int),
    }, columns=PREDICTION_COLUMNS)
