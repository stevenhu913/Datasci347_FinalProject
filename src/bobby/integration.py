"""Reconcile completed experiments from saved predictions, without fitting models.

The shared random and chronological CSVs are the authoritative comparisons.
Duration-inclusive diagnostics remain separate. Original development templates
are retained under results/shared/internal/ for historical schema examples only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT, SHARED
from ..data import feature_sets
from ..evaluation import evaluate
from ..experiment import COMPARISON_COLUMNS, validate_comparison
from ..validation import validate_features, validate_predictions, validate_manifest

COUNTS = ['tn', 'fp', 'fn', 'tp']
PROVENANCE = ['selection_criterion', 'source_result', 'source_predictions', 'metric_provenance']
CANONICAL_COLUMNS = COMPARISON_COLUMNS + COUNTS + PROVENANCE
FILES = {
    'random': 'model_comparison_random.csv',
    'chronological': 'model_comparison_chronological.csv',
    'duration_diagnostics': 'model_comparison_duration_diagnostics.csv',
}
PRIMARY_MODELS = ['majority', 'lr_precall', 'rf_no_duration', 'xgb_no_duration']
AP_SELECTION = 'maximum mean five-fold training CV average precision'
TEST_METRICS = ['balanced_accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']


def load_root_manifest(root=ROOT):
    """Validate this root's manifest bytes and immutable experiment assignments.

    Alternate roots may hold regenerated model artifacts, but must use the same
    committed records, labels and split assignments as the canonical experiment.
    """
    shared = Path(root) / 'results' / 'shared'
    path = shared / 'split_manifest.csv'
    fields = (shared / 'split_manifest.sha256').read_text().split()
    canonical = (SHARED / 'split_manifest.sha256').read_text().split()[0]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not fields or digest != fields[0] or digest != canonical:
        raise ValueError('Requested-root split manifest SHA-256 differs from the immutable reference')
    return validate_manifest(pd.read_csv(path))


def _read_predictions(root, relative_path, manifest, protocol, model_ids):
    predictions = pd.read_csv(Path(root) / relative_path)
    return validate_predictions(predictions, manifest, protocol, 0.5, model_ids)


def _recompute(row, predictions, source_result, source_predictions, selection):
    """Require source metrics to agree before replacing them with recomputed ones."""
    row = dict(row)
    if row['status'] != 'complete' or float(row['threshold']) != 0.5:
        raise ValueError('Integration requires complete experiments at threshold 0.5')
    metrics = evaluate(predictions.true_label, predictions.predicted_probability, 0.5)
    mappings = {'test_classification_error': 'classification_error', 'test_accuracy': 'accuracy'}
    mappings.update({name: name for name in TEST_METRICS})
    for result_name, metric_name in mappings.items():
        if not np.isclose(float(row[result_name]), metrics[metric_name], rtol=1e-10, atol=1e-12):
            raise ValueError(f'{row["model_id"]}: saved {result_name} disagrees with predictions')
        row[result_name] = metrics[metric_name]
    row.update({name: metrics[name] for name in COUNTS})
    row.update(selection_criterion=selection, source_result=source_result,
               source_predictions=source_predictions,
               metric_provenance='recomputed_saved_predictions')
    return row


def _logistic_rows(root, manifest):
    source = 'results/steven/logistic_metrics.csv'
    prediction_path = 'results/steven/logistic_predictions.csv'
    table = pd.read_csv(Path(root) / source)
    predictions = _read_predictions(root, prediction_path, manifest, 'random',
                                    ['majority', 'lr_precall', 'lr_duration'])
    parameters = json.loads((Path(root) / 'results/steven/model_parameters.json').read_text())
    cv = pd.read_csv(Path(root) / 'results/steven/logistic_cv_summary.csv')
    rows = []
    for model_id in ['majority', 'lr_precall', 'lr_duration']:
        measured = table.loc[table.model_id.eq(model_id)]
        if set(measured.partition) != {'train', 'test'} or len(measured) != 2:
            raise ValueError(f'{model_id}: require one training and one test result')
        train = measured.loc[measured.partition.eq('train')].iloc[0]
        test = measured.loc[measured.partition.eq('test')].iloc[0]
        if not measured.protocol.eq('random').all() or train.n != 32950 or test.n != 8238:
            raise ValueError('Logistic results disagree with the random protocol')
        if model_id == 'majority':
            settings = {'constant_score': 0, 'strategy': 'always no'}
            names = 'Always no (ignores predictors)'
            selection = 'constant-score baseline; no model selection'
            fold_ap = manifest.loc[manifest.random_partition.eq('train')].groupby('random_cv_fold').y.mean()
            ap_sd = float(fold_ap.std(ddof=1))
        else:
            settings = {key: parameters[model_id][key]
                        for key in ['C', 'max_iter', 'penalty', 'solver', 'tol']}
            names = ('Logistic regression without duration' if model_id == 'lr_precall'
                     else 'Logistic regression with duration (diagnostic)')
            selected = cv.loc[cv.model_id.eq(model_id) & cv.C.eq(settings['C'])]
            if len(selected) != 1 or not np.isclose(selected.iloc[0].cv_ap_mean,
                    cv.loc[cv.model_id.eq(model_id), 'cv_ap_mean'].max(), rtol=0, atol=1e-12):
                raise ValueError('Logistic configuration does not maximize training CV AP')
            ap_sd = float(selected.iloc[0].cv_ap_sd)
            selection = AP_SELECTION
        row = dict(model_id=model_id, model_name=names, protocol='random',
                   feature_set='full' if model_id == 'lr_duration' else 'no_duration',
                   n_train=int(train.n), n_test=int(test.n),
                   selected_hyperparameters=json.dumps(settings, sort_keys=True),
                   train_classification_error=float(train.classification_error),
                   cv_error_mean=float(test.cv_error_mean), cv_error_sd=float(test.cv_error_sd),
                   cv_ap_mean=float(test.cv_ap_mean), cv_ap_sd=ap_sd,
                   test_classification_error=float(test.classification_error),
                   test_accuracy=float(test.accuracy), threshold=0.5, status='complete')
        row.update({name: float(test[name]) for name in TEST_METRICS})
        group = predictions.loc[predictions.model_id.eq(model_id)]
        if model_id == 'majority' and not group.predicted_probability.eq(0).all():
            raise ValueError('Always-no baseline must use the declared zero scores')
        rows.append(_recompute(row, group, source, prediction_path, selection))
    return rows


def logistic_result_rows(root=ROOT):
    """Fresh base-schema LR references for Andy's original report/export adapter."""
    rows = _logistic_rows(Path(root), load_root_manifest(root))
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS).loc[:, COMPARISON_COLUMNS]


def _single_result(root, result_path, prediction_path, manifest, protocol, model_id):
    result = pd.read_csv(Path(root) / result_path)
    validate_comparison(result, protocol)
    if len(result) != 1 or result.iloc[0].model_id != model_id or result.iloc[0].feature_set != 'no_duration':
        raise ValueError('Wrong model identity or feature set in single-result export')
    validate_features(feature_sets()['no_duration']['features'], 'no_duration')
    predictions = _read_predictions(root, prediction_path, manifest, protocol, [model_id])
    selection = AP_SELECTION if protocol == 'random' else 'maximum mean five-fold forward-chaining training CV average precision'
    return _recompute(result.iloc[0].to_dict(), predictions, result_path, prediction_path, selection)


def validate_canonical(table, protocol, *, allow_aggregate=False):
    if list(table.columns) != CANONICAL_COLUMNS:
        raise ValueError('Invalid canonical comparison columns')
    validate_comparison(table.loc[:, COMPARISON_COLUMNS], protocol)
    if not table.status.eq('complete').all():
        raise ValueError('Canonical comparisons cannot contain pending experiments')
    aggregate = table.metric_provenance.eq('published_aggregate_no_prediction_export')
    if aggregate.any() and not allow_aggregate:
        raise ValueError('Primary comparisons require saved, validated predictions')
    measured = table.loc[~aggregate]
    counts = measured[COUNTS].to_numpy(dtype=float)
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all()
            or not measured[COUNTS].sum(axis=1).eq(measured.n_test).all()):
        raise ValueError('Invalid confusion counts')
    if not np.allclose((measured.fp + measured.fn) / measured.n_test,
                       measured.test_classification_error, rtol=0, atol=1e-12):
        raise ValueError('Confusion counts and classification error disagree')
    if aggregate.any() and table.loc[aggregate, COUNTS].notna().any().any():
        raise ValueError('Do not invent unavailable aggregate-only confusion counts')
    return table


def build_comparisons(root=ROOT):
    """Return canonical tables, reading only existing fitted-model artifacts."""
    root = Path(root)
    manifest = load_root_manifest(root)
    logistic = _logistic_rows(root, manifest)
    forest = _single_result(root,
        'results/andy/rf_no_duration_random_no_duration_result.csv',
        'results/andy/rf_no_duration_random_no_duration_predictions.csv', manifest, 'random', 'rf_no_duration')
    xgb = _single_result(root,
        'results/lucas/random/xgb_no_duration_random_no_duration_result.csv',
        'results/lucas/random/xgb_no_duration_random_no_duration_predictions.csv', manifest, 'random', 'xgb_no_duration')
    chronological = _single_result(root,
        'results/lucas/chronological/xgb_no_duration_chronological_no_duration_result.csv',
        'results/lucas/chronological/xgb_no_duration_chronological_no_duration_predictions.csv',
        manifest, 'chronological', 'xgb_no_duration')
    andy = pd.read_csv(root / 'results/andy/comparison.csv')
    validate_comparison(andy, 'random')
    diagnostic = andy.loc[andy.model_id.eq('rf_duration')]
    if len(diagnostic) != 1 or diagnostic.iloc[0].feature_set != 'full':
        raise ValueError('Expected one duration-inclusive forest diagnostic')
    diagnostic = diagnostic.iloc[0].to_dict()
    diagnostic.update({name: np.nan for name in COUNTS})
    diagnostic.update(selection_criterion='duration sensitivity at AP-selected duration-free forest settings',
                      source_result='results/andy/comparison.csv', source_predictions='',
                      metric_provenance='published_aggregate_no_prediction_export')
    random = pd.DataFrame([logistic[0], logistic[1], forest, xgb], columns=CANONICAL_COLUMNS)
    chrono = pd.DataFrame([chronological], columns=CANONICAL_COLUMNS)
    duration = pd.DataFrame([logistic[2], diagnostic], columns=CANONICAL_COLUMNS)
    validate_canonical(random, 'random')
    validate_canonical(chrono, 'chronological')
    validate_canonical(duration, 'random', allow_aggregate=True)
    return {'random': random, 'chronological': chrono, 'duration_diagnostics': duration}


def compare_saved(expected, path):
    """Fail on stale or edited artifacts without rewriting them."""
    saved = pd.read_csv(path, keep_default_na=False)
    # Blank count cells represent unavailable values; normalize both sides for CSV round trips.
    if list(saved.columns) != list(expected.columns):
        raise ValueError(f'Unexpected columns in {path}')
    numeric = [c for c in expected if pd.api.types.is_numeric_dtype(expected[c])]
    for column in numeric:
        saved[column] = pd.to_numeric(saved[column].replace('', np.nan), errors='raise')
    wanted = expected.copy()
    for column in wanted.columns.difference(numeric):
        wanted[column] = wanted[column].fillna('')
    pd.testing.assert_frame_equal(saved, wanted, check_dtype=False, check_exact=False,
                                  rtol=1e-10, atol=1e-12)


def run(output_dir=SHARED, root=ROOT, check=False):
    tables = build_comparisons(root)
    output_dir = Path(output_dir)
    if check:
        for name, table in tables.items():
            compare_saved(table, output_dir / FILES[name])
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(output_dir / FILES[name], index=False)
    # Preserve the historical Bobby path solely as an exact compatibility view.
    # Fresh arbitrary output directories never rewrite a repository artifact.
    if output_dir.resolve() == (Path(root) / 'results' / 'shared').resolve():
        compatibility = Path(root) / 'results' / 'bobby' / 'model_comparison_random_integrated.csv'
        if check:
            compare_saved(tables['random'], compatibility)
        else:
            compatibility.parent.mkdir(parents=True, exist_ok=True)
            tables['random'].to_csv(compatibility, index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output-dir', type=Path, default=SHARED)
    parser.add_argument('--check', action='store_true', help='verify committed tables without writing')
    args = parser.parse_args()
    tables = run(args.output_dir, check=args.check)
    print('Verified' if args.check else 'Wrote', ', '.join(f'{name}: {len(t)} rows' for name, t in tables.items()))


if __name__ == '__main__':
    main()
