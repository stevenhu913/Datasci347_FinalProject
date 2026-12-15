"""Exploratory analysis of information availability at a fixed contact budget.

Leave the primary tables intact. Fit only the reduced-input logistic regression,
holding C at 1 (the setting selected on training folds in both original fits).
"""
import argparse
from pathlib import Path
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .bobby.targeting import contact_count, rank_predictions
from .config import ROOT, RESULTS
from .data import load_manifest
from .evaluation import evaluate, prediction_frame
from .experiment import load_experiment
from .preprocessing import make_pipeline
from .validation import validate_predictions

FEATURE_SET = 'conservative_precall_candidate'
REDUCED = 'lr_conservative'
OUTPUT = RESULTS / 'sensitivity'


def fit_reduced():
    exp = load_experiment('random', FEATURE_SET)
    model = make_pipeline(C=1, conservative=True)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(exp['X_train'], exp['y_train'])
        probabilities = model.predict_proba(exp['X_test'])[:, 1]
    return prediction_frame(exp['test_ids'], exp['y_test'], probabilities, REDUCED, 'random_test')


def compare(reduced):
    manifest = load_manifest()
    published = pd.read_csv(RESULTS / 'logistic_predictions.csv')
    validate_predictions(published, manifest, model_ids=['majority', 'lr_duration', 'lr_precall'])
    validate_predictions(reduced, manifest, model_ids=[REDUCED])
    settings = pd.read_csv(RESULTS / 'logistic_metrics.csv')
    rows = []
    for model_id, count in [('lr_duration', 20), ('lr_precall', 19), (REDUCED, 10)]:
        if model_id != REDUCED:
            selected = settings.loc[settings.model_id.eq(model_id) & settings.partition.eq('test'), 'C']
            if selected.tolist() != [1.0]:
                raise ValueError('Expected matched C=1 for all three logistic fits')
        scores = reduced if model_id == REDUCED else published.loc[published.model_id.eq(model_id)]
        metrics = evaluate(scores.true_label, scores.predicted_probability)
        k = contact_count(0.10, len(scores))
        ranked = rank_predictions(scores)
        hits = int(ranked.true_label.iloc[:k].sum())
        rows.append(dict(model_id=model_id, raw_inputs=count, C=1, roc_auc=metrics['roc_auc'],
                         average_precision=metrics['average_precision'], n_selected=k,
                         subscribers_selected=hits, precision_at_budget=hits/k,
                         capture=hits/scores.true_label.sum(), lift=(hits/k)/scores.true_label.mean()))
    return pd.DataFrame(rows)


def check_saved(output=OUTPUT):
    scores = pd.read_csv(output / 'predictions.csv')
    table = compare(scores)
    pd.testing.assert_frame_equal(pd.read_csv(output / 'comparison.csv'), table,
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'work/sensitivity',
                        help='New directory for the exploratory predictions and comparison')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Choose a new directory to avoid overwriting existing results')
    scores = fit_reduced()
    table = compare(scores)
    args.output_dir.mkdir(parents=True)
    scores.to_csv(args.output_dir / 'predictions.csv', index=False)
    table.to_csv(args.output_dir / 'comparison.csv', index=False)
    print(check_saved(args.output_dir).to_string(index=False))


if __name__ == '__main__':
    main()
