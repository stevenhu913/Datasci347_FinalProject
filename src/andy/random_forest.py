"""Train and evaluate a Random Forest on the shared Bank Marketing split."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from ..config import ROOT, SEED, SHARED
from ..evaluation import evaluate, prediction_frame, summarize_cv
from ..experiment import combine_results, export_result, load_experiment, result_row
from ..preprocessing import make_preprocessor

THRESHOLD = 0.5
BASELINE = dict(n_estimators=100, max_features='sqrt', max_depth=None, min_samples_leaf=1)
EXPANDED = dict(n_estimators=[100, 300], max_features=['sqrt', 0.5],
                max_depth=[8, 16, None], min_samples_leaf=[1, 5, 10])
CV_METRICS = ('classification_error', 'average_precision', 'roc_auc', 'precision', 'recall')
RESULTS = ROOT / 'results' / 'andy'


def fit_forest(X, y, parameters, jobs, *, include_duration=False, class_weight=None):
    forest = RandomForestClassifier(
        **parameters, criterion='gini', bootstrap=True, random_state=SEED,
        class_weight=class_weight, n_jobs=jobs,
    )
    model = Pipeline([
        ('preprocess', make_preprocessor(include_duration)),
        ('model', forest),
    ])
    model.fit(X, y)
    # Sum tree probabilities in a fixed order so numerical ties are reproducible.
    forest.n_jobs = 1
    return model


def cross_validate(experiment, parameters, jobs, *, class_weight=None, folds=None):
    """Fit fresh pipelines using only positions within the training partition."""
    X, y = experiment['X_train'], experiment['y_train']
    include_duration = experiment['feature_set'] == 'full'
    rows = []
    for fold, (fit, valid) in enumerate(experiment['cv']):
        if folds is not None and fold not in folds:
            continue
        start = perf_counter()
        model = fit_forest(X.iloc[fit], y.iloc[fit], parameters, jobs,
                           include_duration=include_duration, class_weight=class_weight)
        probabilities = model.predict_proba(X.iloc[valid])[:, 1]
        scores = evaluate(y.iloc[valid], probabilities, THRESHOLD)
        rows.append(dict(fold=fold, n_fit=len(fit), n_validation=len(valid),
                         seconds=perf_counter() - start,
                         **{metric: scores[metric] for metric in CV_METRICS}))
    return pd.DataFrame(rows)


def benchmark(jobs):
    """Measure baseline CV and representative timings across the grids on fold zero."""
    experiment = load_experiment('random', 'no_duration')
    baseline = cross_validate(experiment, BASELINE, jobs)
    assert len(baseline) == 5 and baseline.n_validation.eq(6590).all()
    print('Untuned training CV:', summarize_cv(baseline, CV_METRICS), flush=True)
    probes = [
        BASELINE,
        dict(n_estimators=100, max_features='sqrt', max_depth=8, min_samples_leaf=10),
        dict(n_estimators=100, max_features=0.5, max_depth=16, min_samples_leaf=5),
        dict(n_estimators=300, max_features='sqrt', max_depth=16, min_samples_leaf=5),
        dict(n_estimators=300, max_features=0.5, max_depth=8, min_samples_leaf=10),
        dict(n_estimators=300, max_features=0.5, max_depth=None, min_samples_leaf=1),
    ]
    print(f'Baseline five-fold wall time: {baseline.seconds.sum():.3f}s', flush=True)
    for parameters in probes:
        result = cross_validate(experiment, parameters, jobs, folds=[0])
        print(json.dumps({**parameters, 'fold': 0, 'seconds': result.seconds.iloc[0]}),
              flush=True)


def tune(experiment, jobs):
    configurations = list(ParameterGrid(EXPANDED))
    baseline_id = configurations.index(BASELINE)
    order = [baseline_id] + [i for i in range(len(configurations)) if i != baseline_id]
    folds, summaries = {}, []
    for grid_id in order:
        parameters = configurations[grid_id]
        scores = cross_validate(experiment, parameters, jobs)
        folds[grid_id] = scores.assign(grid_id=grid_id)
        summaries.append(dict(grid_id=grid_id, **parameters,
                              seconds=scores.seconds.sum(), **summarize_cv(scores, CV_METRICS)))
        print(f'Grid {len(summaries)}/{len(order)}: {parameters} '
              f'AP={scores.average_precision.mean():.5f}, {scores.seconds.sum():.2f}s',
              flush=True)

    def rank(row):
        depth = float('inf') if row['max_depth'] is None else row['max_depth']
        return (-row['average_precision_mean'], depth, row['n_estimators'],
                -row['min_samples_leaf'], row['max_features'] != 'sqrt')

    summaries.sort(key=rank)
    best_id = summaries[0]['grid_id']
    summary = pd.DataFrame(summaries).assign(
        is_baseline=lambda table: table.grid_id.eq(baseline_id),
        is_selected=lambda table: table.grid_id.eq(best_id),
    )
    return configurations[best_id], folds[best_id], folds[baseline_id], pd.concat(
        folds.values(), ignore_index=True,
    ), summary


def compare_weights(experiment, parameters, unweighted, jobs):
    balanced = cross_validate(experiment, parameters, jobs, class_weight='balanced')
    columns = list(CV_METRICS)
    paired = balanced.set_index('fold')[columns] - unweighted.set_index('fold')[columns]
    ap_gain = float(paired.average_precision.mean())
    auc_gain = float(paired.roc_auc.mean())
    ap_folds_won = int(paired.average_precision.gt(0).sum())
    use_balanced = ap_gain >= 0.005 and ap_folds_won >= 4 and auc_gain >= -0.005
    weighting = pd.concat([
        unweighted.drop(columns='grid_id').assign(weighting='unweighted'),
        balanced.assign(weighting='balanced'),
    ], ignore_index=True)
    decision = dict(
        class_weight='balanced' if use_balanced else None,
        rule='Use balanced only if mean AP gains at least 0.005, AP improves on at least '
             '4 of 5 folds, and mean ROC-AUC falls by no more than 0.005.',
        mean_ap_gain=ap_gain, mean_roc_auc_gain=auc_gain, ap_folds_won=ap_folds_won,
    )
    return weighting, decision, balanced if use_balanced else unweighted


def fit_for_test(experiment, parameters, jobs, class_weight=None):
    return fit_forest(experiment['X_train'], experiment['y_train'], parameters, jobs,
                      include_duration=experiment['feature_set'] == 'full',
                      class_weight=class_weight)


def describe_model(model, parameters):
    return dict(**parameters, class_weight=model['model'].class_weight,
                criterion='gini', bootstrap=True, random_state=SEED)


def evaluate_secondary(experiment, model, scores, model_id, name, parameters):
    """Get a shared-schema result row without exporting a secondary prediction file."""
    heldout = prediction_frame(
        experiment['test_ids'], experiment['y_test'],
        model.predict_proba(experiment['X_test'])[:, 1], model_id, 'random_test', THRESHOLD,
    )
    train = evaluate(experiment['y_train'], model.predict_proba(experiment['X_train'])[:, 1],
                     THRESHOLD)
    return result_row(
        experiment, heldout, model_id=model_id, model_name=name,
        selected_hyperparameters=describe_model(model, parameters),
        train_classification_error=train['classification_error'],
        cv_metrics=scores, threshold=THRESHOLD,
    )


def feature_importance(model):
    """Sum transformed-column impurity importances by their source variable."""
    preprocessor = model['preprocess']
    columns = preprocessor.get_feature_names_out()
    original = np.empty(len(columns), dtype=object)
    blocks = preprocessor.output_indices_
    original[blocks['numeric']] = list(preprocessor.transformers_[0][2])
    original[blocks['pdays']] = 'pdays'
    encoder = preprocessor.named_transformers_['categorical']
    original[blocks['categorical']] = [
        name
        for name, levels, drop in zip(encoder.feature_names_in_, encoder.categories_,
                                      encoder.drop_idx_, strict=True)
        for _ in range(len(levels) - int(drop is not None))
    ]
    encoded = pd.DataFrame(dict(transformed_feature=columns, feature=original,
                                importance=model['model'].feature_importances_))
    grouped = (encoded.groupby('feature', as_index=False)
               .agg(importance=('importance', 'sum'), columns=('importance', 'size'))
               .sort_values(['importance', 'feature'], ascending=[False, True]))
    return encoded, grouped


def make_figures(output, primary_predictions, importance, comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    figures = output / 'figures'
    figures.mkdir()
    baseline = pd.read_csv(ROOT / 'results' / 'steven' / 'logistic_predictions.csv')
    logistic = baseline.loc[baseline.model_id.eq('lr_precall')]
    logistic = primary_predictions[['row_id']].merge(logistic, on='row_id', validate='one_to_one')
    np.testing.assert_array_equal(logistic.true_label, primary_predictions.true_label)

    fig, ax = plt.subplots(figsize=(7, 4.4), layout='constrained')
    for predictions, name, color in [(primary_predictions, 'Random Forest', '#075d76'),
                                     (logistic, 'Logistic regression', '#ad4b2d')]:
        y, p = predictions.true_label, predictions.predicted_probability
        precision, recall, _ = precision_recall_curve(y, p)
        ap = evaluate(y, p, THRESHOLD)['average_precision']
        ax.step(recall, precision, where='post', color=color, label=f'{name} (AP {ap:.3f})')
    prevalence = primary_predictions.true_label.mean()
    ax.axhline(prevalence, color='#666666', linestyle='--',
               label=f'Positive fraction ({prevalence:.3f})')
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02),
           title='Duration-free models on the shared random holdout')
    ax.legend(loc='upper right', frameon=False)
    fig.savefig(figures / 'precision_recall.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.2), layout='constrained')
    top = importance.head(12).iloc[::-1]
    ax.barh(top.feature.str.replace('_', ' '), top.importance, color='#075d76')
    ax.set(xlabel='Share of total impurity decrease', title='Top 12 Random Forest features')
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(figures / 'feature_importance.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.4), layout='constrained')
    results = comparison.set_index('model_id').average_precision
    x = np.arange(2)
    for offset, ids, label, color in [
        (-0.18, ['rf_no_duration', 'lr_precall'], 'Without duration', '#075d76'),
        (0.18, ['rf_duration', 'lr_duration'], 'With duration (diagnostic)', '#ad4b2d'),
    ]:
        bars = ax.bar(x + offset, results.loc[ids], width=0.36, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.set(xticks=x, xticklabels=['Random Forest', 'Logistic regression'], ylim=(0, 1),
           ylabel='Average precision', title='Call duration sensitivity on the random holdout')
    ax.legend(frameon=False, loc='upper right')
    fig.savefig(figures / 'duration_sensitivity.png', dpi=170)
    plt.close(fig)


def run(output, jobs):
    output.mkdir(parents=True)
    start = perf_counter()
    experiment = load_experiment('random', 'no_duration')

    parameters, selected, baseline, fold_scores, cv_summary = tune(experiment, jobs)
    weighting, decision, primary_cv = compare_weights(experiment, parameters, selected, jobs)
    selection = dict(
        protocol='random', feature_set='no_duration', threshold=THRESHOLD, seed=SEED,
        grid=EXPANDED, baseline=BASELINE, selected_parameters=parameters,
        selection_metric='mean training-CV average precision',
        tie_break='shallower depth, then fewer trees, larger leaves, and sqrt candidate count',
        weighting=decision, jobs=jobs, prediction_jobs=1, python=platform.python_version(),
        sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
    )
    # Persist the training-only selection before any holdout prediction.
    (output / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    print(f'Training selection locked: {parameters}, {decision}', flush=True)
    weighting.to_csv(output / 'weighting_cv.csv', index=False)
    fold_scores.to_csv(output / 'tuning_folds.csv', index=False)
    cv_summary.to_csv(output / 'tuning_summary.csv', index=False)

    primary = fit_for_test(experiment, parameters, jobs, decision['class_weight'])
    predictions, primary_result = export_result(
        experiment, primary, primary_cv, model_id='rf_no_duration',
        model_name='Random Forest without duration',
        selected_hyperparameters=describe_model(primary, parameters),
        output_directory=output, threshold=THRESHOLD,
    )
    untuned = fit_for_test(experiment, BASELINE, jobs)
    baseline_result = evaluate_secondary(experiment, untuned, baseline, 'rf_baseline',
                                        'Untuned Random Forest without duration', BASELINE)
    full = load_experiment('random', 'full')
    np.testing.assert_array_equal(full['test_ids'], experiment['test_ids'])
    np.testing.assert_array_equal(full['y_test'], experiment['y_test'])
    duration_cv = cross_validate(full, parameters, jobs, class_weight=decision['class_weight'])
    duration_cv.to_csv(output / 'duration_cv.csv', index=False)
    duration_model = fit_for_test(full, parameters, jobs, decision['class_weight'])
    duration_result = evaluate_secondary(full, duration_model, duration_cv, 'rf_duration',
                                         'Random Forest with duration (diagnostic)', parameters)
    encoded, importance = feature_importance(primary)
    encoded.to_csv(output / 'feature_importance_encoded.csv', index=False)
    importance.to_csv(output / 'feature_importance.csv', index=False)

    # Rebuild LR references from Steven's current saved outputs. The final shared
    # comparison has a richer canonical schema and deliberately excludes duration.
    from ..bobby.integration import logistic_result_rows
    shared = logistic_result_rows()
    reference = shared.loc[shared.model_id.isin(['majority', 'lr_precall', 'lr_duration'])]
    comparison = combine_results(
        [reference, baseline_result, primary_result, duration_result], protocol='random',
    )
    comparison.to_csv(output / 'comparison.csv', index=False)
    make_figures(output, predictions, importance, comparison)
    timings = dict(grid_seconds=float(fold_scores.seconds.sum()),
                   weighting_seconds=float(weighting.loc[weighting.weighting.eq('balanced'),
                                                         'seconds'].sum()),
                   duration_cv_seconds=float(duration_cv.seconds.sum()),
                   total_seconds=perf_counter() - start)
    (output / 'timings.json').write_text(json.dumps(timings, indent=2) + '\n')
    print(f'Completed in {timings["total_seconds"]:.1f}s.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=RESULTS,
                        help='new directory for results (default: results/andy)')
    parser.add_argument('--jobs', type=int, default=4, help='parallel workers per forest')
    parser.add_argument('--benchmark', action='store_true',
                        help='measure the untuned baseline and representative grid fits')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be at least 1')
    if args.benchmark:
        benchmark(args.jobs)
    else:
        run(args.output_dir, args.jobs)


if __name__ == '__main__':
    main()
