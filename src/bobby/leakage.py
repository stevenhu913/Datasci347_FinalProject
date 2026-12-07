"""Feature-ablation leakage analysis using lecture methods only.

`duration` (length of the last call) is recorded only after a call ends, yet it is
part of the UCI inputs. Each model family is fitted with `duration` included and
excluded and scored on the shared random test set. Every step uses DATASCI 347
lecture methods:

* hyperparameters chosen by minimum 5-fold training CV classification error,
  separately for each model and feature set (Lecture 7);
* test classification error rate and the always-"no" baseline (Lecture 3);
* confusion tables (Lectures 6 and 12);
* bootstrap standard errors with the ``boot_SE`` recipe, shown as +/- 1 SE (Lectures 8, 7);
* out-of-bag (OOB) error and Gini variable importance (Lectures 13-14).

The teammates selected their published models by CV average precision, which is
not a lecture method. Their CV fold results also record classification error, so
the duration-excluded selections are read from them; the duration-included random
forest was never tuned, so its grid (Andy's grid) is run here once and saved.
A consistency check reports the same ablation for the teammates' published models.

"Duration excluded" is not the same as verified pre-call: other inputs still need
an as-of availability audit.

Run from the repository root (``--retune`` reruns the forest grid, ~5 minutes)::

    python -m src.bobby.leakage
"""
import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from ..config import ROOT, SEED, SHARED
from ..data import load_manifest
from ..evaluation import evaluate, prediction_frame
from ..experiment import combine_results, load_experiment, load_predictions
from ..preprocessing import make_pipeline, make_preprocessor

RESULTS = ROOT / 'results' / 'bobby'
STEVEN = ROOT / 'results' / 'steven'
ANDY = ROOT / 'results' / 'andy'
THRESHOLD = 0.5
N_BOOT = 1000
WITHOUT_COLOR, WITH_COLOR = '#0a7499', '#ad4b2d'  # validated palette

# (model id, model family, feature set) for the four lecture-selected models.
MODELS = [('lr_excluded', 'Logistic regression', 'no_duration'),
          ('lr_included', 'Logistic regression', 'full'),
          ('rf_excluded', 'Random forest', 'no_duration'),
          ('rf_included', 'Random forest', 'full')]
FAMILIES = {
    'Logistic regression': dict(without='lr_excluded', with_='lr_included'),
    'Random forest': dict(without='rf_excluded', with_='rf_included'),
}
# The teammates' published (CV-AP-selected) models, used only for a consistency check.
TEAM_FAMILIES = {
    'Logistic regression': dict(without='lr_precall', with_='lr_duration'),
    'Random forest': dict(without='rf_no_duration', with_='rf_duration'),
}
METRICS = {  # metric -> (label, lower is better, course source)
    'classification_error': ('Test classification error', True, 'Lecture 3'),
    'cv_error_mean': ('Training 5-fold CV error (selected setting)', True, 'Lecture 7'),
    'oob_error': ('Out-of-bag error', True, 'Lecture 13'),
    'tp': ('Subscribers caught (true positives, of 928)', False, 'Confusion table, Lectures 6 and 12'),
    'fp': ('False positives (non-subscribers predicted "yes")', True, 'Confusion table, Lectures 6 and 12'),
}
RF_GRID = dict(n_estimators=[100, 300], max_features=['sqrt', 0.5],
               max_depth=[8, 16, None], min_samples_leaf=[1, 5, 10])  # Andy's grid
TOLERANCE = 0.01  # refit vs. published test error / recall (platform floating point)


# ------------------------------------------------------------------ selection (L7)
def _simplicity(row):
    """Andy's tie-break: shallower depth, fewer trees, larger leaves, sqrt first."""
    depth = float('inf') if pd.isna(row['max_depth']) else row['max_depth']
    return (depth, row['n_estimators'], -row['min_samples_leaf'], row['max_features'] != 'sqrt')


def _forest_parameters(row):
    return dict(n_estimators=int(row['n_estimators']),
                max_features=row['max_features'] if row['max_features'] == 'sqrt' else float(row['max_features']),
                max_depth=None if pd.isna(row['max_depth']) else int(row['max_depth']),
                min_samples_leaf=int(row['min_samples_leaf']))


def tune_rf_included(output, jobs):
    """Andy's grid on the duration-included features, scored by 5-fold CV error."""
    from ..andy.random_forest import cross_validate
    experiment = load_experiment('random', 'full')
    rows = []
    for grid_id, parameters in enumerate(ParameterGrid(RF_GRID)):
        folds = cross_validate(experiment, parameters, jobs)
        rows.append(dict(grid_id=grid_id, **parameters,
                         cv_error_mean=folds.classification_error.mean(),
                         cv_error_sd=folds.classification_error.std(ddof=1)))
        print(f'rf_included grid {grid_id + 1}/36: {parameters} CV error {rows[-1]["cv_error_mean"]:.5f}', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'rf_included_cv_error_grid.csv', index=False)
    return table


def select_hyperparameters(output, jobs, retune=False):
    """Minimum mean 5-fold CV error for each model; exact ties favour the simpler setting."""
    rows, chosen = [], {}
    lr = pd.read_csv(STEVEN / 'logistic_cv_summary.csv')
    for model_id, source in [('lr_excluded', 'lr_precall'), ('lr_included', 'lr_duration')]:
        cand = lr[lr.model_id.eq(source)].assign(key=lambda t: t.cv_error_mean.round(12))
        best = cand.sort_values(['key', 'C']).iloc[0]
        chosen[model_id] = dict(C=float(best.C), cv_error_mean=float(best.cv_error_mean))
        rows += [dict(model_id=model_id, setting=f'C={c.C:g}', cv_error_mean=c.cv_error_mean,
                      cv_error_sd=c.cv_error_sd, selected=c.C == best.C) for c in cand.itertuples()]

    grids = {'rf_excluded': pd.read_csv(ANDY / 'tuning_summary.csv').rename(
        columns={'classification_error_mean': 'cv_error_mean', 'classification_error_sd': 'cv_error_sd'})}
    cached = output / 'rf_included_cv_error_grid.csv'
    grids['rf_included'] = (tune_rf_included(output, jobs) if retune or not cached.exists()
                            else pd.read_csv(cached))
    for model_id, grid in grids.items():
        grid = grid.assign(key=grid.cv_error_mean.round(12))
        order = sorted(grid.to_dict('records'), key=lambda r: (r['key'], _simplicity(r)))
        best = order[0]
        chosen[model_id] = dict(parameters=_forest_parameters(best), cv_error_mean=float(best['cv_error_mean']))
        for r in grid.to_dict('records'):
            p = _forest_parameters(r)
            rows.append(dict(model_id=model_id, cv_error_mean=r['cv_error_mean'], cv_error_sd=r['cv_error_sd'],
                             setting=', '.join(f'{k}={v}' for k, v in p.items()),
                             selected=p == chosen[model_id]['parameters']))
    return chosen, pd.DataFrame(rows)


# ---------------------------------------------------------------------- fitting
def fit_forest_with_oob(experiment, parameters, jobs):
    """Andy's forest specification plus ``oob_score=True`` (Lecture 13).

    OOB error is computed after fitting from each tree's unused rows, so it does
    not change the trees or their test predictions.
    """
    forest = RandomForestClassifier(**parameters, criterion='gini', bootstrap=True,
                                    random_state=SEED, n_jobs=jobs, oob_score=True)
    model = Pipeline([('preprocess', make_preprocessor(experiment['feature_set'] == 'full')),
                      ('model', forest)])
    model.fit(experiment['X_train'], experiment['y_train'])
    forest.n_jobs = 1  # fixed summation order, as in Andy's fit_forest
    return model


def fit_models(chosen, jobs):
    """Fit the four lecture-selected models on the training partition."""
    from ..andy.random_forest import feature_importance
    out = dict(probabilities={}, oob_error={}, importance={}, checks={})
    experiments = {fs: load_experiment('random', fs) for fs in ('no_duration', 'full')}
    for model_id, family, feature_set in MODELS:
        experiment = experiments[feature_set]
        if family == 'Logistic regression':
            model = make_pipeline(feature_set == 'full', chosen[model_id]['C'])
            model.fit(experiment['X_train'], experiment['y_train'])
        else:
            model = fit_forest_with_oob(experiment, chosen[model_id]['parameters'], jobs)
            oob_p = model['model'].oob_decision_function_[:, 1]
            out['oob_error'][model_id] = float(np.mean((oob_p > THRESHOLD) != experiment['y_train'].to_numpy()))
            out['importance'][model_id] = feature_importance(model)[1]
        out['probabilities'][model_id] = model.predict_proba(experiment['X_test'])[:, 1]
    out['experiments'] = experiments

    # Pipeline check: Steven's C = 1 models refit here must reproduce his saved scores.
    saved = pd.read_csv(STEVEN / 'logistic_predictions.csv')
    for source, feature_set in [('lr_precall', 'no_duration'), ('lr_duration', 'full')]:
        experiment = experiments[feature_set]
        p = make_pipeline(feature_set == 'full', 1.0).fit(experiment['X_train'], experiment['y_train']) \
            .predict_proba(experiment['X_test'])[:, 1]
        ref = saved[saved.model_id.eq(source)].set_index('row_id').predicted_probability.loc[experiment['test_ids']]
        out['checks'][f'{source}_refit_max_abs_diff'] = float(np.max(np.abs(p - ref.to_numpy())))
        out['checks'][f'{source}_refit_label_disagreements'] = int(np.sum((p > THRESHOLD) != (ref.to_numpy() > THRESHOLD)))
    # lbfgs stops at tol=1e-7, so linear-algebra differences between computers move
    # probabilities slightly; require < 0.001 and identical 0/1 predictions.
    if (max(v for k, v in out['checks'].items() if k.endswith('diff')) > 1e-3
            or sum(v for k, v in out['checks'].items() if k.endswith('disagreements')) > 0):
        raise RuntimeError(f'Logistic pipeline does not reproduce Steven\'s predictions: {out["checks"]}')
    return out


def prediction_table(fitted):
    frames = []
    for model_id, _, feature_set in MODELS:
        experiment = fitted['experiments'][feature_set]
        frames.append(prediction_frame(experiment['test_ids'], experiment['y_test'],
                                       fitted['probabilities'][model_id], model_id, 'random_test', THRESHOLD))
    return pd.concat(frames, ignore_index=True)


def load_all_predictions(manifest, predictions):
    """Test scores of the always-"no" classifier and the four models, on identical rows."""
    steven = load_predictions(STEVEN / 'logistic_predictions.csv', manifest=manifest,
                              model_ids=['majority', 'lr_duration', 'lr_precall'])
    majority = steven[steven.model_id.eq('majority')]
    long = pd.concat([majority, predictions], ignore_index=True)
    wide = long.pivot(index='row_id', columns='model_id', values='predicted_probability')
    labels = long.drop_duplicates('row_id').set_index('row_id').true_label.loc[wide.index]
    if wide.isna().any().any() or len(wide) != 8238:
        raise ValueError('Models were not scored on the identical random test rows')
    return wide, labels.astype(int)


# --------------------------------------------------------------- tables (L3, L6)
def confusion_tables(wide, y):
    """Lecture 6/12 confusion tables (predicted x truth) at threshold 0.5."""
    rows = []
    for model_id in ['majority'] + [m for m, _, _ in MODELS]:
        predicted = (wide[model_id] > THRESHOLD).astype(int)
        for p in (0, 1):
            for t in (0, 1):
                rows.append(dict(model_id=model_id, predicted=p, truth=t,
                                 count=int(((predicted == p) & (y == t)).sum())))
    return pd.DataFrame(rows)


def leakage_table(wide, y, oob_error, chosen):
    majority_error = float(np.mean((wide['majority'] > THRESHOLD) != y))
    rows = []
    for family, pair in FAMILIES.items():
        scores = {k: evaluate(y, wide[pair[k]], THRESHOLD) for k in ('without', 'with_')}
        for metric, (label, lower, source) in METRICS.items():
            if metric == 'oob_error':
                if pair['with_'] not in oob_error:
                    continue
                a, b = oob_error[pair['without']], oob_error[pair['with_']]
            elif metric == 'cv_error_mean':
                a, b = chosen[pair['without']]['cv_error_mean'], chosen[pair['with_']]['cv_error_mean']
            else:
                a, b = float(scores['without'][metric]), float(scores['with_'][metric])
            rows.append(dict(model_family=family, metric=metric, label=label, source=source,
                             without_duration=a, with_duration=b, change=b - a,
                             relative_change_pct=100 * (b - a) / a))
        e_without = scores['without']['classification_error']
        e_with = scores['with_']['classification_error']
        rows.append(dict(model_family=family, metric='share_of_gain_lost',
                         label='Share of error reduction over always-"no" lost when duration is excluded',
                         source='Lecture 3', without_duration=majority_error - e_without,
                         with_duration=majority_error - e_with, change=(e_without - e_with) / (majority_error - e_with),
                         relative_change_pct=np.nan))
    return pd.DataFrame(rows)


def team_model_check(manifest, y):
    """The same ablation for the teammates' published (CV-AP-selected) models."""
    steven = load_predictions(STEVEN / 'logistic_predictions.csv', manifest=manifest,
                              model_ids=['majority', 'lr_duration', 'lr_precall'])
    steven = steven[steven.model_id.ne('majority')]
    andy = load_predictions(ANDY / 'rf_no_duration_random_no_duration_predictions.csv',
                            manifest=manifest, model_ids=['rf_no_duration'])
    wide = pd.concat([steven, andy]).pivot(index='row_id', columns='model_id', values='predicted_probability')
    yy = y.loc[wide.index]
    published = pd.read_csv(ANDY / 'comparison.csv').set_index('model_id')
    rows = []
    for family, pair in TEAM_FAMILIES.items():
        def error(model_id):
            if model_id in wide:
                return float(np.mean((wide[model_id] > THRESHOLD) != yy))
            return float(published.loc[model_id, 'test_classification_error'])  # rf_duration: metrics only
        a, b = error(pair['without']), error(pair['with_'])
        rows.append(dict(model_family=family, without_model=pair['without'], with_model=pair['with_'],
                         selection='teammates: maximum CV average precision',
                         test_error_without=a, test_error_with=b, change=b - a))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap (L8)
def boot_SE(func, n, B=N_BOOT, seed=SEED):
    """Lecture 8 ``boot_SE``: resample rows with replacement, SE = sqrt(E[v^2] - E[v]^2).

    ``func(idx)`` may return a vector, as in the lecture's ``boot_OLS``.
    """
    rng = np.random.default_rng(seed)
    first_, second_ = 0, 0
    for _ in range(B):
        idx = rng.choice(n, n, replace=True)
        value = func(idx)
        first_ += value
        second_ += value ** 2
    return np.sqrt(second_ / B - (first_ / B) ** 2)


def bootstrap_summary(wide, y, n_boot=N_BOOT, seed=SEED):
    """Bootstrap SEs of each model's test error and of the error changes.

    The fitted models are held fixed and only test rows are resampled, so the SEs
    reflect test-sample variability, not refitting variability. Every quantity is
    computed on the same resampled rows in each draw.
    """
    yv = y.to_numpy()
    families = list(FAMILIES)
    wrong = {m: ((wide[m].to_numpy() > THRESHOLD) != yv).astype(float) for m, _, _ in MODELS}
    names = []
    for family in families:
        names += [('duration excluded', family), ('duration included', family),
                  ('change (included - excluded)', family)]
    names.append(('difference in change (RF - LR)', 'Random forest vs. logistic regression'))

    def quantities(idx):
        out, changes = [], []
        for family in families:
            pair = FAMILIES[family]
            a, b = wrong[pair['without']][idx].mean(), wrong[pair['with_']][idx].mean()
            out += [a, b, b - a]
            changes.append(b - a)
        out.append(changes[1] - changes[0])
        return np.array(out)

    estimate = quantities(np.arange(len(yv)))
    se = boot_SE(quantities, len(yv), B=n_boot, seed=seed)
    table = pd.DataFrame(names, columns=['quantity', 'model_family'])
    return table.assign(metric='classification_error', estimate=estimate, bootstrap_se=se,
                        estimate_in_se=estimate / se, n_boot=n_boot, seed=seed)


# ----------------------------------------------------------- importance (L13)
def importance_table(importance):
    a = importance['rf_excluded'].set_index('feature').importance.rename('duration_excluded')
    b = importance['rf_included'].set_index('feature').importance.rename('duration_included')
    table = pd.concat([a, b], axis=1).reset_index().rename(columns={'index': 'feature'})
    table['rank_duration_included'] = table.duration_included.rank(ascending=False, method='first').astype(int)
    return table.sort_values('rank_duration_included').reset_index(drop=True)


# --------------------------------------------------------------- integration
def integrated_comparison():
    """The teammates' completed random-split results in one validated table.

    This integrates teammates' published rows (which include their own metrics);
    the shared templates are not modified, so export adapters keep working.
    """
    andy = pd.read_csv(ANDY / 'comparison.csv')
    shared = pd.read_csv(SHARED / 'model_comparison_random.csv')
    for model_id in ['majority', 'lr_duration', 'lr_precall']:
        a = andy.set_index('model_id').loc[model_id]
        s = shared.set_index('model_id').loc[model_id]
        if not np.isclose(float(a.test_classification_error), float(s.test_classification_error), atol=1e-12):
            raise ValueError(f'{model_id} differs between Andy and shared tables')
    pending = shared.loc[shared.status.eq('pending') & ~shared.model_id.isin(andy.model_id)]
    return combine_results([andy, pending], protocol='random')


# ------------------------------------------------------------------- figures
def make_figures(output, y, boot, importance):
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#6b6b6b', 'axes.labelcolor': '#222222',
                         'xtick.color': '#444444', 'ytick.color': '#444444'})
    baseline = float(y.mean())

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    x = np.arange(len(FAMILIES))
    for offset, side, color, label in [(-0.19, 'duration excluded', WITHOUT_COLOR, 'Duration excluded'),
                                       (0.19, 'duration included', WITH_COLOR, 'Duration included (leaky)')]:
        sub = boot[boot.quantity == side].set_index('model_family').loc[list(FAMILIES)]
        pct = 100 * sub.estimate
        ax.bar(x + offset, pct, width=0.36, color=color, edgecolor='white', linewidth=2, label=label)
        ax.errorbar(x + offset, pct, yerr=100 * sub.bootstrap_se, fmt='none', ecolor='#333333',
                    elinewidth=1.2, capsize=4)
        for xi, value, se in zip(x + offset, pct, 100 * sub.bootstrap_se):
            ax.text(xi, value - se - 0.3, f'{value:.2f}%', ha='center', va='top', fontsize=10,
                    fontweight='bold', color='white')
    ax.axhline(100 * baseline, color='#8a8a8a', linestyle=':', linewidth=1.5,
               label=f'Always predict "no" ({100 * baseline:.1f}%)')
    ax.set_xticks(x, list(FAMILIES))
    ax.set_ylim(0, 14)
    ax.set_ylabel('Test classification error (%)')
    ax.set_title('Test classification error (lower is better)', loc='left', fontsize=11)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)
    fig.text(0.5, -0.06, 'Hyperparameters chosen by minimum 5-fold CV error (Lecture 7). Error bars: +/- 1 bootstrap SE\n'
             '(Lecture 8 boot_SE, B = 1,000, seed 347); fitted models held fixed, so SEs reflect test-sample variability only.',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout()
    fig.savefig(figures / 'leakage_inflation.png', dpi=170, bbox_inches='tight')
    plt.close(fig)

    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    colors = [WITH_COLOR if f == 'duration' else '#9aa3b5' for f in top.feature]
    ax.barh(top.feature.str.replace('_', ' '), top.duration_included, color=colors, height=0.6)
    for yi, value in enumerate(top.duration_included):
        ax.text(value + 0.004, yi, f'{value:.3f}', va='center', fontsize=9, color='#222222')
    ax.set_xlabel('Share of total Gini decrease (averaged over trees)')
    ax.set_title('Random forest, duration included: top 10 variables', loc='left', fontsize=11)
    ax.set_xlim(0, float(top.duration_included.max()) * 1.18)
    ax.grid(axis='x', color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures / 'variable_importance_duration.png', dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------- run
def run(output=RESULTS, jobs=4, n_boot=N_BOOT, retune=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    chosen, selection = select_hyperparameters(output, jobs, retune)
    selection.to_csv(output / 'cv_error_selection.csv', index=False)
    fitted = fit_models(chosen, jobs)
    prediction_table(fitted).to_csv(output / 'lecture_model_predictions.csv', index=False)
    predictions = load_predictions(output / 'lecture_model_predictions.csv', manifest=manifest,
                                   model_ids=[m for m, _, _ in MODELS])
    wide, y = load_all_predictions(manifest, predictions)

    table = leakage_table(wide, y, fitted['oob_error'], chosen)
    table.to_csv(output / 'leakage_table.csv', index=False)
    confusion_tables(wide, y).to_csv(output / 'confusion_tables.csv', index=False)
    boot = bootstrap_summary(wide, y, n_boot=n_boot)
    boot.to_csv(output / 'leakage_bootstrap.csv', index=False)
    importance = importance_table(fitted['importance'])
    importance.to_csv(output / 'variable_importance.csv', index=False)
    team_model_check(manifest, y).to_csv(output / 'team_model_check.csv', index=False)
    integrated_comparison().to_csv(output / 'model_comparison_random_integrated.csv', index=False)
    make_figures(output, y, boot, importance)

    verification = dict(
        selected={m: {k: v for k, v in c.items()} for m, c in chosen.items()},
        selection_rule='minimum mean 5-fold training CV classification error; exact ties favour '
                       'smaller C or the simpler forest (shallower, fewer trees, larger leaves, sqrt)',
        oob_error=fitted['oob_error'], pipeline_checks=fitted['checks'],
        n_test=int(len(y)), test_prevalence=float(y.mean()), n_boot=n_boot, seed=SEED,
        python=platform.python_version(), sklearn=sklearn.__version__,
        numpy=np.__version__, pandas=pd.__version__)
    (output / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    return table, boot


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output-dir', type=Path, default=RESULTS)
    parser.add_argument('--jobs', type=int, default=4, help='parallel workers per forest')
    parser.add_argument('--n-boot', type=int, default=N_BOOT)
    parser.add_argument('--retune', action='store_true', help='rerun the duration-included forest grid')
    args = parser.parse_args()
    table, boot = run(args.output_dir, args.jobs, args.n_boot, args.retune)
    with pd.option_context('display.width', 180, 'display.max_columns', 20):
        print(table.drop(columns='label').round(4).to_string(index=False))
        print(boot.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
