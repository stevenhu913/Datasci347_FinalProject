"""Retrospective contact-budget evaluation from existing held-out predictions.

No fitting, tuning or threshold selection occurs here. Every model ranks the
same historically contacted records, breaking score ties by ascending row ID.
"""
import argparse
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..validation import validate_predictions
from .integration import compare_saved, load_root_manifest

RESULTS = ROOT / 'results' / 'bobby' / 'targeting'
REPORT = ROOT / 'reports' / 'targeting_results.md'
DEFAULT_BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)
PREDICTION_SOURCES = {
    'lr_precall': 'results/steven/logistic_predictions.csv',
    'rf_no_duration': 'results/andy/rf_no_duration_random_no_duration_predictions.csv',
    'xgb_no_duration': 'results/lucas/random/xgb_no_duration_random_no_duration_predictions.csv',
}
OVERLAP_FILE = 'call_list_overlap.csv'
OVERLAP_PAIRS = (
    ('rf_no_duration', 'xgb_no_duration'),
    ('lr_precall', 'rf_no_duration'),
    ('lr_precall', 'lr_conservative'),
)
METHOD_NAMES = {'random_expected': 'Random selection (expected)',
                'lr_precall': 'Logistic regression', 'rf_no_duration': 'Random Forest',
                'xgb_no_duration': 'XGBoost'}
BUDGET_COLUMNS = ['budget_fraction', 'n_selected', 'actual_budget_fraction', 'method_id',
                  'method', 'n_test', 'n_positive', 'subscribers_selected', 'precision',
                  'capture_rate', 'expected_random_subscribers', 'lift', 'protocol',
                  'feature_set']


def contact_count(budget, n_records):
    """Ceil(budget*n), using decimal text to avoid floating-point boundary drift."""
    value = Decimal(str(budget))
    if not value.is_finite() or value <= 0 or value > 1 or n_records < 1:
        raise ValueError('Budget must be in (0, 1] with a positive record count')
    return int((value * n_records).to_integral_value(rounding=ROUND_CEILING))


def rank_predictions(predictions):
    """Rank one model; labels are validated but never used in ordering or ties."""
    needed = ['row_id', 'true_label', 'predicted_probability']
    if not set(needed).issubset(predictions) or predictions.empty:
        raise ValueError('A nonempty identified prediction group is required')
    if predictions[needed].isna().any().any() or not predictions.row_id.is_unique:
        raise ValueError('Missing or duplicate identified predictions')
    if not predictions.row_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Row IDs must be nonempty strings')
    probabilities = pd.to_numeric(predictions.predicted_probability, errors='raise')
    if not np.isfinite(probabilities).all() or not probabilities.between(0, 1).all():
        raise ValueError('Invalid prediction probabilities')
    if not predictions.true_label.isin([0, 1]).all():
        raise ValueError('Outcomes must be binary')
    return (predictions.assign(predicted_probability=probabilities)
            .sort_values(['predicted_probability', 'row_id'], ascending=[False, True], kind='stable')
            .reset_index(drop=True))


def load_targeting_predictions(root=ROOT):
    root = Path(root)
    manifest = load_root_manifest(root)
    groups = []
    for model_id, source in PREDICTION_SOURCES.items():
        exported = pd.read_csv(root / source)
        # Steven's export intentionally also contains the baseline and duration diagnostic.
        expected = ['majority', 'lr_duration', 'lr_precall'] if model_id == 'lr_precall' else [model_id]
        validate_predictions(exported, manifest, 'random', 0.5, expected)
        groups.append(exported.loc[exported.model_id.eq(model_id)])
    predictions = pd.concat(groups, ignore_index=True)
    validate_predictions(predictions, manifest, 'random', 0.5, list(PREDICTION_SOURCES))
    return predictions, manifest


def analyze_budgets(predictions, manifest, budgets=DEFAULT_BUDGETS):
    """Return all prespecified budgets after strict shared-holdout validation."""
    validate_predictions(predictions, manifest, 'random', 0.5, list(PREDICTION_SOURCES))
    budgets = tuple(budgets)
    if not budgets or len({Decimal(str(b)) for b in budgets}) != len(budgets):
        raise ValueError('Supply distinct, nonempty contact budgets')
    ranked = {model_id: rank_predictions(predictions.loc[predictions.model_id.eq(model_id)])
              for model_id in PREDICTION_SOURCES}
    test = manifest.loc[manifest.random_partition.eq('test')]
    n, positives = len(test), int(test.y.sum())
    if positives == 0:
        raise ValueError('Capture and lift require observed subscribers')
    prevalence = positives / n
    rows = []
    for budget in budgets:
        k = contact_count(budget, n)
        expected = k * prevalence
        for method_id in METHOD_NAMES:
            observed = expected if method_id == 'random_expected' else int(ranked[method_id].true_label.iloc[:k].sum())
            precision = observed / k
            rows.append(dict(budget_fraction=float(budget), n_selected=k, actual_budget_fraction=k/n,
                             method_id=method_id, method=METHOD_NAMES[method_id], n_test=n,
                             n_positive=positives, subscribers_selected=observed, precision=precision,
                             capture_rate=observed/positives, expected_random_subscribers=expected,
                             lift=precision/prevalence, protocol='random', feature_set='no_duration'))
    return pd.DataFrame(rows, columns=BUDGET_COLUMNS)


def analyze_overlap(predictions, reduced, manifest):
    """Partition each pair of top-decile lists by record ID on one random holdout."""
    validate_predictions(predictions, manifest, model_ids=list(PREDICTION_SOURCES))
    validate_predictions(reduced, manifest, model_ids=['lr_conservative'])
    test = manifest.loc[manifest.random_partition.eq('test')]
    k = contact_count(0.10, len(test))
    subscribers = set(test.loc[test.y.eq(1), 'row_id'])
    lists = {model: set(rank_predictions(group).head(k).row_id)
             for model, group in pd.concat([predictions, reduced]).groupby('model_id')}
    rows = []
    for a, b in OVERLAP_PAIRS:
        shared = lists[a] & lists[b]
        only_a, only_b = lists[a] - lists[b], lists[b] - lists[a]
        rows.append(dict(model_a=a, model_b=b, n_selected=k,
                         shared=len(shared), overlap_pct=100 * len(shared) / k,
                         only_a=len(only_a), only_b=len(only_b),
                         subscribers_shared=len(shared & subscribers),
                         subscribers_only_a=len(only_a & subscribers),
                         subscribers_only_b=len(only_b & subscribers)))
    return pd.DataFrame(rows)


def analysis_metadata(root, manifest):
    root = Path(root)
    files = sorted(set(PREDICTION_SOURCES.values()) | {'results/shared/split_manifest.csv'})
    test = manifest.loc[manifest.random_partition.eq('test')]
    return dict(protocol='random', feature_set='no_duration', n_test=len(test), n_positive=int(test.y.sum()),
                budgets=list(DEFAULT_BUDGETS), budget_rounding='ceil(budget_fraction * n_test)',
                tie_break='predicted_probability descending, row_id ascending; never outcome labels',
                threshold_validation='saved binary labels must equal probability > 0.5; ranking uses scores',
                random_baseline='expected subscribers = n_selected * n_positive / n_test',
                interpretation='retrospective concentration among historically contacted records; not causal marketing lift',
                source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files})


def make_figures(predictions, table, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'lr_precall': '#A89B86', 'rf_no_duration': '#74866B', 'xgb_no_duration': '#C47F59'}
    figures = Path(output_dir) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 11, 'axes.titleweight': 'bold'}):
        fig, ax = plt.subplots(figsize=(7.5, 4.8), layout='constrained')
        for model_id, color in colors.items():
            ranked = rank_predictions(predictions.loc[predictions.model_id.eq(model_id)])
            x = np.arange(len(ranked) + 1) / len(ranked)
            gains = np.r_[0, ranked.true_label.cumsum().to_numpy()] / ranked.true_label.sum()
            ax.plot(x, gains, label=METHOD_NAMES[model_id], color=color, linewidth=2)
        ax.plot([0, 1], [0, 1], '--', color='#777777', label='Random selection (expected)')
        ax.set(xlabel='Fraction of historical test records selected',
               ylabel='Fraction of observed subscribers captured', xlim=(0, 1), ylim=(0, 1),
               title='Cumulative gains from duration-free held-out scores')
        ax.legend(frameon=False, loc='lower right')
        ax.grid(alpha=.18)
        fig.savefig(figures / 'cumulative_gains.png', dpi=180)
        plt.close(fig)

        ten = table.loc[table.budget_fraction.eq(0.1)].set_index('method_id').loc[list(METHOD_NAMES)]
        fig, ax = plt.subplots(figsize=(7.5, 4.8), layout='constrained')
        values = ten.subscribers_selected.to_numpy()
        bars = ax.bar(['Random\n(expected)', 'Logistic\nregression', 'Random\nForest', 'XGBoost'], values,
                      color=['#B8B2A8', *colors.values()], width=.62)
        for i, (bar, value) in enumerate(zip(bars, values)):
            ax.text(bar.get_x()+bar.get_width()/2, value+7,
                    f'{value:.1f}' if i == 0 else str(int(value)), ha='center', fontsize=12, fontweight='bold')
        ax.set(ylabel='Observed subscribers in the selected records', ylim=(0, max(values)*1.18),
               title=f'Same contact budget: {int(ten.n_selected.iloc[0]):,} of {int(ten.n_test.iloc[0]):,} records')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        fig.savefig(figures / 'targeting_10_percent.png', dpi=180)
        plt.close(fig)


def report_text(table, output_dir=RESULTS, report_path=REPORT, root=ROOT):
    """Link to the artifacts actually generated, relative to the chosen report."""
    output_dir, report_path, root = Path(output_dir), Path(report_path), Path(root)

    def link(path):
        return Path(os.path.relpath(Path(path).resolve(), report_path.resolve().parent)).as_posix()

    lines = ['# Customer targeting under fixed contact budgets', '',
        'Bobby Hu', '',
        '## Ranking contacts', '',
        'We ranked the same 8,238 contacts by each model’s predicted probability of subscription. '
        'All three models excluded call duration. Of these contacts, 928 subscribed.', '',
        'We took the top 5%, 10%, 20%, 30% and 50% of each list, rounding the number of contacts up '
        'and breaking ties by ascending row ID. At 10%, for example, we have room for 824 calls. '
        'A random list of that size would contain 824 × 928 / 8,238 ≈ 93 subscribers on average.', '',
        'Precision tells us what fraction of the list subscribed. Capture tells us what fraction of '
        'all 928 subscribers made the list. Lift divides precision by the overall subscription rate.', '',
        '## Results', '',
        '| Budget | Records selected | Method | Subscribers selected | Precision | Capture | Expected random | Lift |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for row in table.itertuples(index=False):
        observed = f'{row.subscribers_selected:.1f}' if row.method_id == 'random_expected' else f'{row.subscribers_selected:.0f}'
        lines.append(f'| {row.budget_fraction:.0%} | {row.n_selected:,} | {row.method} | {observed} | '
                     f'{row.precision:.2%} | {row.capture_rate:.2%} | {row.expected_random_subscribers:.1f} | {row.lift:.2f}× |')
    ten = table.loc[table.budget_fraction.eq(.1)].set_index('method_id')
    twenty = table.loc[table.budget_fraction.eq(.2)].set_index('method_id')
    rf = ten.loc['rf_no_duration']
    thirty = table.loc[table.budget_fraction.eq(.3)].set_index('method_id')
    lines += ['', f'Of the 824 contacts Random Forest picked, {rf.subscribers_selected:.0f} subscribed '
              f'({rf.precision:.2%}). That list included {rf.capture_rate:.2%} of all subscribers. '
              f'Doubling the list to 1,648 contacts added '
              f'{twenty.loc["rf_no_duration", "subscribers_selected"] - rf.subscribers_selected:.0f} more.', '',
              f'At 10%, Random Forest and XGBoost picked {rf.subscribers_selected:.0f} and '
              f'{ten.loc["xgb_no_duration", "subscribers_selected"]:.0f} subscribers respectively. '
              f'At 30%, the counts were {thirty.loc["rf_no_duration", "subscribers_selected"]:.0f} and '
              f'{thirty.loc["xgb_no_duration", "subscribers_selected"]:.0f}. '
              'We have only one random test set and no uncertainty intervals for these counts.', '',
              '## Comparing the top 10% lists', '',
              f'The [overlap table]({link(output_dir / OVERLAP_FILE)}) compares pairs of lists, including '
              'a separate logistic regression restricted to ten customer and history fields. We matched records '
              'by row ID and divided the shared count by the size of one list. The last three columns count '
              'subscribers on both lists, on A alone and on B alone. Each subscribed record counts once per pair.', '',
              f'![Cumulative gains]({link(output_dir / "figures/cumulative_gains.png")})', '',
              f'![10% contact-budget comparison]({link(output_dir / "figures/targeting_10_percent.png")})', '',
              '## Validation and reproduction', '',
              'We checked each set of predictions against the same test rows and outcomes. '
              'The checks cover duplicate IDs, split membership, sample size, valid probabilities and '
              'labels at the 0.5 cutoff. We used the probabilities to rank contacts. '
              'For file hashes and tie rules, see '
              f'[analysis_metadata.json]({link(output_dir / "analysis_metadata.json")}).', '',
              '```bash', 'python -m src.bobby.targeting --check',
              'python -m src.bobby.targeting --output-dir tmp/targeting-reproduction --report-path tmp/targeting-reproduction.md',
              '```', '',
              f'[All budget results]({link(output_dir / "targeting_budget_results.csv")}) · '
              f'[Python code]({link(root / "src/bobby/targeting.py")})', '',
              '## Testing a new calling policy', '',
              'The bank contacted everyone in these data. High lift is not evidence that calling caused '
              'extra subscriptions. To measure that effect, the bank could randomly hold back some contacts '
              'on the ranked list and compare subscription rates. It would need customer IDs to avoid '
              'assigning the same person to both groups and a record of which inputs were available before each call.', '']
    return '\n'.join(lines)


def run(output_dir=RESULTS, report_path=REPORT, root=ROOT, check=False):
    predictions, manifest = load_targeting_predictions(root)
    table = analyze_budgets(predictions, manifest)
    reduced = pd.read_csv(Path(root) / 'results/steven/sensitivity/predictions.csv')
    overlap = analyze_overlap(predictions, reduced, manifest)
    metadata = analysis_metadata(root, manifest)
    output_dir, report_path = Path(output_dir), Path(report_path)
    if check:
        compare_saved(table, output_dir / 'targeting_budget_results.csv')
        compare_saved(overlap, output_dir / OVERLAP_FILE)
        if json.loads((output_dir / 'analysis_metadata.json').read_text()) != metadata:
            raise ValueError('Targeting source hashes or design metadata disagree')
        for name in ['cumulative_gains.png', 'targeting_10_percent.png']:
            image = output_dir / 'figures' / name
            if not image.is_file() or image.stat().st_size < 1000:
                raise ValueError(f'Missing or empty targeting figure: {image}')
        if report_path.read_text() != report_text(table, output_dir, report_path, root):
            raise ValueError('Targeting report is stale')
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_dir / 'targeting_budget_results.csv', index=False)
        overlap.to_csv(output_dir / OVERLAP_FILE, index=False)
        (output_dir / 'analysis_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        make_figures(predictions, table, output_dir)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text(table, output_dir, report_path, root))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output-dir', type=Path, default=RESULTS)
    parser.add_argument('--report-path', type=Path, default=REPORT)
    parser.add_argument('--check', action='store_true', help='recompute and verify artifacts without writing')
    args = parser.parse_args()
    table = run(args.output_dir, args.report_path, check=args.check)
    print(('Verified' if args.check else 'Wrote') + f' {len(table)} budget rows and {len(OVERLAP_PAIRS)} overlap comparisons')


if __name__ == '__main__':
    main()
