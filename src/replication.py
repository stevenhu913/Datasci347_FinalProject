"""Show refit results separately from the historical report in a full-run copy."""
from pathlib import Path

import pandas as pd

from .bobby.targeting import OVERLAP_FILE


def primary_table(root):
    results = pd.read_csv(Path(root) / 'results/shared/model_comparison_random.csv').set_index('model_id')
    lines = ['| Model | ROC-AUC | AP | Test error | Recall at 0.5 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for key, name in [('majority', 'Always no'), ('lr_precall', 'Logistic regression'),
                      ('rf_no_duration', 'Random Forest'), ('xgb_no_duration', 'XGBoost')]:
        row = results.loc[key]
        lines.append(f'| {name} | {row.roc_auc:.4f} | {row.average_precision:.4f} | '
                     f'{row.test_classification_error:.2%} | {row.recall:.2%} |')
    return '\n'.join(lines)


def overlap_table(root):
    """Format the current run's counts, including hits on each exclusive list."""
    table = pd.read_csv(Path(root) / 'results/bobby/targeting' / OVERLAP_FILE)
    names = {'rf_no_duration': 'Random Forest', 'xgb_no_duration': 'XGBoost',
             'lr_precall': 'Logistic (19)', 'lr_conservative': 'Logistic (10)'}
    lines = ['| Model A | Model B | Shared records | Overlap | Only A | Only B |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in table.itertuples(index=False):
        lines.append(f'| {names[row.model_a]} | {names[row.model_b]} | '
                     f'{row.shared} ({row.subscribers_shared}) | {row.overlap_pct:.2f}% | '
                     f'{row.only_a} ({row.subscribers_only_a}) | {row.only_b} ({row.subscribers_only_b}) |')
    return '\n'.join(lines)


def document_refit(source, project):
    """Verify the published table and show both runs without editing the source."""
    source, project = Path(source), Path(project)
    if project.resolve() == source.resolve():
        raise ValueError('Refit report requires an isolated project')
    original = (source / 'README.md').read_text()
    if primary_table(source) not in original:
        raise ValueError('Published model table differs from the original scores')
    changes = []
    for name in ['steven/logistic_predictions.csv', 'steven/sensitivity/predictions.csv',
                 'andy/rf_no_duration_random_no_duration_predictions.csv',
                 'lucas/random/xgb_no_duration_random_no_duration_predictions.csv',
                 'lucas/chronological/xgb_no_duration_chronological_no_duration_predictions.csv',
                 'bobby/lecture_model_predictions.csv']:
        old, new = [pd.read_csv(root / 'results' / name).set_index(
            ['split_id', 'model_id', 'row_id'], verify_integrity=True).sort_index()
            for root in (source, project)]
        pd.testing.assert_series_equal(old.true_label, new.true_label)
        delta = (new.predicted_probability - old.predicted_probability).abs()
        flips = new.predicted_label.ne(old.predicted_label)
        for (split, model), group in delta.groupby(level=['split_id', 'model_id']):
            changes.append(dict(split=split, model=model, rows=len(group),
                                changed_labels=int(flips.loc[group.index].sum()),
                                max_absolute_score_difference=float(group.max())))
    pd.DataFrame(changes).to_csv(project / 'refit_differences.csv', index=False)
    header = ('# Independent refit\n\n'
              'These tables summarize the regenerated random holdout. '
              'See [score and label differences](refit_differences.csv) for all exported models. '
              'Linked outputs in this copy come from the rerun. '
              'The original report below retains the published numbers.\n\n')
    note = '\n\nTop 10% of each list. Counts in parentheses are observed subscribers.\n\n'
    (project / 'README.md').write_text(header + primary_table(project) + note +
                                        overlap_table(project) + '\n\n---\n\n' + original)
    return changes
