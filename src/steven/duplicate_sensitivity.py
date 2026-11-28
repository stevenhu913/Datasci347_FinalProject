"""Re-evaluate saved scores after excluding exact test/train matches; do not refit."""
import pandas as pd
from ..config import RESULTS
from .logistic_regression import score


def summarize_duplicate_sensitivity(df, manifest):
    signatures = pd.util.hash_pandas_object(df.drop(columns='row_id'), index=False)
    train_signatures = set(signatures.loc[manifest.random_partition.eq('train')])
    matched = manifest.random_partition.eq('test') & signatures.isin(train_signatures)
    matched_ids = set(df.loc[matched, 'row_id'])
    predictions = pd.read_csv(RESULTS / 'logistic_predictions.csv')
    rows = []
    for model, group in predictions.groupby('model_id'):
        retained = group.loc[~group.row_id.isin(matched_ids)]
        full = score(group.true_label, group.predicted_probability)
        excluded = score(retained.true_label, retained.predicted_probability)
        for metric in full:
            rows.append(dict(model_id=model, metric=metric, original=full[metric],
                excluding_exact_matches=excluded[metric], change=excluded[metric]-full[metric],
                original_n=len(group), retained_n=len(retained), excluded_n=len(group)-len(retained),
                procedure='Re-score exported predictions only; no refitting or parameter selection'))
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / 'duplicate_sensitivity.csv', index=False)
    return result
