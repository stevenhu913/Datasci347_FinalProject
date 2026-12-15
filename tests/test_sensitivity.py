"""Check the supplementary feature comparison independently of model fitting."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT
from src.data import feature_sets
from src.experiment import load_experiment
from src.preprocessing import make_preprocessor
from src.replication import document_refit, primary_table
from src.reproduce import copy_project
from src.sensitivity import FEATURE_SET, OUTPUT, check_saved, compare


class SensitivityTests(unittest.TestCase):
    def test_reduced_transformer_only_uses_customer_and_history_inputs(self):
        exp = load_experiment('random', FEATURE_SET)
        expected = {'age', 'job', 'marital', 'education', 'default', 'housing', 'loan',
                    'pdays', 'previous', 'poutcome'}
        self.assertEqual(set(feature_sets()[FEATURE_SET]['features']), expected)
        train = exp['X_train'].iloc[exp['cv'][0][0]]
        pre = make_preprocessor(conservative=True).fit(train)
        self.assertEqual(set(pre.feature_names_in_), expected)
        names = set(pre.get_feature_names_out())
        self.assertTrue({'pdays_sentinel_999', 'pdays_days_or_zero'} <= names)
        np.testing.assert_allclose(pre.named_transformers_['numeric'].mean_,
                                   train[['age', 'previous']].mean().values)
        with self.assertRaises(ValueError):
            make_preprocessor(include_duration=True, conservative=True)

    def test_matched_budget_and_reference_baseline(self):
        table = check_saved().set_index('model_id')
        self.assertEqual(table.raw_inputs.tolist(), [20, 19, 10])
        self.assertTrue(table.n_selected.eq(824).all())
        self.assertTrue(table.C.eq(1).all())
        budgets = pd.read_csv(ROOT / 'results/bobby/targeting/targeting_budget_results.csv')
        baseline = budgets.query("method_id == 'lr_precall' and budget_fraction == 0.1").iloc[0]
        self.assertEqual(table.loc['lr_precall', 'subscribers_selected'], baseline.subscribers_selected)
        np.testing.assert_allclose(table.capture, table.subscribers_selected / 928)
        np.testing.assert_allclose(table.lift, table.precision_at_budget / (928 / 8238))

    def test_mislabeled_predictions_fail(self):
        scores = pd.read_csv(OUTPUT / 'predictions.csv')
        scores.loc[0, 'true_label'] = 1 - scores.loc[0, 'true_label']
        with self.assertRaises(ValueError):
            compare(scores)

    def test_refit_report_keeps_original_and_records_label_differences(self):
        with tempfile.TemporaryDirectory() as d:
            project = copy_project(Path(d) / 'project')
            path = project / 'results/steven/sensitivity/predictions.csv'
            scores = pd.read_csv(path)
            scores.loc[0, 'predicted_label'] = 1 - scores.loc[0, 'predicted_label']
            scores.loc[0, 'predicted_probability'] = scores.loc[0, 'predicted_label']
            scores.to_csv(path, index=False)
            original = (ROOT / 'README.md').read_text()
            differences = document_refit(ROOT, project)
            self.assertEqual(sum(row['changed_labels'] for row in differences), 1)
            report = (project / 'README.md').read_text()
            self.assertTrue(report.endswith(original))
            self.assertIn(primary_table(project), report)
            self.assertEqual((ROOT / 'README.md').read_text(), original)
            with self.assertRaises(ValueError):
                document_refit(ROOT, ROOT)
