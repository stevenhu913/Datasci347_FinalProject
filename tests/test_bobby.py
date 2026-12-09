"""Checks for Bobby's lecture-method leakage analysis (no model fitting)."""
import json
import unittest

import numpy as np
import pandas as pd

from src.bobby.leakage import (FAMILIES, MODELS, RESULTS, STEVEN, boot_SE, leakage_table,
                               load_all_predictions, bootstrap_summary)
from src.data import load_manifest
from src.experiment import load_predictions


class LeakageAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest()
        predictions = load_predictions(RESULTS / 'lecture_model_predictions.csv', manifest=cls.manifest,
                                       model_ids=[m for m, _, _ in MODELS])
        cls.wide, cls.y = load_all_predictions(cls.manifest, predictions)
        cls.table = pd.read_csv(RESULTS / 'leakage_table.csv')
        cls.boot = pd.read_csv(RESULTS / 'leakage_bootstrap.csv')
        cls.selection = pd.read_csv(RESULTS / 'cv_error_selection.csv')
        cls.verification = json.loads((RESULTS / 'verification.json').read_text())

    def test_all_models_scored_on_identical_test_rows(self):
        self.assertEqual(self.wide.shape, (8238, 5))
        self.assertAlmostEqual(self.y.mean(), 928 / 8238)

    def test_saved_table_reproduces_from_saved_predictions(self):
        recomputed = leakage_table(self.wide, self.y, self.verification['oob_error'],
                                   self.verification['selected'])
        pd.testing.assert_frame_equal(recomputed, self.table, check_exact=False, atol=1e-12)

    def test_selection_uses_minimum_cv_error(self):
        for model_id, _, _ in MODELS:
            rows = self.selection[self.selection.model_id.eq(model_id)]
            self.assertEqual(int(rows.selected.sum()), 1, model_id)
            self.assertAlmostEqual(rows.loc[rows.selected, 'cv_error_mean'].iloc[0],
                                   rows.cv_error_mean.min(), places=12)
        self.assertEqual(len(self.selection[self.selection.model_id.eq('rf_included')]), 36)

    def test_logistic_pipeline_reproduces_stevens_predictions(self):
        for key, value in self.verification['pipeline_checks'].items():
            self.assertLess(value, 1e-3 if key.endswith('diff') else 1, key)
        steven = pd.read_csv(STEVEN / 'logistic_cv_summary.csv')
        lr = self.verification['selected']['lr_excluded']
        self.assertAlmostEqual(lr['cv_error_mean'],
                               steven.query("model_id == 'lr_precall'").cv_error_mean.min(), places=12)

    def test_boot_se_follows_lecture_8(self):
        # For a sample mean, the bootstrap SE approximates s / sqrt(n).
        z = np.random.default_rng(0).normal(2, 1, 500)
        se = boot_SE(lambda idx: z[idx].mean(), len(z), B=2000, seed=0)
        self.assertAlmostEqual(se, z.std() / np.sqrt(len(z)), delta=0.004)

    def test_bootstrap_summaries_are_coherent(self):
        self.assertEqual(len(self.boot), len(FAMILIES) * 3 + 1)
        self.assertTrue((self.boot.bootstrap_se > 0).all())
        changes = self.boot.query("quantity == 'change (included - excluded)'")
        self.assertTrue((changes.estimate_in_se < -2).all(), 'Error should fall by more than 2 SE')

    def test_all_paired_bootstrap_summaries_recompute_from_saved_predictions(self):
        recomputed = bootstrap_summary(self.wide, self.y, n_boot=1000, seed=347)
        pd.testing.assert_frame_equal(recomputed, self.boot, check_exact=False,
                                      rtol=1e-10, atol=1e-12)

    def test_confusion_tables_match_error_rates(self):
        tables = pd.read_csv(RESULTS / 'confusion_tables.csv')
        rows = self.table.set_index(['model_family', 'metric'])
        for family, pair in FAMILIES.items():
            for key, column in [('without', 'without_duration'), ('with_', 'with_duration')]:
                t = tables[tables.model_id == pair[key]]
                self.assertEqual(t['count'].sum(), 8238)
                error = t.loc[t.predicted != t.truth, 'count'].sum() / 8238
                self.assertAlmostEqual(error, rows.loc[(family, 'classification_error'), column], places=12)
                fp = t.query('predicted == 1 and truth == 0')['count'].iloc[0]
                self.assertEqual(fp, rows.loc[(family, 'fp'), column])

    def test_duration_is_top_variable(self):
        importance = pd.read_csv(RESULTS / 'variable_importance.csv')
        self.assertEqual(importance.iloc[0].feature, 'duration')
        self.assertAlmostEqual(importance.duration_included.sum(), 1, places=9)
        self.assertTrue(np.isnan(importance.set_index('feature').loc['duration', 'duration_excluded']))

    def test_team_model_check_agrees_in_direction(self):
        check = pd.read_csv(RESULTS / 'team_model_check.csv')
        self.assertTrue((check.change < 0).all())

    def test_integrated_comparison_is_valid_and_complete(self):
        from src.bobby.integration import validate_canonical
        table = pd.read_csv(RESULTS / 'model_comparison_random_integrated.csv')
        validate_canonical(table, 'random')
        status = table.set_index('model_id').status
        self.assertEqual(set(status.index), {'majority', 'lr_precall', 'rf_no_duration', 'xgb_no_duration'})
        for model_id in status.index:
            self.assertEqual(status[model_id], 'complete')
        canonical = pd.read_csv(RESULTS.parent / 'shared' / 'model_comparison_random.csv')
        pd.testing.assert_frame_equal(table, canonical)

    def test_verification_record(self):
        record = self.verification
        self.assertEqual(record['n_test'], 8238)
        self.assertEqual(record['seed'], 347)
        self.assertEqual(record['n_boot'], 1000)
        self.assertLess(record['oob_error']['rf_included'], record['oob_error']['rf_excluded'])


if __name__ == '__main__':
    unittest.main()
