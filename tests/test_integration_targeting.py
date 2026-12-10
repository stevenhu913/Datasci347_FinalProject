"""Meaningful saved-artifact checks and targeting edge cases; no model fitting."""
from pathlib import Path
import hashlib
import re
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.config import ROOT, SHARED
from src.bobby import integration, targeting

PUBLISHED_RANDOM_HASHES = {
    'results/steven/logistic_predictions.csv': 'd41ddf9fa69e871cb43690aa87e386e0921764a89ad2efdc881545491dc8c368',
    'results/andy/rf_no_duration_random_no_duration_predictions.csv': 'b476414bf5e93453c04131c2eeb1e56f71fa477427a7763d97b2f32a4d28c30a',
    'results/lucas/random/xgb_no_duration_random_no_duration_predictions.csv': '486284a031a606c62602b8dfa0ea4cc36bec296109271fd9481c47b99da0ae38',
}


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = integration.build_comparisons()

    def test_canonical_primary_results_recompute_from_predictions(self):
        random = self.tables['random'].set_index('model_id')
        self.assertEqual(list(random.index), integration.PRIMARY_MODELS)
        self.assertTrue(random.feature_set.eq('no_duration').all())
        self.assertTrue(random.metric_provenance.eq('recomputed_saved_predictions').all())
        predictions, _ = targeting.load_targeting_predictions()
        for model_id in targeting.PREDICTION_SOURCES:
            group = predictions.loc[predictions.model_id.eq(model_id)]
            y, predicted = group.true_label.to_numpy(), group.predicted_probability.to_numpy() > .5
            counts = [int(((y == truth) & (predicted == guess)).sum())
                      for truth, guess in [(0, 0), (0, 1), (1, 0), (1, 1)]]
            self.assertEqual(random.loc[model_id, integration.COUNTS].tolist(), counts)
        self.assertAlmostEqual(random.loc['majority', 'average_precision'], 928/8238)
        self.assertTrue(random[['tn', 'fp', 'fn', 'tp']].sum(axis=1).eq(8238).all())

    def test_temporal_and_duration_diagnostics_are_separate(self):
        chrono = self.tables['chronological'].iloc[0]
        self.assertEqual(chrono.protocol, 'chronological')
        self.assertEqual(chrono.tp + chrono.fn, 2540)
        scores = pd.read_csv(ROOT / chrono.source_predictions)
        self.assertEqual(chrono.tp, int(((scores.true_label == 1) & (scores.predicted_probability > .5)).sum()))
        duration = self.tables['duration_diagnostics'].set_index('model_id')
        self.assertEqual(set(duration.index), {'lr_duration', 'rf_duration'})
        self.assertTrue(duration.feature_set.eq('full').all())
        self.assertTrue(duration.loc['rf_duration', integration.COUNTS].isna().all())
        self.assertEqual(duration.loc['rf_duration', 'metric_provenance'],
                         'published_aggregate_no_prediction_export')

    def test_validation_rejects_incoherent_counts_or_pending_primary(self):
        bad = self.tables['random'].copy()
        bad.loc[0, 'tp'] = 1
        with self.assertRaises(ValueError):
            integration.validate_canonical(bad, 'random')
        bad = self.tables['random'].copy()
        bad.loc[0, 'status'] = 'pending'
        with self.assertRaises(ValueError):
            integration.validate_canonical(bad, 'random')

    def test_published_tables_and_compatibility_are_current(self):
        integration.run(check=True)
        compatibility = pd.read_csv(ROOT / 'results/bobby/model_comparison_random_integrated.csv')
        canonical = pd.read_csv(SHARED / integration.FILES['random'])
        pd.testing.assert_frame_equal(compatibility, canonical)

    def test_check_mode_detects_edited_metrics_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            integration.run(directory)
            path = Path(directory) / integration.FILES['random']
            stale = pd.read_csv(path)
            stale.loc[0, 'roc_auc'] = .75
            stale.to_csv(path, index=False)
            before = path.read_bytes()
            with self.assertRaises(AssertionError):
                integration.run(directory, check=True)
            self.assertEqual(path.read_bytes(), before)

    def test_alternate_root_uses_its_checksum_validated_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'results', root / 'results')
            copied = integration.build_comparisons(root=root)
            for name, table in self.tables.items():
                pd.testing.assert_frame_equal(copied[name], table)
            _, manifest = targeting.load_targeting_predictions(root=root)
            pd.testing.assert_frame_equal(manifest, integration.load_root_manifest())
            path = root / 'results/shared/split_manifest.csv'
            altered = pd.read_csv(path)
            index = altered.index[altered.random_partition.eq('test')][0]
            altered.loc[index, 'y'] = 1-int(altered.loc[index, 'y'])
            altered.to_csv(path, index=False)
            for operation in (integration.build_comparisons, targeting.load_targeting_predictions,
                              integration.logistic_result_rows):
                with self.subTest(operation=operation.__name__), self.assertRaisesRegex(ValueError, 'SHA-256'):
                    operation(root=root)
            # Replacing the local checksum cannot redefine the canonical experiment.
            checksum = path.with_suffix('.sha256')
            checksum.write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  split_manifest.csv\n')
            with self.assertRaisesRegex(ValueError, 'immutable'):
                integration.load_root_manifest(root=root)

    def test_alternate_root_rejects_corrupted_checksum_file(self):
        with tempfile.TemporaryDirectory() as directory:
            shared = Path(directory) / 'results/shared'
            shared.mkdir(parents=True)
            for name in ('split_manifest.csv', 'split_manifest.sha256'):
                shutil.copy2(SHARED / name, shared / name)
            (shared / 'split_manifest.sha256').write_text('0'*64 + '  split_manifest.csv\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                integration.load_root_manifest(root=directory)


class TargetingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions, cls.manifest = targeting.load_targeting_predictions()
        cls.table = targeting.analyze_budgets(cls.predictions, cls.manifest)

    def test_budget_ceiling_avoids_binary_float_rounding(self):
        self.assertEqual([targeting.contact_count(b, 8238) for b in targeting.DEFAULT_BUDGETS],
                         [412, 824, 1648, 2472, 4119])
        self.assertEqual(targeting.contact_count(.14, 50), 7)
        self.assertEqual(targeting.contact_count(1, 50), 50)
        for invalid in [0, -.1, 1.1, float('nan'), float('inf')]:
            with self.subTest(budget=invalid), self.assertRaises(ValueError):
                targeting.contact_count(invalid, 8238)

    def test_ties_are_outcome_independent_and_row_order_invariant(self):
        data = pd.DataFrame({'row_id': ['c', 'a', 'b'], 'true_label': [1, 0, 1],
                             'predicted_probability': [.5, .5, .5]})
        first = targeting.rank_predictions(data).row_id.tolist()
        changed = data.iloc[::-1].assign(true_label=lambda t: 1-t.true_label)
        self.assertEqual(first, ['a', 'b', 'c'])
        self.assertEqual(targeting.rank_predictions(changed).row_id.tolist(), first)

    def test_known_ten_and_twenty_percent_results(self):
        # Presentation counts are regression fixtures for the original committed
        # scores. A fresh full refit may vary across supported platforms; all
        # generic alignment/rounding/metric tests still run on fresh outputs.
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
               for name, digest in PUBLISHED_RANDOM_HASHES.items()):
            self.skipTest('Exact presentation counts apply only to the original prediction hashes')
        ten = self.table.loc[self.table.budget_fraction.eq(.1)].set_index('method_id')
        self.assertTrue(ten.n_selected.eq(824).all())
        self.assertEqual(ten.loc['lr_precall', 'subscribers_selected'], 383)
        self.assertEqual(ten.loc['rf_no_duration', 'subscribers_selected'], 410)
        self.assertEqual(ten.loc['xgb_no_duration', 'subscribers_selected'], 407)
        self.assertAlmostEqual(ten.loc['random_expected', 'subscribers_selected'], 824*928/8238)
        rf = ten.loc['rf_no_duration']
        self.assertAlmostEqual(rf.precision, 410/824)
        self.assertAlmostEqual(rf.capture_rate, 410/928)
        self.assertAlmostEqual(rf.lift, (410/824)/(928/8238))
        twenty = self.table.loc[self.table.budget_fraction.eq(.2)].set_index('method_id')
        self.assertEqual(twenty.loc['rf_no_duration', 'n_selected'], 1648)
        self.assertEqual(twenty.loc['rf_no_duration', 'subscribers_selected'], 578)

    def test_ranked_budget_results_ignore_input_row_order(self):
        shuffled = self.predictions.sample(frac=1, random_state=17)
        actual = targeting.analyze_budgets(shuffled, self.manifest)
        pd.testing.assert_frame_equal(actual, self.table)
        for _, group in self.table.groupby('method_id'):
            self.assertTrue(np.all(np.diff(group.subscribers_selected) >= 0))
        baseline = self.table.loc[self.table.method_id.eq('random_expected')]
        self.assertTrue(np.allclose(baseline.lift, 1))
        self.assertTrue(np.allclose(baseline.capture_rate, baseline.actual_budget_fraction))

    def test_alignment_and_strict_threshold_are_enforced(self):
        invalid = self.predictions.copy()
        invalid.loc[0, 'true_label'] = 1-int(invalid.loc[0, 'true_label'])
        with self.assertRaises(ValueError):
            targeting.analyze_budgets(invalid, self.manifest)
        tied = self.predictions.assign(predicted_probability=.5, predicted_label=0)
        table = targeting.analyze_budgets(tied, self.manifest, budgets=(.1,))
        expected = (self.manifest.loc[self.manifest.random_partition.eq('test')]
                    .sort_values('row_id').y.iloc[:824].sum())
        self.assertTrue(table.loc[table.method_id.ne('random_expected'), 'subscribers_selected'].eq(expected).all())
        with self.assertRaises(ValueError):
            targeting.analyze_budgets(tied.assign(predicted_label=1), self.manifest)

    def test_missing_duplicate_or_wrong_model_predictions_are_rejected(self):
        for invalid in [self.predictions.iloc[1:],
                        pd.concat([self.predictions, self.predictions.iloc[:1]]),
                        self.predictions.assign(model_id='wrong_model')]:
            with self.assertRaises(ValueError):
                targeting.analyze_budgets(invalid, self.manifest)

    def test_published_targeting_artifacts_are_reproducible(self):
        targeting.run(check=True)
        for name in ['cumulative_gains.png', 'targeting_10_percent.png']:
            content = (targeting.RESULTS / 'figures' / name).read_bytes()
            self.assertTrue(content.startswith(b'\x89PNG\r\n\x1a\n'))
        report = targeting.REPORT.read_text()
        rf_twenty = self.table.loc[self.table.budget_fraction.eq(.2)
                                   & self.table.method_id.eq('rf_no_duration')].iloc[0]
        self.assertIn(f'{rf_twenty.subscribers_selected:.0f}', report)
        self.assertIn('not evidence', report)

    def test_custom_report_links_to_its_generated_artifacts_and_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'generated/targeting'
            report = root / 'docs/nested/report.md'
            targeting.run(output_dir=output, report_path=report)
            targeting.run(output_dir=output, report_path=report, check=True)
            text = report.read_text()
            links = re.findall(r'\]\(([^)]+)\)', text)
            for target in links:
                self.assertTrue((report.parent / target).resolve().is_file(), target)
            self.assertIn((output / 'targeting_budget_results.csv').resolve(),
                          [(report.parent / target).resolve() for target in links])
            self.assertIn((output / 'figures/cumulative_gains.png').resolve(),
                          [(report.parent / target).resolve() for target in links])


if __name__ == '__main__':
    unittest.main()
