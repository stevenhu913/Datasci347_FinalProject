"""Check call-list membership independently of the production ranking code."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.bobby import targeting as t
from src.config import ROOT
from src.replication import overlap_table


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, cls.manifest = t.load_targeting_predictions()
        cls.reduced = pd.read_csv(ROOT / 'results/steven/sensitivity/predictions.csv')
        cls.table = t.analyze_overlap(cls.scores, cls.reduced, cls.manifest)

    def test_partitions_against_independent_ranking_and_saved_totals(self):
        # Sort tuples directly and count hits using the manifest, not the model labels.
        outcomes = self.manifest.set_index('row_id').y.to_dict()
        ten = pd.read_csv(t.RESULTS / 'targeting_budget_results.csv').query('budget_fraction == 0.1')
        totals = ten.set_index('method_id').subscribers_selected.to_dict()
        totals.update(pd.read_csv(ROOT / 'results/steven/sensitivity/comparison.csv')
                      .set_index('model_id').subscribers_selected.to_dict())
        lists = {}
        for name, group in pd.concat([self.scores, self.reduced]).groupby('model_id'):
            ranked = sorted(zip(-group.predicted_probability, group.row_id))
            lists[name] = {rid for _, rid in ranked[:824]}
        self.assertEqual(list(zip(self.table.model_a, self.table.model_b)), [
            ('rf_no_duration', 'xgb_no_duration'), ('lr_precall', 'rf_no_duration'),
            ('lr_precall', 'lr_conservative')])
        for row in self.table.itertuples():
            a, b = lists[row.model_a], lists[row.model_b]
            self.assertEqual(row.n_selected, 824)
            self.assertAlmostEqual(row.overlap_pct, 100 * len(a & b) / 824)
            for group, count, hits in [(a & b, row.shared, row.subscribers_shared),
                                       (a - b, row.only_a, row.subscribers_only_a),
                                       (b - a, row.only_b, row.subscribers_only_b)]:
                self.assertEqual(count, len(group))
                self.assertEqual(hits, sum(outcomes[rid] for rid in group))
            self.assertEqual(row.subscribers_shared + row.subscribers_only_a, totals[row.model_a])
            self.assertEqual(row.subscribers_shared + row.subscribers_only_b, totals[row.model_b])

    def test_tied_scores_use_ids_even_when_input_order_differs(self):
        tied = self.scores.assign(predicted_probability=.5, predicted_label=0)
        reduced = self.reduced.iloc[::-1].assign(predicted_probability=.5, predicted_label=0)
        result = t.analyze_overlap(tied.sample(frac=1, random_state=347), reduced, self.manifest)
        expected = self.manifest.query("random_partition == 'test'").sort_values('row_id').head(824)
        self.assertTrue(result.overlap_pct.eq(100).all())
        self.assertTrue(result.subscribers_shared.eq(expected.y.sum()).all())
        self.assertTrue(result[['only_a', 'only_b', 'subscribers_only_a', 'subscribers_only_b']].eq(0).all().all())

    def test_reduced_scores_must_match_the_same_test_set(self):
        bad = self.reduced.copy()
        bad.loc[0, 'true_label'] = 1 - bad.loc[0, 'true_label']
        for invalid in (bad, self.reduced.iloc[1:], self.reduced.assign(split_id='chronological_test'),
                        pd.concat([self.reduced, self.reduced.iloc[:1]])):
            with self.assertRaises(ValueError):
                t.analyze_overlap(self.scores, invalid, self.manifest)

    def test_regeneration_and_detection_of_stale_subscriber_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = output / 'report.md'
            t.run(output, report)
            csv = output / t.OVERLAP_FILE
            saved = pd.read_csv(csv)
            pd.testing.assert_frame_equal(saved, self.table)
            saved.loc[0, 'subscribers_shared'] += 1
            saved.to_csv(csv, index=False)
            with self.assertRaises(AssertionError):
                t.run(output, report, check=True)

    def test_readme_matches_current_run(self):
        text = (ROOT / 'README.md').read_text()
        if text.startswith('# Independent refit'):
            text = text.split('\n---\n', 1)[0]
        self.assertIn(overlap_table(ROOT), text)
