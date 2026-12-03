"""Focused metric contracts and regression against published held-out scores."""
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from src.evaluation import evaluate, prediction_frame, summarize_cv, PREDICTION_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_threshold_is_strict_and_confusion_order_is_fixed(self):
        scores = evaluate([0, 1, 0, 1], [0.1, 0.5, 0.8, 0.9])
        self.assertEqual([scores[k] for k in ('tn', 'fp', 'fn', 'tp')], [1, 1, 1, 1])
        self.assertEqual(scores['classification_error'], 0.5)
        self.assertEqual(scores['accuracy'], 0.5)
        self.assertEqual(scores['balanced_accuracy'], 0.5)
        self.assertEqual(scores['precision'], 0.5)
        self.assertEqual(scores['recall'], 0.5)
        self.assertEqual(scores['f1'], 0.5)
        alternate = evaluate([0, 1], [0.2, 0.4], threshold=0.3)
        self.assertEqual(alternate['accuracy'], 1)

    def test_ap_is_not_trapezoidal_pr_auc(self):
        y, p = [0, 1, 1], [0.9, 0.8, 0.1]
        precision, recall, _ = precision_recall_curve(y, p)
        self.assertNotAlmostEqual(evaluate(y, p)['average_precision'], auc(recall, precision))

    def test_majority_constant_score(self):
        scores = evaluate([0, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual(scores['roc_auc'], 0.5)
        self.assertEqual(scores['average_precision'], 0.25)
        self.assertEqual(scores['recall'], 0)
        self.assertEqual(scores['precision'], 0)

    def test_one_class_policy(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            negative = evaluate([0, 0], [0.2, 0.9])
            positive = evaluate([1, 1], [0.2, 0.9])
        self.assertTrue(np.isnan(negative['roc_auc']))
        self.assertEqual(negative['average_precision'], 0)
        self.assertEqual(positive['average_precision'], 1)
        self.assertEqual(positive['balanced_accuracy'], 0.5)

    def test_invalid_inputs(self):
        bad = [([], []), ([0], [0, 1]), ([0, 2], [0, 1]),
               ([0, 1], [np.nan, 0]), ([0, 1], [np.inf, 0]),
               ([0, 1], [-0.1, 1]), ([0, 1], [0, 1.1]),
               ([[0], [1]], [0, 1]), ([0, 1], ['bad', '0'])]
        for y, p in bad:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                evaluate(y, p)
        for threshold in (-0.1, 1.1, np.nan, np.inf, 'bad'):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                evaluate([0, 1], [0, 1], threshold)

    def test_sample_sd_and_invalid_cv_values(self):
        frame = pd.DataFrame({'classification_error': [0.1, 0.2, 0.3],
                              'average_precision': [0.2, 0.3, 0.4]})
        summary = summarize_cv(frame)
        self.assertAlmostEqual(summary['classification_error_mean'], 0.2)
        self.assertAlmostEqual(summary['classification_error_sd'], 0.1)
        self.assertAlmostEqual(summary['average_precision_sd'], 0.1)
        for invalid in (frame.iloc[:1], frame.assign(average_precision=np.nan), frame.drop(columns='average_precision')):
            with self.assertRaises(ValueError):
                summarize_cv(invalid)

    def test_prediction_schema_and_validation(self):
        frame = prediction_frame(['bank_00001', 'bank_00002'], [0, 1], [0.5, 0.6],
                                 'example_no_duration', 'random_test')
        self.assertEqual(frame.columns.tolist(), PREDICTION_COLUMNS)
        self.assertEqual(frame.predicted_label.tolist(), [0, 1])
        for ids in (['bank_00001'] * 2, ['bank_00001'], ['bank_00001', None], ['', 'bank_00002']):
            with self.assertRaises(ValueError):
                prediction_frame(ids, [0, 1], [0.5, 0.6], 'example', 'random_test')
        with self.assertRaises(ValueError):
            prediction_frame(['a', 'b'], [0, 1], [0.5, 0.6], 'example', 'wrong_test')

    def test_published_metrics_and_backward_compatibility(self):
        from src.steven.logistic_regression import score
        predictions = pd.read_csv(ROOT / 'results/steven/logistic_predictions.csv')
        metrics = pd.read_csv(ROOT / 'results/steven/logistic_metrics.csv')
        for model_id, group in predictions.groupby('model_id'):
            expected = metrics.loc[metrics.model_id.eq(model_id) & metrics.partition.eq('test')].iloc[0]
            actual = evaluate(group.true_label, group.predicted_probability)
            self.assertEqual(actual, score(group.true_label, group.predicted_probability))
            for metric, value in actual.items():
                with self.subTest(model_id=model_id, metric=metric):
                    self.assertAlmostEqual(value, expected[metric], delta=1e-12)
        folds = pd.read_csv(ROOT / 'results/steven/logistic_cv.csv')
        summaries = pd.read_csv(ROOT / 'results/steven/logistic_cv_summary.csv')
        for (model_id, c), group in folds.groupby(['model_id', 'C']):
            actual = summarize_cv(group)
            expected = summaries.loc[summaries.model_id.eq(model_id) & summaries.C.eq(c)].iloc[0]
            for source, prefix in [('classification_error', 'cv_error'), ('average_precision', 'cv_ap')]:
                for suffix in ['mean', 'sd']:
                    self.assertAlmostEqual(actual[source + '_' + suffix], expected[prefix + '_' + suffix], delta=1e-12)


if __name__ == '__main__':
    unittest.main()
