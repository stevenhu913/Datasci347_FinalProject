"""Integration checks against committed records, including deliberate corruption."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import RAW, SHARED, RESULTS, FEATURES
from src.data import load_data, load_manifest, make_manifest, cv_indices, feature_sets, save_shared
from src.evaluation import evaluate, prediction_frame
from src.experiment import (load_experiment, load_predictions, result_row, combine_results,
                            validate_comparison, validate_cv_metrics, COMPARISON_COLUMNS, export_result)
from src.validation import (validate_raw_data, read_manifest, validate_manifest,
                            validate_cv_indices, validate_features, validate_predictions)


class SharedFrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.random = load_experiment('random', 'no_duration')
        cls.chronological = load_experiment('chronological', 'no_duration')
        cls.df = cls.random['data']
        cls.manifest = cls.random['manifest']
        cls.all_predictions = pd.read_csv(RESULTS / 'logistic_predictions.csv')
        cls.predictions = cls.all_predictions.loc[cls.all_predictions.model_id.eq('lr_precall')].reset_index(drop=True)
        cls.cv = pd.read_csv(RESULTS / 'logistic_cv.csv').query("model_id == 'lr_precall' and C == 1").reset_index(drop=True)
        cls.metrics = pd.read_csv(RESULTS / 'logistic_metrics.csv')

    def test_raw_identity_and_source_alignment(self):
        expected = json.loads((SHARED / 'data_provenance.json').read_text())
        self.assertEqual(validate_raw_data(), expected['sha256'])
        self.assertEqual(self.df.shape, (41188, 22))
        self.assertEqual(int(self.df.y.sum()), 4640)
        self.assertEqual(self.df.row_id.iloc[0], 'bank_00001')
        self.assertEqual(self.df.row_id.iloc[-1], 'bank_41188')
        self.assertEqual(set(self.df.y), {0, 1})
        pd.testing.assert_frame_equal(load_manifest(self.df), self.manifest)

    def test_modified_raw_rejected_before_ids_are_assigned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / RAW.name
            raw = RAW.read_bytes()
            path.write_bytes(raw.replace(b'"housemaid"', b'"housemaie"', 1))
            self.assertNotEqual(path.read_bytes(), raw)
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                validate_raw_data(path)
            with patch('src.data.acquire_data', return_value=path):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    load_data()

    def test_manifest_file_checksum_rejects_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for name in ['split_manifest.csv', 'split_manifest.sha256']:
                (directory / name).write_bytes((SHARED / name).read_bytes())
            with patch('src.validation.SHARED', directory):
                pd.testing.assert_frame_equal(read_manifest(), self.manifest)
                path = directory / 'split_manifest.csv'
                path.write_bytes(path.read_bytes() + b'\n')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    read_manifest()

    def test_manifest_rejects_corrupted_assignments_and_ids(self):
        train = self.manifest.index[self.manifest.random_partition.eq('train')][0]
        test = self.manifest.index[self.manifest.random_partition.eq('test')][0]
        edits = [('row_id', 0, 'bank_00002'), ('source_row', 0, 2),
                 ('y', 0, 1-int(self.manifest.y.iloc[0])),
                 ('random_partition', train, 'test'),
                 ('chronological_partition', 0, 'test'),
                 ('random_cv_fold', train, 4 if self.manifest.loc[train, 'random_cv_fold'] != 4 else 3),
                 ('random_cv_fold', test, 0)]
        for column, index, value in edits:
            with self.subTest(column=column, index=index):
                broken = self.manifest.copy()
                broken.loc[index, column] = value
                with self.assertRaises(ValueError):
                    validate_manifest(broken)
        for broken in [self.manifest.iloc[::-1], self.manifest.iloc[:-1],
                       self.manifest.drop(columns='random_cv_fold')]:
            with self.subTest(shape=broken.shape):
                with self.assertRaises(ValueError):
                    validate_manifest(broken)

    def test_manifest_rejects_data_identity_and_target_misalignment(self):
        for column in ['row_id', 'y']:
            broken = self.df.copy()
            if column == 'row_id':
                broken.loc[0, column] = broken.loc[1, column]
            else:
                broken.loc[0, column] = 1-int(broken.loc[0, column])
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_manifest(self.manifest, broken)
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest, self.df.iloc[::-1])

    def test_legacy_data_interfaces_preserve_shared_files(self):
        names = ['split_manifest.csv', 'data_provenance.json', 'split_summary.csv']
        before = {name: (SHARED / name).read_bytes() for name in names}
        pd.testing.assert_frame_equal(make_manifest(self.df), self.manifest)
        save_shared(self.df, self.manifest)
        self.assertEqual(before, {name: (SHARED / name).read_bytes() for name in names})

    def test_random_partitions_and_cv_match_committed_source(self):
        experiment = self.random
        train, folds = cv_indices(self.manifest)
        np.testing.assert_array_equal(train, experiment['train_positions'])
        self.assertEqual(len(train), 32950)
        self.assertEqual(len(experiment['test_positions']), 8238)
        self.assertFalse(set(train) & set(experiment['test_positions']))
        np.testing.assert_array_equal(np.sort(np.r_[train, experiment['test_positions']]), np.arange(41188))
        np.testing.assert_array_equal(experiment['train_ids'], self.manifest.row_id.iloc[train])
        for k, (fit, valid) in enumerate(folds):
            np.testing.assert_array_equal(valid, np.flatnonzero(self.manifest.random_cv_fold.iloc[train].eq(k)))
            self.assertEqual(set(np.unique(experiment['y_train'].iloc[valid])), {0, 1})
        self.assertIs(validate_cv_indices(folds, len(train)), folds)

    def test_chronological_order_and_forward_chaining(self):
        experiment = self.chronological
        np.testing.assert_array_equal(experiment['train_positions'], np.arange(32950))
        np.testing.assert_array_equal(experiment['test_positions'], np.arange(32950, 41188))
        for fit, valid in experiment['cv']:
            self.assertLess(fit.max(), valid.min())
            self.assertLess(valid.max(), 32950)
            np.testing.assert_array_equal(fit, np.arange(valid.min()))
        validate_cv_indices(experiment['cv'], 32950, 'chronological')
        with self.assertRaises(ValueError):
            validate_cv_indices(self.random['cv'], 32950, 'chronological')
        with self.assertRaises(ValueError):
            validate_cv_indices(experiment['cv'], 32950, 'random')

    def test_invalid_cv_positions_are_rejected(self):
        folds = self.random['cv']
        broken_cases = [folds[:4], folds+[folds[0]], folds[:4]+[folds[0]]]
        fit, valid = folds[0]
        replacements = [(np.r_[fit, valid[0]], valid), (fit[:-1], valid),
                        (fit, np.r_[valid, valid[0]]), (fit, np.r_[valid[:-1], 32950]),
                        (fit, np.r_[valid[:-1], -1]), (fit.astype(float), valid),
                        (np.array([], dtype=int), valid)]
        broken_cases.extend([[replacement]+folds[1:] for replacement in replacements])
        for number, broken in enumerate(broken_cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                validate_cv_indices(broken, 32950, 'random')

    def test_feature_sets_are_explicit_and_consistent(self):
        definitions = feature_sets()
        self.assertEqual(definitions['full']['features'], FEATURES)
        self.assertEqual(definitions['no_duration']['features'], [c for c in FEATURES if c != 'duration'])
        excluded = {'duration', 'contact', 'month', 'day_of_week', 'campaign',
                    'emp_var_rate', 'cons_price_idx', 'cons_conf_idx', 'euribor3m', 'nr_employed'}
        candidate = definitions['conservative_precall_candidate']['features']
        self.assertEqual(candidate, [c for c in FEATURES if c not in excluded])
        self.assertEqual(len(candidate), 10)
        for name, definition in definitions.items():
            validate_features(definition['features'], name)
            self.assertFalse({'row_id', 'y'} & set(definition['features']))
        for columns in [FEATURES, list(self.random['X_train'].columns)+['row_id'],
                        list(self.random['X_train'].columns)+['y'],
                        list(self.random['X_train'].columns)[::-1],
                        list(self.random['X_train'].columns)+['age']]:
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                validate_features(columns, 'no_duration')
        with self.assertRaises(ValueError):
            validate_features(candidate, 'nonexistent')

    def test_unknown_experiment_options_are_rejected(self):
        for kwargs in [dict(protocol='both'), dict(feature_set='unknown'), dict(n_splits=3)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_experiment(**kwargs)

    def test_saved_predictions_valid_in_any_row_order(self):
        validated = validate_predictions(self.all_predictions, self.manifest,
                                         model_ids=['majority', 'lr_duration', 'lr_precall'])
        self.assertIs(validated, self.all_predictions)
        shuffled = self.predictions.sample(frac=1, random_state=347)
        validate_predictions(shuffled, self.manifest, model_ids=['lr_precall'])
        loaded = load_predictions(RESULTS / 'logistic_predictions.csv',
                                  model_ids=['majority', 'lr_duration', 'lr_precall'])
        pd.testing.assert_frame_equal(loaded, self.all_predictions)

    def test_missing_duplicate_and_wrong_prediction_ids_are_rejected(self):
        broken = self.predictions.copy()
        broken.loc[0, 'row_id'] = self.random['train_ids'].iloc[0]
        cases = [broken, self.predictions.iloc[:-1],
                 pd.concat([self.predictions, self.predictions.iloc[:1]], ignore_index=True),
                 self.predictions.iloc[:0], self.predictions.drop(columns='predicted_label')]
        for number, predictions in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                validate_predictions(predictions, self.manifest)
        with self.assertRaises(ValueError):
            validate_predictions(self.predictions, self.manifest, model_ids=['lr_precall', 'missing_model'])

    def test_misaligned_targets_invalid_probabilities_and_labels_are_rejected(self):
        edits = [('true_label', 1-int(self.predictions.true_label.iloc[0])),
                 ('true_label', np.nan), ('predicted_probability', -0.01),
                 ('predicted_probability', 1.01), ('predicted_probability', np.inf),
                 ('predicted_probability', np.nan), ('predicted_probability', 'invalid'),
                 ('predicted_label', 1-int(self.predictions.predicted_label.iloc[0])),
                 ('predicted_label', 2), ('model_id', ''), ('model_id', np.nan)]
        for column, value in edits:
            with self.subTest(column=column, value=value):
                broken = self.predictions.astype({column: object}).copy()
                broken.loc[0, column] = value
                with self.assertRaises(ValueError):
                    validate_predictions(broken, self.manifest)

    def test_prediction_threshold_is_strict_and_declared(self):
        p = np.repeat(0.5, len(self.predictions))
        frame = prediction_frame(self.random['test_ids'], self.random['y_test'], p,
                                 'threshold_check', 'random_test')
        self.assertEqual(int(frame.predicted_label.sum()), 0)
        validate_predictions(frame, self.manifest, threshold=.5)
        frame.predicted_label = 1
        validate_predictions(frame, self.manifest, threshold=.4)
        with self.assertRaises(ValueError):
            validate_predictions(frame, self.manifest, threshold=.5)
        for threshold in [np.nan, np.inf, -.1, 1.1]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                validate_predictions(frame, self.manifest, threshold=threshold)

    def test_prediction_protocols_cannot_be_mixed(self):
        for protocol in ['chronological', 'unknown']:
            with self.subTest(protocol=protocol), self.assertRaises(ValueError):
                validate_predictions(self.predictions, self.manifest, protocol)
        broken = self.predictions.copy()
        broken.loc[0, 'split_id'] = 'chronological_test'
        with self.assertRaises(ValueError):
            validate_predictions(broken, self.manifest)
        chronological = self.chronological
        frame = prediction_frame(chronological['test_ids'], chronological['y_test'],
                                 np.zeros(len(chronological['y_test'])), 'schema_check', 'chronological_test')
        validate_predictions(frame, self.manifest, 'chronological')
        with self.assertRaises(ValueError):
            validate_predictions(frame, self.manifest, 'random')

    def make_result(self, experiment=None):
        train = self.metrics.query("model_id == 'lr_precall' and partition == 'train'").iloc[0]
        return result_row(experiment or self.random, self.predictions, model_id='lr_precall',
                          model_name='LR without duration', selected_hyperparameters={'C': 1.0},
                          train_classification_error=train.classification_error,
                          cv_metrics=self.cv)

    def test_result_row_reproduces_verified_metrics_and_cv(self):
        row = self.make_result()
        self.assertEqual(list(row.columns), COMPARISON_COLUMNS)
        validate_comparison(row, 'random')
        expected = self.metrics.query("model_id == 'lr_precall' and partition == 'test'").iloc[0]
        for name in ['balanced_accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']:
            self.assertAlmostEqual(row.iloc[0][name], expected[name], places=12)
        self.assertAlmostEqual(row.iloc[0].test_classification_error, expected.classification_error, places=12)
        self.assertAlmostEqual(row.iloc[0].test_accuracy, expected.accuracy, places=12)
        self.assertAlmostEqual(row.iloc[0].cv_error_mean, expected.cv_error_mean, places=12)
        self.assertAlmostEqual(row.iloc[0].cv_error_sd, expected.cv_error_sd, places=12)
        self.assertAlmostEqual(row.iloc[0].cv_ap_sd, self.cv.average_precision.std(ddof=1), places=12)

    def test_result_row_rejects_mixed_features_protocols_and_cv(self):
        for feature_set, protocol in [('full', 'random'), ('no_duration', 'chronological')]:
            experiment = dict(self.random, feature_set=feature_set, protocol=protocol)
            with self.subTest(feature_set=feature_set, protocol=protocol), self.assertRaises(ValueError):
                self.make_result(experiment)
        for metrics in [self.cv.iloc[:-1], pd.concat([self.cv.iloc[:4], self.cv.iloc[:1]]),
                        self.cv.assign(classification_error=np.nan),
                        self.cv.assign(average_precision=1.01)]:
            with self.assertRaises(ValueError):
                validate_cv_metrics(metrics, self.random)

    def test_result_row_rejects_tampered_experiment_alignment(self):
        for key in ['X_train', 'X_test', 'y_train', 'y_test', 'train_ids', 'test_ids']:
            experiment = dict(self.random)
            experiment[key] = experiment[key].iloc[::-1].copy()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.make_result(experiment)
        experiment = dict(self.random)
        experiment['train_positions'] = experiment['train_positions'][::-1].copy()
        with self.assertRaises(ValueError):
            self.make_result(experiment)

    def test_results_combine_validate_and_keep_protocols_separate(self):
        first = self.make_result()
        second = first.assign(model_id='integration_format_check')
        combined = combine_results([first, second], 'random')
        self.assertEqual(len(combined), 2)
        with self.assertRaises(ValueError):
            combine_results([first, first], 'random')
        with self.assertRaises(ValueError):
            combine_results([first, second.assign(protocol='chronological')], 'random')
        for column, value in [('n_test', 8237), ('test_accuracy', np.nan),
                              ('test_accuracy', 1.01), ('feature_set', 'unknown'),
                              ('selected_hyperparameters', '[]'), ('status', 'unknown')]:
            broken = first.copy()
            broken.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_comparison(broken, 'random')

    def test_export_of_supplied_model_validates_and_preserves_outputs(self):
        class ConstantScore:
            classes_ = np.array([0, 1])

            def predict_proba(self, frame):
                return np.tile([1.0, 0.0], (len(frame), 1))

        model = ConstantScore()
        rows = []
        for fold, (_, valid) in enumerate(self.random['cv']):
            metrics = evaluate(self.random['y_train'].iloc[valid], np.zeros(len(valid)))
            rows.append(dict(fold=fold, classification_error=metrics['classification_error'],
                             average_precision=metrics['average_precision']))
        cv_metrics = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as directory:
            predictions, result = export_result(self.random, model, cv_metrics,
                model_id='constant_format_check', model_name='Constant-score format check',
                selected_hyperparameters={}, output_directory=directory)
            self.assertEqual(len(list(Path(directory).glob('*.csv'))), 2)
            prediction_path = next(Path(directory).glob('*_predictions.csv'))
            validate_predictions(predictions, self.manifest, model_ids=['constant_format_check'])
            pd.testing.assert_frame_equal(load_predictions(prediction_path), predictions,
                                          check_dtype=False)
            self.assertAlmostEqual(result.iloc[0].roc_auc, .5)
            self.assertAlmostEqual(result.iloc[0].average_precision, self.random['y_test'].mean())
            before = {path.name: path.read_bytes() for path in Path(directory).glob('*.csv')}
            with self.assertRaises(FileExistsError):
                export_result(self.random, model, cv_metrics,
                    model_id='constant_format_check', model_name='Constant-score format check',
                    selected_hyperparameters={}, output_directory=directory)
            self.assertEqual(before, {path.name: path.read_bytes() for path in Path(directory).glob('*.csv')})
            with self.assertRaises(ValueError):
                export_result(self.random, model, cv_metrics,
                    model_id='../escape', model_name='Invalid export identifier',
                    selected_hyperparameters={}, output_directory=directory)
            model.classes_ = np.array([1, 0])
            with self.assertRaises(ValueError):
                export_result(self.random, model, cv_metrics,
                    model_id='wrong_class_order', model_name='Invalid class order',
                    selected_hyperparameters={}, output_directory=directory)

    def test_comparison_requires_identifiable_models(self):
        from src.experiment import validate_comparison
        table = pd.read_csv(SHARED / 'model_comparison_random.csv').loc[:, COMPARISON_COLUMNS]
        for column, value in [('model_id', ''), ('model_id', ' '), ('model_name', None)]:
            invalid = table.copy()
            invalid.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                validate_comparison(invalid, 'random')

    def test_pending_rows_do_not_fabricate_metrics_or_duplicate_completed_ids(self):
        completed = self.make_result()
        pending = completed.copy()
        pending.loc[:, COMPARISON_COLUMNS[7:20]] = np.nan
        pending.loc[:, 'status'] = 'pending'
        validate_comparison(pending, 'random')
        with self.assertRaises(ValueError):
            combine_results([completed, pending], 'random')
        pending.loc[0, 'test_accuracy'] = .9
        with self.assertRaises(ValueError):
            validate_comparison(pending, 'random')


if __name__ == '__main__':
    unittest.main()
