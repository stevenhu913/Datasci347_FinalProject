"""Check training-only transformation state without fitting a classifier."""
import unittest
import warnings

import numpy as np

from src.config import CATEGORICAL
from src.experiment import load_experiment
from src.preprocessing import make_preprocessor, split_pdays


class FoldLocalPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiment = load_experiment('random', 'no_duration')
        cls.fit, cls.valid = cls.experiment['cv'][0]
        cls.training = cls.experiment['X_train'].iloc[cls.fit]
        cls.preprocessor = make_preprocessor(False).fit(cls.training)

    def test_scaler_statistics_use_fitting_rows_only(self):
        pre = self.preprocessor
        numeric = pre.transformers_[0][2]
        np.testing.assert_allclose(pre.named_transformers_['numeric'].mean_,
                                   self.training[numeric].mean().to_numpy())
        self.assertFalse(np.array_equal(pre.named_transformers_['numeric'].mean_,
                                        self.experiment['X_train'][numeric].mean().to_numpy()))
        expected_pdays = split_pdays(self.training[['pdays']]).mean(axis=0)
        np.testing.assert_allclose(pre.named_transformers_['pdays']['scale'].mean_, expected_pdays)
        before = pre.named_transformers_['numeric'].mean_.copy()
        shifted = self.experiment['X_train'].iloc[self.valid[:2]].copy()
        shifted.loc[:, numeric] = shifted[numeric] + 100000
        pre.transform(shifted)
        np.testing.assert_array_equal(before, pre.named_transformers_['numeric'].mean_)

    def test_categories_are_training_local_and_unseen_levels_do_not_refit(self):
        pre = self.preprocessor
        encoder = pre.named_transformers_['categorical']
        for name, categories, dropped in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_):
            self.assertEqual(categories.tolist(), sorted(self.training[name].unique().tolist()))
            self.assertEqual(dropped, 0)
        before = [c.copy() for c in encoder.categories_]
        probe = self.training.iloc[:1].copy()
        probe.loc[:, 'job'] = 'heldout_only_category'
        with warnings.catch_warnings(record=True):
            transformed = pre.transform(probe)
        self.assertTrue(np.isfinite(transformed).all())
        for first, last in zip(before, encoder.categories_):
            np.testing.assert_array_equal(first, last)
        self.assertNotIn('heldout_only_category', encoder.categories_[0])

    def test_sentinel_and_feature_dimensions_preserve_information_boundaries(self):
        np.testing.assert_array_equal(split_pdays(np.array([[999], [0], [5]])),
                                      [[0, 1], [0, 0], [5, 0]])
        names = self.preprocessor.get_feature_names_out()
        self.assertEqual(len(names), 53)
        self.assertTrue({'pdays_days_or_zero', 'pdays_sentinel_999'}.issubset(names))
        self.assertFalse({'duration', 'row_id', 'y', 'never_contacted'} & set(names))
        full = load_experiment('random', 'full')
        pre = make_preprocessor(True).fit(full['X_train'].iloc[self.fit])
        self.assertEqual(len(pre.get_feature_names_out()), 54)
        self.assertIn('duration', pre.get_feature_names_out())


if __name__ == '__main__':
    unittest.main()
