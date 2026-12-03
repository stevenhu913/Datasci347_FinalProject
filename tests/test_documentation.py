"""Execute the README/HANDOFF Python snippets and their export adapters."""
import os
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluation import evaluate
from src.experiment import validate_comparison

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_python_examples_and_supplied_model_adapters(self):
        namespace = {}
        previous = Path.cwd()
        try:
            os.chdir(ROOT)
            for filename in ['README.md', 'HANDOFF.md']:
                blocks = re.findall(r'```python\n(.*?)```', (ROOT/filename).read_text(), re.S)
                self.assertTrue(blocks)
                for index, block in enumerate(blocks):
                    with self.subTest(filename=filename, block=index):
                        exec(compile(block, filename, 'exec'), namespace)
            # Exercise the documentation adapters with a constant-score test double;
            # this performs no fitting or teammate modeling.
            class ConstantScores:
                classes_ = np.array([0, 1])

                def predict_proba(self, X):
                    return np.column_stack([np.ones(len(X)), np.zeros(len(X))])

            with tempfile.TemporaryDirectory() as directory:
                for key, adapter, protocol in [('andy', 'export_andy', 'random'),
                                               ('ahead', 'export_lucas', 'chronological')]:
                    experiment = namespace[key]
                    cv = pd.DataFrame([dict(fold=k, **evaluate(
                        experiment['y_train'].iloc[valid], np.zeros(len(valid))))
                        for k, (_, valid) in enumerate(experiment['cv'])])
                    prediction, result = namespace[adapter](ConstantScores(), cv, {}, directory)
                    validate_comparison(result, protocol)
                    model_id = result.model_id.iloc[0]
                    stem = model_id+'_'+protocol+'_no_duration'
                    loaded = namespace['read_future_predictions'](
                        Path(directory)/(stem+'_predictions.csv'), model_id, protocol)
                    self.assertEqual(len(loaded), 8238)
                    combined = namespace['integrate_completed_result'](
                        Path(directory)/(stem+'_result.csv'), model_id, protocol)
                    self.assertTrue(combined.loc[combined.model_id.eq(model_id), 'status'].eq('complete').all())
        finally:
            os.chdir(previous)

    def test_local_documentation_links_exist(self):
        for filename in ['README.md', 'HANDOFF.md', 'data/README.md']:
            source = ROOT/filename
            for target in re.findall(r'\]\(([^)]+)\)', source.read_text()):
                if '://' in target or target.startswith('#'):
                    continue
                with self.subTest(filename=filename, target=target):
                    self.assertTrue((source.parent/target.split('#')[0]).exists())


if __name__ == '__main__':
    unittest.main()
