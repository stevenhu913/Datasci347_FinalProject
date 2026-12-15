"""Check public documentation, executable adapters, links and lightweight CLIs."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote

import numpy as np
import pandas as pd

from src.evaluation import evaluate
from src.experiment import validate_comparison

ROOT = Path(__file__).resolve().parents[1]


def markdown_anchors(text):
    """GitHub-style heading IDs for the headings used by the project docs."""
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    seen, anchors = {}, set()
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*$', text, flags=re.M):
        label = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', heading)
        label = re.sub(r'<[^>]+>', '', label).lower()
        slug = re.sub(r'[^\w\- ]', '', label).replace(' ', '-')
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f'{slug}-{count}')
    return anchors


class DocumentationTests(unittest.TestCase):
    def test_python_examples_and_supplied_model_adapters(self):
        # The substantive examples moved out of the final academic README into
        # a linked developer reference; their old export/combination checks stay.
        namespace = {}
        previous = Path.cwd()
        try:
            os.chdir(ROOT)
            examples = 0
            for filename in ['README.md', 'HANDOFF.md', 'reports/developer_framework.md']:
                blocks = re.findall(r'```python\n(.*?)```', (ROOT / filename).read_text(), re.S)
                for index, block in enumerate(blocks):
                    examples += 1
                    with self.subTest(filename=filename, block=index):
                        exec(compile(block, filename, 'exec'), namespace)
            self.assertGreaterEqual(examples, 3)

            class ConstantScores:
                """No fitting: exercise the declared classes/probability contract."""
                classes_ = np.array([0, 1])

                def predict_proba(self, X):
                    return np.column_stack([np.ones(len(X)), np.zeros(len(X))])

            with tempfile.TemporaryDirectory() as directory:
                for key, adapter, protocol in [('andy', 'export_andy', 'random'),
                                               ('ahead', 'export_lucas', 'chronological')]:
                    with self.subTest(protocol=protocol):
                        experiment = namespace[key]
                        cv = pd.DataFrame([dict(fold=k, **evaluate(
                            experiment['y_train'].iloc[valid], np.zeros(len(valid))))
                            for k, (_, valid) in enumerate(experiment['cv'])])
                        prediction, result = namespace[adapter](ConstantScores(), cv, {}, directory)
                        validate_comparison(result, protocol)
                        self.assertEqual(len(prediction), 8238)
                        model_id = result.model_id.iloc[0]
                        stem = model_id + '_' + protocol + '_no_duration'
                        loaded = namespace['read_predictions'](
                            Path(directory) / (stem + '_predictions.csv'), model_id, protocol)
                        self.assertEqual(len(loaded), 8238)
                        combined = namespace['replace_result_in_memory'](
                            Path(directory) / (stem + '_result.csv'), model_id, protocol)
                        self.assertTrue(combined.loc[combined.model_id.eq(model_id), 'status'].eq('complete').all())
                        self.assertFalse(combined.model_id.duplicated().any())
                        with self.assertRaises(FileExistsError):
                            namespace[adapter](ConstantScores(), cv, {}, directory)
        finally:
            os.chdir(previous)

    def test_local_documentation_links_and_heading_anchors_exist(self):
        for source in sorted(ROOT.rglob('*.md')):
            if any(part in {'.git', '.venv', 'work', 'tmp', '__pycache__'}
                   for part in source.relative_to(ROOT).parts):
                continue
            for target in re.findall(r'\]\(([^)]+)\)', source.read_text()):
                if '://' in target or target.startswith(('mailto:', 'data:')):
                    continue
                target = unquote(target.strip().strip('<>'))
                path, _, anchor = target.partition('#')
                destination = (source.parent / path).resolve() if path else source
                with self.subTest(filename=str(source.relative_to(ROOT)), target=target):
                    self.assertTrue(destination.exists(), f'Missing local target: {destination}')
                    if anchor and destination.suffix == '.md':
                        self.assertIn(anchor, markdown_anchors(destination.read_text()))

    def test_readme_follows_instructor_section_order(self):
        readme = (ROOT / 'README.md').read_text()
        headings = re.findall(r'^## (.+)$', readme, flags=re.M)
        required = ['Abstract', 'Introduction', 'Experimental Setup', 'Results',
                    'Supplementary Results', 'Discussion', 'Conclusion', 'References']
        self.assertEqual(headings[:len(required)], required)
        for name in ['Steven Hu', 'Andy Wang', 'Lucas Huang', 'Bobby Hu']:
            self.assertIn(name, readme)
        self.assertIn('Reproduction guide', headings)
        self.assertIn('Repository navigation', headings)

    def test_primary_readme_table_matches_canonical_results(self):
        readme = (ROOT / 'README.md').read_text()
        # A refit copy has both tables. Its new table must match on its own.
        if readme.startswith('# Independent refit'):
            readme = readme.split('\n---\n', 1)[0]
        primary = pd.read_csv(ROOT / 'results/shared/model_comparison_random.csv').set_index('model_id')
        labels = {'majority': 'Always no', 'lr_precall': 'Logistic regression',
                  'rf_no_duration': 'Random Forest', 'xgb_no_duration': 'XGBoost'}
        for model_id, label in labels.items():
            row = primary.loc[model_id]
            expected = (f'| {label} | {row.roc_auc:.4f} | {row.average_precision:.4f} | '
                        f'{100 * row.test_classification_error:.2f}% | {100 * row.recall:.2f}% |')
            with self.subTest(model_id=model_id):
                self.assertIn(expected, readme)

    def test_feature_audit_covers_all_predictors_and_exploratory_fit(self):
        audit = (ROOT / 'reports/feature_availability.md').read_text()
        definitions = json.loads((ROOT / 'results/shared/feature_sets.json').read_text())
        # Each original predictor appears as a named table row, not just a count.
        for feature in definitions['full']['features']:
            with self.subTest(feature=feature):
                self.assertRegex(audit, rf'(?m)^\| [^\n]*\(`{re.escape(feature)}`\) \|')
        self.assertEqual(len(definitions['full']['features']), 20)
        self.assertEqual(len(definitions['conservative_precall_candidate']['features']), 10)
        self.assertIn('Exploratory logistic regression', audit)
        self.assertIn('sensitivity/comparison.csv', audit)
        self.assertIn('not mean confirmed absence', (ROOT / 'README.md').read_text())

    def test_documented_reproduction_entry_points_expose_safe_help(self):
        commands = [
            (['-m', 'src.reproduce', 'verify', '--help'], '--output-dir'),
            (['-m', 'src.reproduce', 'full', '--help'], '--output-root'),
            (['-m', 'src.bobby.integration', '--help'], '--check'),
            (['-m', 'src.bobby.targeting', '--help'], '--check'),
        ]
        for arguments, option in commands:
            with self.subTest(arguments=arguments):
                completed = subprocess.run(
                    [sys.executable, *arguments], cwd=ROOT, text=True,
                    capture_output=True, timeout=30, check=False)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn(option, completed.stdout)


if __name__ == '__main__':
    unittest.main()
