"""Validate the published notebooks without inventing or clearing execution output."""
from pathlib import Path
import ast
import re
import unittest

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NAMES = ('steven_analysis.ipynb', 'andy_random_forest.ipynb',
         'lucas_xgboost_temporal.ipynb', 'bobby_leakage.ipynb')


class NotebookIntegrityTests(unittest.TestCase):
    def test_all_four_notebooks_have_valid_structure_and_authored_narrative(self):
        for name in NAMES:
            with self.subTest(notebook=name):
                notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
                nbformat.validate(notebook)
                self.assertTrue(notebook.cells[0].cell_type == 'markdown')
                self.assertGreater(len(notebook.cells[0].source.strip()), 80)
                self.assertTrue(any(cell.cell_type == 'markdown' and
                                    re.search(r'conclusion|caveats|limitations', cell.source, re.I)
                                    for cell in notebook.cells))

    def test_code_cells_are_portable_python_with_genuine_saved_execution(self):
        for name in NAMES:
            notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
            code = [cell for cell in notebook.cells if cell.cell_type == 'code']
            self.assertTrue(code, name)
            for number, cell in enumerate(code):
                with self.subTest(notebook=name, code_cell=number):
                    ast.parse(cell.source)
                    self.assertIsInstance(cell.execution_count, int)
                    self.assertGreater(cell.execution_count, 0)
                    self.assertNotRegex(cell.source, r'/Users/|/home/|[A-Z]:\\')

    def test_no_saved_tracebacks(self):
        for name in NAMES:
            notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
            errors = [output for cell in notebook.cells
                      for output in cell.get('outputs', [])
                      if output.output_type == 'error']
            self.assertEqual(errors, [], name)


if __name__ == '__main__':
    unittest.main()
