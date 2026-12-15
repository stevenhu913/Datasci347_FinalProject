"""Safety and portability checks for the reproduction entry points (no retraining)."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.reproduce import (ROOT, copy_project, environment_record,
                           prepare_full_workspace, run_step,
                           source_artifact_hashes, step_commands,
                           validate_destination)


def fixture(directory):
    root = Path(directory) / 'source'
    for name in ('src', 'tests', 'notebooks', 'reports', 'data/raw',
                 'results/shared', 'results/steven', 'results/andy',
                 'results/lucas', 'results/bobby'):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / 'README.md').write_text('fixture\n')
    (root / 'src/entry.py').write_text('print("fixture")\n')
    (root / 'data/README.md').write_text('official source\n')
    (root / 'data/raw/secret.csv').write_text('must not be copied\n')
    (root / 'src/.env').write_text('must not be copied\n')
    (root / 'src/credentials_local.json').write_text('{}\n')
    (root / 'work').mkdir()
    (root / 'work/development.log').write_text('local\n')
    for name in ('steven', 'andy', 'lucas', 'bobby'):
        (root / 'results' / name / 'saved.csv').write_text('reference\n')
    (root / 'results/shared/split_manifest.csv').write_text('immutable manifest\n')
    return root


class ReproductionTests(unittest.TestCase):
    def test_destinations_cannot_overwrite_source_or_published_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            forbidden = [root, root.parent, root / 'results', root / 'results/shared/run',
                         root / 'notebooks/new', root / 'src/output', root / 'data/raw/output']
            for destination in forbidden:
                with self.subTest(destination=destination), self.assertRaises(ValueError):
                    validate_destination(destination, root=root)
            self.assertEqual(validate_destination(root / 'work/new', root=root), (root / 'work/new').resolve())

    def test_full_run_requires_empty_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            destination = root / 'work/used'
            destination.mkdir()
            (destination / 'saved.txt').write_text('preserve\n')
            with self.assertRaises(FileExistsError):
                validate_destination(destination, root=root, require_empty=True)
            self.assertEqual((destination / 'saved.txt').read_text(), 'preserve\n')

    def test_copy_omits_local_raw_secrets_and_recursive_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            destination = root / 'work/copy'
            copy_project(destination, root=root)
            self.assertTrue((destination / 'src/entry.py').exists())
            self.assertTrue((destination / 'results/shared/split_manifest.csv').exists())
            for name in ('data/raw', 'src/.env', 'src/credentials_local.json', 'work'):
                self.assertFalse((destination / name).exists(), name)

    def test_full_workspace_clears_only_copied_member_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            before = source_artifact_hashes(root)
            output, project = prepare_full_workspace(root / 'work/full', root=root)
            self.assertEqual(project, output / 'project')
            for member in ('steven', 'andy', 'lucas', 'bobby'):
                self.assertFalse((project / 'results' / member).exists())
                self.assertTrue((root / 'results' / member / 'saved.csv').exists())
            self.assertTrue((project / 'results/shared/split_manifest.csv').exists())
            self.assertEqual(source_artifact_hashes(root), before)

    def test_full_workspace_preserves_static_note_but_clears_generated_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            note = Path('results/bobby/INTEGRATION_COMPATIBILITY.md')
            (root / note).write_text('Static documentation\n')
            _, project = prepare_full_workspace(root / 'work/full', root=root)
            self.assertEqual((project / note).read_bytes(), (root / note).read_bytes())
            self.assertFalse((project / 'results/bobby/saved.csv').exists())
            self.assertTrue((root / 'results/bobby/saved.csv').is_file())

    def test_supplied_raw_cache_requires_matching_official_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            raw = Path(directory) / 'raw.csv'
            raw.write_text('example official bytes\n')
            digest = hashlib.sha256(raw.read_bytes()).hexdigest()
            (root / 'results/shared/data_provenance.json').write_text(json.dumps({'sha256': digest}))
            _, project = prepare_full_workspace(root / 'work/good', root=root, raw_data=raw)
            self.assertEqual((project / 'data/raw/bank-additional-full.csv').read_bytes(), raw.read_bytes())
            raw.write_text('different bytes\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                prepare_full_workspace(root / 'work/bad', root=root, raw_data=raw)

    def test_orchestration_uses_existing_clis_and_complete_grid(self):
        commands = dict(step_commands(Path('/portable/run/project'), jobs=3))
        self.assertEqual(list(commands), ['acquire_data', 'steven', 'sensitivity', 'andy', 'lucas', 'bobby',
                                          'integration', 'targeting', 'verification'])
        self.assertIn('src.steven.run', commands['steven'])
        self.assertNotIn('--in-process', commands['steven'])
        offline = dict(step_commands(Path('/portable/run/project'), in_process=True))
        self.assertIn('--in-process', offline['steven'])
        self.assertIn('src.sensitivity', commands['sensitivity'])
        self.assertIn('--retune', commands['bobby'])
        self.assertEqual(commands['andy'][-1], '3')
        self.assertIn('both', commands['lucas'])
        self.assertNotIn(str(ROOT), ' '.join(commands['verification']))

    def test_socket_free_execution_keeps_rich_output_and_propagates_errors(self):
        code = """
import nbformat as nb
from src.steven.run import execute_in_process
book = nb.v4.new_notebook(cells=[
    nb.v4.new_code_cell("from IPython.display import display, Markdown; n = 7"),
    nb.v4.new_code_cell("display(Markdown(str(n))); print(n + 2)"),
])
execute_in_process(book)
assert [c.execution_count for c in book.cells] == [1, 2]
assert book.cells[1].outputs[0].data['text/markdown'] == '7'
assert book.cells[1].outputs[1].text.strip() == '9'
try:
    execute_in_process(nb.v4.new_notebook(cells=[nb.v4.new_code_cell("1/0")]))
except ZeroDivisionError:
    pass
else:
    raise AssertionError("The cell exception was lost")
"""
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, timeout=30)

    def test_step_records_actual_exit_status_timing_and_log(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {'steps': []}
            step = run_step('pass', [sys.executable, '-c', 'print("worked")'],
                            project=directory, output_root=directory, record=record)
            self.assertEqual(step['returncode'], 0)
            self.assertGreater(step['seconds'], 0)
            self.assertIn('worked', Path(step['log']).read_text())
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                run_step('fail', [sys.executable, '-c', 'raise SystemExit(7)'],
                         project=directory, output_root=directory, record=record)
            self.assertEqual(record['steps'][-1]['returncode'], 7)
            saved = json.loads((Path(directory) / 'acceptance.json').read_text())
            self.assertEqual(saved['steps'][-1]['returncode'], 7)

    def test_help_commands_do_not_run_experiments(self):
        before = {k: v for k, v in source_artifact_hashes().items()
                  if k.startswith(('results/', 'notebooks/'))}
        for command in (['src.reproduce', '--help'], ['src.reproduce', 'full', '--help'],
                        ['src.reproduce', 'verify', '--help'], ['src.steven.run', '--help']):
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, '-m', *command], cwd=ROOT,
                                        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout.lower())
        after = {k: v for k, v in source_artifact_hashes().items()
                 if k.startswith(('results/', 'notebooks/'))}
        self.assertEqual(after, before)

    def test_environment_record_reports_installed_versions_and_seed(self):
        record = environment_record()
        self.assertEqual(record['seed'], 347)
        self.assertEqual(record['python_executable'], sys.executable)
        self.assertTrue(record['packages']['numpy'])
        self.assertTrue(record['operating_system'])

    def test_dependency_pins_have_no_duplicate_names(self):
        requirements = (ROOT / 'requirements.txt').read_text().splitlines()
        names = [line.split('==')[0].lower() for line in requirements if line and not line.startswith('#')]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all('==' in line for line in requirements if line and not line.startswith('#')))


if __name__ == '__main__':
    unittest.main()
