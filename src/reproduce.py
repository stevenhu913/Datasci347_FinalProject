"""Verify saved results or rerun the team workflows in an isolated directory.

Examples (from the repository root)::

    python -m src.reproduce verify --output-dir work/verification
    python -m src.reproduce full --output-root work/full-reproduction --jobs 4

The quick path validates saved predictions and recomputes metrics; it does not
rerun hyperparameter searches. The full path copies the project, regenerates
member results in that copy, and records subprocess logs and measured timings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SEED = 347
COPY_ENTRIES = (
    'src', 'tests', 'notebooks', 'results', 'reports', 'data', '.github',
    'README.md', 'REPRODUCING.md', 'requirements.txt', '.gitignore', '.gitattributes',
)
PROTECTED = ('src', 'tests', 'notebooks', 'results', 'reports', 'data', '.github')
PACKAGES = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'xgboost',
            'reportlab', 'pypdf', 'nbformat', 'nbclient', 'ipykernel', 'certifi')


def environment_record():
    """Report installed versions without importing or fitting any ML model."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        'python': sys.version, 'python_executable': sys.executable,
        'platform': sys.platform, 'operating_system': __import__('platform').platform(),
        'packages': versions, 'seed': SEED,
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_destination(destination, *, root=ROOT, require_empty=False):
    """Reject source trees, ancestors, and published directories as outputs."""
    destination, root = Path(destination).expanduser().resolve(), Path(root).resolve()
    if destination == root or destination in root.parents:
        raise ValueError('Choose a separate output directory, not the project or its ancestor')
    for name in PROTECTED:
        protected = root / name
        if destination == protected or protected in destination.parents:
            raise ValueError(f'Output must not overwrite the published {name}/ directory')
    if destination.exists() and not destination.is_dir():
        raise ValueError('Output destination must be a directory')
    if require_empty and destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Full reproduction requires a new or empty output directory')
    return destination


def source_artifact_hashes(root=ROOT):
    """Fingerprint published artifacts; omit raw acquisition and local runtime files."""
    root = Path(root)
    result = {}
    for name in ('results', 'reports', 'notebooks'):
        for path in sorted((root / name).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def copy_project(destination, *, root=ROOT):
    """Copy explicit project entries only, avoiding recursive output or local secrets."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    ignored = shutil.ignore_patterns(
        '__pycache__', '*.pyc', '.ipynb_checkpoints', '.DS_Store',
        '.env', '.env.*', '*.pem', '*.key', 'credentials*.json',
    )
    for name in COPY_ENTRIES:
        source = root / name
        if not source.exists():
            continue
        target = destination / name
        if name == 'data':
            target.mkdir()
            # Raw inputs are acquired independently or explicitly checksum-verified.
            for item in source.iterdir():
                if item.is_file() and item.suffix.lower() in {'.md', '.py', '.txt'}:
                    shutil.copy2(item, target / item.name)
        elif source.is_dir():
            shutil.copytree(source, target, ignore=ignored)
        else:
            shutil.copy2(source, target)
    return destination


def prepare_full_workspace(output_root, *, root=ROOT, raw_data=None):
    output_root = validate_destination(output_root, root=root, require_empty=True)
    output_root.mkdir(parents=True, exist_ok=True)
    project = copy_project(output_root / 'project', root=root)
    for member in ('steven', 'andy', 'lucas', 'bobby'):
        # Delete generated outputs only inside the newly created copy. Shared
        # provenance, manifest, CV assignments and internal adapters remain.
        shutil.rmtree(project / 'results' / member, ignore_errors=False)
    # The replication report links to this note, which training does not regenerate.
    note = Path('results/bobby/INTEGRATION_COMPATIBILITY.md')
    source_note = Path(root) / note
    if source_note.is_file():
        (project / note).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_note, project / note)
    if raw_data is not None:
        source = Path(raw_data).expanduser().resolve()
        expected = json.loads((project / 'results/shared/data_provenance.json').read_text())['sha256']
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError('Supplied raw data does not match the official committed SHA-256')
        target = project / 'data/raw/bank-additional-full.csv'
        target.parent.mkdir(parents=True)
        shutil.copy2(source, target)
        (target.parent / 'acquisition.json').write_text(json.dumps({
            'method': 'explicit_checksum_verified_cache', 'sha256': digest,
            'official_source': 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip',
        }, indent=2) + '\n')
    return output_root, project


def step_commands(project, *, jobs=4, in_process=False):
    """The member CLIs and their order are explicit; no algorithms are duplicated."""
    python = sys.executable
    steven = [python, '-m', 'src.steven.run']
    if in_process:
        steven.append('--in-process')
    return [
        ('acquire_data', [python, '-c',
                          'from src.data import load_data; '
                          'from src.validation import validate_raw_data; '
                          'df=load_data(); print(validate_raw_data()); print(df.shape)']),
        ('steven', steven),
        ('sensitivity', [python, '-m', 'src.sensitivity', '--output-dir', 'results/steven/sensitivity']),
        ('andy', [python, '-m', 'src.andy.random_forest', '--output-dir', 'results/andy', '--jobs', str(jobs)]),
        ('lucas', [python, '-m', 'src.lucas.xgboost_temporal', '--protocol', 'both', '--output-dir', 'results/lucas']),
        ('bobby', [python, '-m', 'src.bobby.leakage', '--output-dir', 'results/bobby', '--jobs', str(jobs), '--retune']),
        ('integration', [python, '-m', 'src.bobby.integration', '--output-dir', 'results/shared']),
        ('targeting', [python, '-m', 'src.bobby.targeting', '--output-dir', 'results/bobby/targeting',
                       '--report-path', 'reports/targeting_results.md']),
        ('verification', [python, '-m', 'src.reproduce', 'verify', '--output-dir', str(Path(project).parent / 'verification')]),
    ]


def run_step(name, command, *, project, output_root, record):
    log = Path(output_root) / 'logs' / f'{name}.log'
    log.parent.mkdir(exist_ok=True)
    runtime = Path(output_root) / 'runtime'
    runtime.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(runtime / 'matplotlib'),
               IPYTHONDIR=str(runtime / 'ipython'), JUPYTER_RUNTIME_DIR=str(runtime / 'jupyter'),
               PYTHONHASHSEED=str(SEED))
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(variable, '1')
    started = perf_counter()
    step = {'name': name, 'command': command, 'started_utc': utc_now(), 'log': str(log)}
    print(f'Running {name}; log: {log}', flush=True)
    with log.open('w') as stream:
        completed = subprocess.run(command, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT)
    step.update(seconds=perf_counter() - started, returncode=completed.returncode, finished_utc=utc_now())
    record['steps'].append(step)
    checkpoint = 'verification.json' if record.get('mode') == 'saved_artifact_verification' else 'acceptance.json'
    (Path(output_root) / checkpoint).write_text(json.dumps(record, indent=2) + '\n')
    print(f'{name}: exit {completed.returncode}, {step["seconds"]:.2f} seconds', flush=True)
    if completed.returncode:
        tail = '\n'.join(log.read_text(errors='replace').splitlines()[-25:])
        raise RuntimeError(f'{name} failed; see {log}\n{tail}')
    return step


def verify_saved(output_dir=None, *, run_tests=True):
    """Recompute published tables from validated saved scores, then run tests."""
    output = validate_destination(output_dir or ROOT / 'work/verification')
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    record = {'mode': 'saved_artifact_verification', 'started_utc': utc_now(),
              'environment': environment_record(), 'steps': [], 'status': 'running'}
    before = source_artifact_hashes()
    try:
        from .data import load_data, load_manifest, cv_indices
        from .validation import validate_raw_data, validate_cv_indices
        from sklearn.model_selection import TimeSeriesSplit
        from .bobby.integration import run as integrate
        from .bobby.targeting import OVERLAP_PAIRS, run as target
        from .sensitivity import check_saved
        frame = load_data()
        manifest = load_manifest(frame)
        _, folds = cv_indices(manifest)
        validate_cv_indices(folds, 32950, 'random')
        validate_cv_indices(list(TimeSeriesSplit(n_splits=5).split(range(32950))), 32950, 'chronological')
        record['data'] = {
            'sha256': validate_raw_data(), 'n_records': len(frame), 'positive': int(frame.y.sum()),
            'random_train': int(manifest.random_partition.eq('train').sum()),
            'random_test': int(manifest.random_partition.eq('test').sum()),
            'random_test_positive': int(manifest.loc[manifest.random_partition.eq('test'), 'y'].sum()),
            'pdays_sentinel_inconsistencies': int((frame.pdays.eq(999) & frame.previous.gt(0)).sum()),
        }
        comparisons = integrate(root=ROOT, output_dir=ROOT / 'results/shared', check=True)
        budgets = target(root=ROOT, output_dir=ROOT / 'results/bobby/targeting',
                         report_path=ROOT / 'reports/targeting_results.md', check=True)
        record['completed_comparisons'] = {name: len(table) for name, table in comparisons.items()}
        record['targeting_rows'] = len(budgets)
        record['overlap_pairs'] = len(OVERLAP_PAIRS)
        record['sensitivity_rows'] = len(check_saved())
        if run_tests:
            step = run_step('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                            project=ROOT, output_root=output, record=record)
            log = Path(step['log']).read_text(errors='replace')
            count = re.search(r'Ran (\d+) tests? in ([0-9.]+)s', log)
            if not count:
                raise RuntimeError('Could not identify the unittest result count in its log')
            skipped = re.search(r'^OK \(skipped=(\d+)\)', log, flags=re.M)
            record['tests'] = {'count': int(count[1]), 'skipped': int(skipped[1]) if skipped else 0,
                               'unittest_seconds': float(count[2]), 'status': 'passed'}
        else:
            record['tests'] = {'status': 'not_requested'}
        if source_artifact_hashes() != before:
            raise RuntimeError('Verification unexpectedly changed a published artifact')
        record.update(status='passed', published_artifacts_unchanged=True)
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record.update(finished_utc=utc_now(), total_seconds=perf_counter() - start)
        (output / 'verification.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def full_reproduction(output_root, *, jobs=4, raw_data=None, in_process=False):
    if jobs < 1:
        raise ValueError('jobs must be a positive integer')
    start = perf_counter()
    before = source_artifact_hashes()
    output, project = prepare_full_workspace(output_root, raw_data=raw_data)
    record = {'mode': 'full_experimental_reproduction', 'started_utc': utc_now(),
              'environment': environment_record(), 'project_copy': str(project),
              'source_root': str(ROOT), 'steps': [], 'status': 'running',
              'scope': 'Steven notebook executes; Andy, Lucas and Bobby supported source workflows rerun. '
                       'No claim that their display-only notebooks were re-executed.'}
    try:
        for name, command in step_commands(project, jobs=jobs, in_process=in_process):
            if name == 'verification':
                from .replication import document_refit
                record['refit_differences'] = document_refit(ROOT, project)
            run_step(name, command, project=project, output_root=output, record=record)
        if source_artifact_hashes() != before:
            raise RuntimeError('Source published artifacts changed during isolated reproduction')
        record.update(status='passed', source_published_artifacts_unchanged=True)
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record.update(finished_utc=utc_now(), total_seconds=perf_counter() - start)
        (output / 'acceptance.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='mode', required=True)
    quick = subparsers.add_parser('verify', help='recompute saved metrics and targeting, validate artifacts, and run tests')
    quick.add_argument('--output-dir', type=Path, default=ROOT / 'work/verification')
    quick.add_argument('--skip-tests', action='store_true', help='artifact verification only; report explicitly omits test execution')
    full = subparsers.add_parser('full', help='rerun existing team workflows in a new isolated directory')
    full.add_argument('--output-root', type=Path, required=True)
    full.add_argument('--jobs', type=int, default=4)
    full.add_argument('--in-process', action='store_true',
                      help='Run the analysis notebook via IPython without Jupyter sockets')
    full.add_argument('--raw-data', type=Path, help='optional cache of the exact official CSV; SHA-256 is checked before use')
    args = parser.parse_args(argv)
    try:
        record = (verify_saved(args.output_dir, run_tests=not args.skip_tests) if args.mode == 'verify'
                  else full_reproduction(args.output_root, jobs=args.jobs, raw_data=args.raw_data, in_process=args.in_process))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
