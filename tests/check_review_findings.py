"""Isolated fault-injection checks of reporting; never runs inference.

Copies inputs into TemporaryDirectory, runs the real analyze.py, and writes
results/review_regression.json. Existing project files are hash-checked unchanged.
Every injected failure must be rejected without changing report outputs.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/review_regression.json'
FIGURES = [f'fig{i}_{name}.png' for i, name in enumerate(
    ('accuracy', 'cycles_memory', 'layer_breakdown', 'roofline', 'bus_sweep'), 1)]
GUARDED_RUNNER = '''
import runpy
import os
from pathlib import Path
from unittest.mock import patch
from matplotlib.figure import Figure
def forbidden(*args, **kwargs):
    raise RuntimeError('INFERENCE_FORBIDDEN_DURING_REVIEW')
original_savefig = Figure.savefig
def guarded_savefig(self, fname, *args, **kwargs):
    if os.environ.get('REVIEW_RENDER_FAILURE') and 'fig2_' in str(fname):
        raise RuntimeError('INJECTED_RENDER_FAILURE')
    return original_savefig(self, fname, *args, **kwargs)
with patch('lenet.data.load_mnist', forbidden), \\
     patch('lenet.quant.int_forward', forbidden), \\
     patch('rvsim.kernels.run_matmul', forbidden), \\
     patch.object(Figure, 'savefig', guarded_savefig):
    runpy.run_path(str(Path.cwd() / 'analyze.py'), run_name='__main__')
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    return {p.relative_to(ROOT).as_posix(): digest(p)
            for p in ROOT.rglob('*')
            if p.is_file() and p != OUTPUT and '.git' not in p.parts
            and '__pycache__' not in p.parts}


def edit_json(path, mutate):
    data = json.loads(path.read_text(encoding='utf-8'))
    mutate(data)
    path.write_text(json.dumps(data), encoding='utf-8')


def prepare(root):
    for name in ('analyze.py', 'run_sim.py', 'result_checks.py', 'design_sweep.py', 'measure_accuracy.py'):
        shutil.copyfile(ROOT/name, root/name)
    for folder in ('lenet', 'rvsim'):
        (root/folder).mkdir()
        for source in (ROOT/folder).glob('*.py'):
            shutil.copyfile(source, root/folder/source.name)
    for folder, pattern in (('checkpoints', '*.pkl'), ('data/mnist', 't10k*.gz'),
                            ('tests', 'validate_hybrid.py'), ('results', '*.json')):
        (root/folder).mkdir(parents=True, exist_ok=True)
        for source in (ROOT/folder).glob(pattern):
            if source != OUTPUT:
                shutil.copyfile(source, root/folder/source.name)
    (root/'results/figs').mkdir()
    for name in FIGURES:
        (root/'results/figs'/name).write_bytes(b'PREEXISTING_FIGURE_SENTINEL')
    (root/'results/summary.md').write_text('PREEXISTING_SUMMARY_SENTINEL', encoding='utf-8')


def run_case(case):
    with tempfile.TemporaryDirectory(prefix='final_project_review_') as tmp:
        root = Path(tmp)
        prepare(root)
        res = root/'results'
        injection = {}
        if case == 'changed_checkpoint':
            path = root/'checkpoints/int_qat_int4.pkl'
            before = digest(path)
            # Valid pickle readers ignore trailing bytes; this tests the promised
            # byte-identity contract without invoking or retraining the model.
            with path.open('ab') as f:
                f.write(b'REVIEW_CHECKPOINT_VERSION_CHANGE')
            injection = dict(before_sha256=before, after_sha256=digest(path))
        elif case == 'changed_dataset':
            path = root/'data/mnist/t10k-labels-idx1-ubyte.gz'
            before = digest(path)
            with path.open('ab') as f:
                f.write(b'REVIEW_DATASET_VERSION_CHANGE')
            injection = dict(before_sha256=before, after_sha256=digest(path))
        elif case == 'changed_validation_script':
            path = root/'tests/validate_hybrid.py'
            before = digest(path)
            with path.open('ab') as f:
                f.write(b'\n# REVIEW_VALIDATION_VERSION_CHANGE\n')
            injection = dict(before_sha256=before, after_sha256=digest(path))
        elif case == 'invalid_sim_signature':
            edit_json(res/'sim.json', lambda d: d['int4/gemm_hybrid'].update(signature='INVALID_REVIEW_SIGNATURE'))
        elif case == 'inconsistent_sweep':
            # Same config/bus as sim.json, but intentionally different cycle count.
            def inconsistent_sweep(data):
                data['results']['int4/gemm_hybrid/bus4'] = 68029
                # Keep the checksum valid to exercise the independent cross-check.
                data['values_sha256'] = hashlib.sha256(json.dumps(data['results'], sort_keys=True,
                                                                allow_nan=False).encode()).hexdigest()
            edit_json(res/'design_sweep.json', inconsistent_sweep)
            injection = dict(sim_cycles=58029, sweep_cycles=68029)
        elif case == 'stale_validation_source':
            edit_json(res/'hybrid_validation.json', lambda d: d.update(source_signature='STALE_REVIEW_SOURCE'))
        elif case == 'missing_sweep_metadata':
            edit_json(res/'design_sweep.json', lambda d: d.pop('metadata'))
        elif case == 'changed_sweep_value':
            edit_json(res/'design_sweep.json', lambda d: d['results'].update({'int4/gemm_hybrid/bus8': 12345}))
        elif case == 'changed_sweep_script':
            with (root/'design_sweep.py').open('ab') as f:
                f.write(b'\n# changed sweep runner\n')
        elif case == 'partial_validation':
            edit_json(res/'hybrid_validation.json', lambda d: d['configs']['int4'].update(images=128))
        elif case == 'missing_validation':
            (res/'hybrid_validation.json').unlink()
        elif case == 'missing_int16_accuracy':
            edit_json(res/'accuracy.json', lambda d: d.pop('ptq_int16_acc32'))
        elif case == 'missing_sim_mode':
            edit_json(res/'sim.json', lambda d: d.pop('int4/gemm_hybrid'))
        elif case == 'changed_int8_checkpoint':
            with (root/'checkpoints/int_qat_int8.pkl').open('ab') as f:
                f.write(b'CHANGED_INT8_MODEL')
        elif case == 'changed_ptq_checkpoint':
            with (root/'checkpoints/int_ptq_int8.pkl').open('ab') as f:
                f.write(b'CHANGED_PTQ_MODEL')
        elif case == 'changed_accuracy_value':
            edit_json(res/'accuracy.json', lambda d: d.update(fp32=0.5))
        elif case == 'changed_accuracy_script':
            with (root/'measure_accuracy.py').open('ab') as f:
                f.write(b'\n# CHANGED_ACCURACY_SCRIPT\n')
        elif case == 'missing_accuracy_manifest':
            (res/'accuracy_manifest.json').unlink()
        elif case not in ('baseline', 'render_failure'):
            raise ValueError(case)
        tracked = [res/'summary.md', *[res/'figs'/name for name in FIGURES]]
        before = {p: digest(p) for p in tracked}
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(root/'mpl-cache'))
        if case == 'render_failure':
            env['REVIEW_RENDER_FAILURE'] = '1'
        run = subprocess.run([sys.executable, '-B', '-c', GUARDED_RUNNER], cwd=root,
                             env=env, capture_output=True, text=True, timeout=90)
        summary = (res/'summary.md').read_text(encoding='utf-8')
        result = dict(case=case, injection=injection, exit_code=run.returncode,
                      accepted=run.returncode == 0,
                      inference_attempted='INFERENCE_FORBIDDEN_DURING_REVIEW' in run.stderr,
                      changed_outputs=[p.relative_to(root).as_posix() for p in tracked if digest(p) != before[p]],
                      retained_old_summary=summary == 'PREEXISTING_SUMMARY_SENTINEL',
                      error_tail=run.stderr.splitlines()[-3:] if run.returncode else [])
        if case == 'inconsistent_sweep':
            result['inconsistent_sweep_appears_in_report'] = '| int4 | 68029 |' in summary
            result['original_sim_cycles_appear_in_report'] = '| int4 | 65,141 | 58,029 |' in summary
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result


def main():
    before = snapshot()
    cases = [run_case(case) for case in ('baseline', 'changed_checkpoint', 'changed_dataset',
             'changed_validation_script', 'invalid_sim_signature', 'inconsistent_sweep', 'stale_validation_source',
             'missing_sweep_metadata', 'changed_sweep_script', 'partial_validation', 'missing_validation',
             'missing_int16_accuracy', 'missing_sim_mode', 'changed_int8_checkpoint', 'render_failure',
             'changed_ptq_checkpoint', 'changed_accuracy_value', 'changed_accuracy_script', 'missing_accuracy_manifest',
             'changed_sweep_value')]
    unchanged = before == snapshot()
    if not unchanged or any(c['inference_attempted'] for c in cases):
        raise AssertionError('Isolation or no-inference guard failed')
    if not cases[0]['accepted']:
        raise AssertionError('Baseline report generation failed; injected cases cannot establish findings')
    failures = [c['case'] for c in cases[1:] if c['accepted'] or c['changed_outputs']
                or not c['retained_old_summary']]
    report = dict(scope='Real report generator in temporary copies; no training, inference, or design sweep executed.',
                  project_files_unchanged=unchanged,
                  all_passed=not failures, failed_cases=failures,
                  script_sha256=digest(Path(__file__)),
                  reviewed_source_sha256={name: digest(ROOT/name) for name in ('analyze.py', 'design_sweep.py', 'run_sim.py', 'result_checks.py')},
                  cases=cases)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved:', OUTPUT, flush=True)
    if failures:
        raise AssertionError(f'Unexpected acceptance or output mutation: {failures}')


if __name__ == '__main__':
    main()
