"""Independent single-layer LUT machine-code validation.

Both FC layers execute RV32 on every test image: selected FC uses LUT and the
other uses hybrid GEMM. Convolutions use NumPy in the 10k check; a separate
sample executes all five matmuls in RV32. Does not modify device or main reports.
"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from lenet.data import _read
from lenet.quant import int_forward
from rvsim.kernels import run_matmul
from demos.run_lut_experiments import selected_images


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_mode(name, selected):
    if selected not in ('fc1', 'fc2'):
        raise ValueError('Single-layer target must be fc1 or fc2')
    return 'lut' if name == selected else 'gemm_hybrid'


def assert_route(stats, name, selected):
    expected = name == selected
    if ('lut_run' in stats.by_class) != expected:
        raise AssertionError(f'Unexpected instruction route for {name}: {stats.by_class}')
    if expected and stats.by_class['lut_run'] != 1:
        raise AssertionError('Expected exactly one descriptor LUT launch')


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_bytes(json.dumps(data, indent=2, allow_nan=False).encode('utf-8'))
    temp.replace(path)


def run(args):
    start = time.perf_counter()
    x = _read('t10k-images-idx3-ubyte').astype(np.float32) / 255
    y = _read('t10k-labels-idx1-ubyte')
    if not 1 <= args.images <= len(y) or not 1 <= args.e2e_images <= len(y):
        raise ValueError('Image counts must be within the test set')
    report = dict(schema_version=1, status='running', python=platform.python_version(),
                  numpy=np.__version__, bus_bytes=4, script_sha256=sha(Path(__file__)),
                  source_sha256={p.relative_to(ROOT).as_posix(): sha(p)
                                 for folder in ('rvsim', 'lenet', 'demos')
                                 for p in sorted((ROOT / folder).glob('*.py'))},
                  dataset_sha256={p.name: sha(p) for p in sorted((ROOT / 'data/mnist').glob('t10k*.gz'))},
                  scope='Selected FC LUT and other FC hybrid GEMM execute machine code on every image; convs NumPy. Separate all-matmul RV32 sample.',
                  cases=[])
    progress = args.output.with_name(args.output.stem + '.progress.json')
    ids = selected_images(y, args.e2e_images)
    for cfg in args.cfg:
        model_path = ROOT / f'checkpoints/int_qat_{cfg}.pkl'
        with model_path.open('rb') as file:
            model = pickle.load(file)
        trace = []
        int_forward(model, x[:1], trace=trace)
        baseline = {}
        for name, A, B, bits in trace:
            actual, stats = run_matmul(A, B, 'gemm_hybrid', bits)
            np.testing.assert_array_equal(actual.astype(np.int64), A @ B)
            baseline[name] = stats.as_dict()
        baseline_total = sum(s['cycles'] for s in baseline.values())
        for selected in args.single:
            begin = time.perf_counter()
            correct = checked = 0
            counts = {name: {'lut': 0, 'gemm_hybrid': 0} for name in ('fc1', 'fc2')}
            cycle_values = {name: set() for name in ('fc1', 'fc2')}
            sample = {}
            for offset in range(0, args.images, 64):
                batch = x[offset:min(args.images, offset + 64)]
                reference = int_forward(model, batch)

                def mm(A, B, bits, name):
                    nonlocal checked
                    expected = A @ B
                    if name not in ('fc1', 'fc2'):
                        return expected
                    mode = selected_mode(name, selected)
                    rows = []
                    for row in A:
                        actual, stats = run_matmul(row[None, :], B, mode, bits)
                        assert_route(stats, name, selected)
                        counts[name][mode] += 1
                        cycle_values[name].add(stats.cycles)
                        if name not in sample:
                            sample[name] = dict(mode=mode, stats=stats.as_dict())
                            if mode == 'lut':
                                detail = dict(stats.lut)
                                detail.pop('events')
                                sample[name]['device'] = detail
                        rows.append(actual)
                    value = np.concatenate(rows).astype(np.int64)
                    np.testing.assert_array_equal(value, expected)
                    checked += value.size
                    return value

                logits = int_forward(model, batch, matmul=mm)
                np.testing.assert_array_equal(logits, reference)
                correct += int((logits.argmax(1) == y[offset:offset + len(batch)]).sum())
                if offset % 1024 == 0:
                    print(cfg, selected, offset + len(batch), '/', args.images, 'both FC machine code exact', flush=True)
            for name in counts:
                expected_mode = selected_mode(name, selected)
                assert counts[name][expected_mode] == args.images
                assert sum(counts[name].values()) == args.images
                assert cycle_values[name] == {sample[name]['stats']['cycles']}
            measured_total = sum(s['cycles'] for n, s in baseline.items() if n not in ('fc1', 'fc2'))
            measured_total += sum(v['stats']['cycles'] for v in sample.values())
            e2e = []
            for index in ids:
                reference = int_forward(model, x[index:index + 1])
                layer_stats = {}

                def all_sim(A, B, bits, name):
                    mode = selected_mode(name, selected)
                    actual, stats = run_matmul(A, B, mode, bits)
                    assert_route(stats, name, selected)
                    np.testing.assert_array_equal(actual.astype(np.int64), A @ B)
                    layer_stats[name] = dict(mode=mode, stats=stats.as_dict())
                    return actual.astype(np.int64)

                actual = int_forward(model, x[index:index + 1], matmul=all_sim)
                np.testing.assert_array_equal(actual, reference)
                total = sum(v['stats']['cycles'] for v in layer_stats.values())
                assert total == measured_total
                e2e.append(dict(image=index, label=int(y[index]), prediction=int(actual.argmax()),
                                exact_logits=True, matmul_cycles=total, layers=layer_stats))
            case = dict(cfg=cfg, selected_lut_layer=selected, images=args.images,
                        full_test_set=args.images == len(y), exact_logits=True, correct=correct,
                        accuracy=correct / args.images, integer_outputs_checked=checked,
                        lut_integer_outputs_checked=args.images * (120 if selected == 'fc1' else 84),
                        model_sha256=sha(model_path), baseline_layers=baseline,
                        baseline_matmul_cycles=baseline_total, matmul_cycles=measured_total,
                        cycle_reduction=1 - measured_total / baseline_total,
                        route_counts=counts, layer_cycle_values={n: sorted(v) for n, v in cycle_values.items()},
                        fc_samples=sample, e2e=e2e, elapsed_seconds=time.perf_counter() - begin)
            report['cases'].append(case)
            write_json(progress, report)
            print(cfg, selected, 'PASS', correct, '/', args.images, 'cycles', measured_total, 'vs', baseline_total, flush=True)
    report['status'] = 'complete'
    report['elapsed_seconds'] = time.perf_counter() - start
    write_json(args.output, report)
    print('Saved', args.output, 'seconds', report['elapsed_seconds'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=int, default=10000)
    parser.add_argument('--e2e-images', type=int, default=10)
    parser.add_argument('--cfg', nargs='+', choices=['int4', 'int2'], default=['int4', 'int2'])
    parser.add_argument('--single', nargs='+', choices=['fc1', 'fc2'], default=['fc1', 'fc2'])
    parser.add_argument('--output', type=Path, default=ROOT / 'results/lut_rvsim/single_10000.json')
    run(parser.parse_args())
