"""Run with python -m demos.run_lut_demo --images 10000 --sim-images 10.

Writes a fresh JSON report, never consumes cached performance results.
    Full-set checks execute exact LUT arithmetic on fc1/fc2 and use NumPy for the
other layers. The smaller end-to-end sample executes all matrix products in
RV32, with the experimental 1x16 accelerator selected for fc1/fc2 only.
"""
import argparse
import hashlib
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul
from demos.lut_feasibility import PackedLUTWeights, LUTConfig, lut_cost, run_1x16

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(images, sim_images):
    start = time.perf_counter()
    model_path = ROOT / 'checkpoints/int_qat_int4.pkl'
    with model_path.open('rb') as file:
        model = pickle.load(file)
    _, _, x, y = load_mnist()
    if not 1 <= images <= len(x) or not 1 <= sim_images <= len(x):
        raise ValueError('Image counts must be within the MNIST test set')
    report = dict(
        python=platform.python_version(), numpy=np.__version__,
        model_sha256=sha256(model_path),
        source_sha256={str(p.relative_to(ROOT)): sha256(p)
                       for folder in ('demos', 'rvsim', 'lenet')
                       for p in sorted((ROOT / folder).glob('*.py'))},
        dataset_sha256={p.name: sha256(p) for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
        scope='INT4 checkpoint; LUT on fc1/fc2; batch=1 architecture cost; host batch=128 correctness checks',
        layers={}, lut_sweep=[], simulator_checks=[],
    )
    packed = {}
    prep_start = time.perf_counter()
    for layer in model:
        if layer['name'] in ('fc1', 'fc2'):
            for group in (4, 8):
                packed[layer['name'], group] = PackedLUTWeights(layer['B'], group)
    report['offline_weight_pack_host_seconds'] = time.perf_counter() - prep_start
    trace = []
    int_forward(model, x[:1], trace=trace)
    total_baseline = 0
    for name, A, B, bits in trace:
        actual, stats = run_matmul(A, B, 'gemm_blk', bits)
        np.testing.assert_array_equal(actual, (A @ B).astype(np.int32))
        total_baseline += stats.cycles
        layer_result = dict(shape=[A.shape[0], A.shape[1], B.shape[1]],
                            baseline_4x4=stats.as_dict())
        if name in ('fc1', 'fc2'):
            layer_result['array_1x16'] = {}
            for bus in (4, 8, 16):
                output, array_stats = run_1x16(A, B, bus)
                np.testing.assert_array_equal(output, (A @ B).astype(np.int32))
                _, baseline_stats = run_matmul(A, B, 'gemm_blk', bits,
                                              accel_cycles=dict(bus_bytes=bus))
                layer_result['array_1x16'][str(bus)] = dict(
                    stats=array_stats.as_dict(), baseline_cycles=baseline_stats.cycles,
                    speedup=baseline_stats.cycles / array_stats.cycles)
            for group in (4, 8):
                for bus in (4, 8, 16):
                    for ports in (1, 2, 4, 8, 16):
                        for lanes in (1, 4):
                            for overlap in (False, True):
                                cost = lut_cost(1, A.shape[1], B.shape[1], LUTConfig(
                                    group, bus, ports, ports, lanes, overlap))
                                cost['layer'] = name
                                cost['shape'] = layer_result['shape']
                                report['lut_sweep'].append(cost)
        report['layers'][name] = layer_result
    report['baseline_cycles'] = total_baseline
    report['hybrid_1x16_cycles'] = total_baseline + sum(
        report['layers'][n]['array_1x16']['4']['stats']['cycles'] -
        report['layers'][n]['baseline_4x4']['cycles'] for n in ('fc1', 'fc2'))
    print('Fresh baseline and 1x16 simulation complete', flush=True)

    correct = 0
    checked = 0
    lut_host = {4: 0., 8: 0.}
    numpy_fc_host = 0.
    numerical_start = time.perf_counter()
    for offset in range(0, images, 128):
        def checked_matmul(A, B, bits, name):
            nonlocal checked, numpy_fc_host
            reference_start = time.perf_counter()
            reference = A @ B
            if name in ('fc1', 'fc2'):
                numpy_fc_host += time.perf_counter() - reference_start
                primary_output = None
                for group in (4, 8):
                    lut_start = time.perf_counter()
                    actual = packed[name, group].multiply(A)
                    lut_host[group] += time.perf_counter() - lut_start
                    np.testing.assert_array_equal(actual, reference.astype(np.int32))
                    # Verify no overflow relative to the int64 reference either.
                    np.testing.assert_array_equal(actual.astype(np.int64), reference)
                    checked += actual.size
                    if group == 4:
                        primary_output = actual.astype(np.int64)
                return primary_output
            return reference
        logits = int_forward(model, x[offset:min(offset+128, images)], matmul=checked_matmul)
        correct += int((logits.argmax(1) == y[offset:min(offset+128, images)]).sum())
        if offset % 1024 == 0:
            print(f'Exact LUT checks: {min(offset+128,images)}/{images} images', flush=True)
    report['full_set'] = dict(images=images, correct=correct, accuracy=correct/images,
        checked_integer_outputs=checked, exact_fc_outputs=True,
        prediction_equivalence='g4 LUT outputs drive fc1/fc2 inference; g8 and NumPy outputs checked exactly at both layers',
        execution_seconds=time.perf_counter()-numerical_start,
        lut_fc_host_seconds=lut_host, numpy_fc_host_seconds=numpy_fc_host,
        timing_note='single-run Python/NumPy implementation timings; not hardware latency or controlled microbenchmarks')

    # Cover one example of every class first, then deterministic random images.
    indices = [int(np.flatnonzero(y == label)[0]) for label in range(10)]
    extras = np.random.default_rng(6053).permutation(len(x))
    selected = list(dict.fromkeys(indices + extras.tolist()))[:sim_images]
    for image_index in selected:
        reference = int_forward(model, x[image_index:image_index+1])
        def simulator_mm(A, B, bits, name):
            output = (run_1x16(A, B)[0] if name in ('fc1', 'fc2') else
                      run_matmul(A, B, 'gemm_blk', bits)[0])
            np.testing.assert_array_equal(output.astype(np.int64), A @ B)
            return output.astype(np.int64)
        logits = int_forward(model, x[image_index:image_index+1], matmul=simulator_mm)
        np.testing.assert_array_equal(logits, reference)
        report['simulator_checks'].append(dict(image=image_index, label=int(y[image_index]),
                                               prediction=int(logits.argmax()), exact=True))
    report['elapsed_seconds'] = time.perf_counter() - start
    output_path = ROOT / 'results/lut_demo.json'
    temporary = output_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(output_path)
    print(json.dumps(dict(report=str(output_path), baseline=total_baseline,
        hybrid=report['hybrid_1x16_cycles'], full_set=report['full_set'],
        simulator_images=len(selected)), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=int, default=10000)
    parser.add_argument('--sim-images', type=int, default=10)
    args = parser.parse_args()
    main(args.images, args.sim_images)
