"""Experiments 1/2/4. Run from project root: python -m demos.run_lut_experiments.

LUT costs are analytical; GEMM baselines execute actual RV32 machine code.
Only requested sample images are checked. No production results are replaced.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import pickle
from pathlib import Path
import platform
import time

import numpy as np
from demos.lut_feasibility import PackedLUTWeights, LUTConfig, lut_cost
from lenet.data import _read
from lenet.quant import int_forward
from rvsim.kernels import run_matmul

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_cost(M, K, N, config):
    try:
        result = lut_cost(M, K, N, config)
        result.pop('events', None)
        return dict(feasible=True, **result)
    except ValueError as error:
        return dict(feasible=False, reason=str(error))


def selected_images(labels, count):
    """One per class first, then seeded extras; deterministic and duplicate-free."""
    if not 1 <= count <= len(labels):
        raise ValueError('images must be within the MNIST test set')
    first = [int(np.flatnonzero(labels == c)[0]) for c in range(10)]
    extras = np.random.default_rng(6053).permutation(len(labels)).tolist()
    return list(dict.fromkeys(first + extras))[:count]


def baseline(A, B, bits, mode, bus):
    value, stats = run_matmul(A, B, mode, bits, accel_cycles={'bus_bytes': bus})
    np.testing.assert_array_equal(value, (A @ B).astype(np.int32))
    return stats.cycles


def run(args):
    begin = time.perf_counter()
    x = _read('t10k-images-idx3-ubyte').astype(np.float32) / 255
    y = _read('t10k-labels-idx1-ubyte')
    indices = selected_images(y, args.images)
    root_config = LUTConfig(group=args.group, bus_bytes=args.bus,
                            lookup_ports=args.ports, accumulator_lanes=args.ports,
                            builder_lanes=args.builders, scheduled=True,
                            output_tile=args.output_tile, local_memory_bytes=args.memory,
                            table_policy=args.table_policy)
    report = dict(schema_version=1, scope='batch=1 matmul only; LUT analytical, GEMM instruction simulation',
                  python=platform.python_version(), numpy=np.__version__, seed=6053,
                  args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  image_indices=indices, full_test_set=args.images == len(y),
                  source_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                                 for folder in ('demos', 'rvsim', 'lenet')
                                 for p in sorted((ROOT / folder).glob('*.py'))},
                  dataset_sha256={p.name: digest(p) for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
                  models={}, experiment1=[], experiment2=[], experiment4=[])
    for cfg in args.cfg:
        path = ROOT / f'checkpoints/int_qat_{cfg}.pkl'
        with path.open('rb') as f:
            model = pickle.load(f)
        report['models'][cfg] = digest(path)
        trace = []
        int_forward(model, x[indices[0]:indices[0]+1], trace=trace)
        layer_info = {}
        packed = {}
        for name, A, B, bits in trace:
            cycles = {mode: baseline(A, B, bits, mode, args.bus)
                      for mode in ('gemm_blk', 'gemm_hybrid')}
            layer_info[name] = dict(shape=[*A.shape, B.shape[1]], bits=bits, baseline=cycles)
            if name in ('conv2', 'fc1', 'fc2'):
                packed[name] = PackedLUTWeights(B, args.group, weight_bits=bits, activation_bits=bits)
                c = replace(root_config, weight_bits=bits, activation_bits=bits)
                layer_info[name]['lut'] = compact_cost(*layer_info[name]['shape'], c)
        base_total = sum(v['baseline']['gemm_hybrid'] for v in layer_info.values())
        selections = ((), ('fc1',), ('fc2',), ('fc1', 'fc2'), ('conv2',))
        for layers in selections:
            checked = correct = 0
            host_seconds = 0.0
            for image in indices:
                reference = int_forward(model, x[image:image+1])
                def mm(A, B, bits, name):
                    nonlocal checked, host_seconds
                    ref = A @ B
                    if name not in layers:
                        return ref
                    t = time.perf_counter()
                    actual = packed[name].multiply(A)
                    host_seconds += time.perf_counter() - t
                    np.testing.assert_array_equal(actual, ref.astype(np.int32))
                    # In this low-bit model there should be no INT32 overflow.
                    np.testing.assert_array_equal(actual.astype(np.int64), ref)
                    checked += actual.size
                    return actual.astype(np.int64)
                actual = int_forward(model, x[image:image+1], matmul=mm)
                np.testing.assert_array_equal(actual, reference)
                correct += int(actual.argmax() == y[image])
            costs = [layer_info[n]['lut'] for n in layers]
            feasible = all(c['feasible'] for c in costs)
            total = (base_total + sum(layer_info[n]['lut']['cycles'] -
                                     layer_info[n]['baseline']['gemm_hybrid'] for n in layers)
                     if feasible else None)
            report['experiment1'].append(dict(cfg=cfg, layers=list(layers), images=len(indices),
                correct=correct, sample_accuracy=correct/len(indices), exact_logits=True,
                checked_integer_outputs=checked, lut_host_seconds=host_seconds,
                timing_note='single-run LUT arithmetic only; not steady-state or full inference latency',
                baseline_cycles=base_total, combined_matmul_cycles=total, feasible=feasible,
                speedup=base_total/total if total else None, layer_details=layer_info))
        print(cfg, 'layer selection checks complete', flush=True)

        bits = int(cfg[3:])
        rng = np.random.default_rng(6053)
        for K in args.k:
            for N in args.n:
                limit = 1 << (bits-1)
                A = rng.integers(0, limit, (1, K), dtype=np.int64)
                B = rng.integers(-limit, limit, (K, N), dtype=np.int64)
                bases = {mode: baseline(A, B, bits, mode, args.bus)
                         for mode in ('gemm_blk', 'gemm_hybrid')}
                for group in args.groups:
                    np.testing.assert_array_equal(PackedLUTWeights(B, group, weight_bits=bits,
                                                  activation_bits=bits).multiply(A), (A @ B).astype(np.int32))
                    for policy in ('retain', 'rebuild'):
                        c = replace(root_config, group=group, weight_bits=bits,
                                    activation_bits=bits, table_policy=policy)
                        result = compact_cost(1, K, N, c)
                        report['experiment2'].append(dict(cfg=cfg, shape=[1,K,N], group=group,
                            table_policy=policy, baseline=bases, cost=result,
                            speedup=bases['gemm_hybrid']/result['cycles'] if result['feasible'] else None))
        for name in ('fc1', 'fc2'):
            shape = layer_info[name]['shape']
            for policy in ('retain', 'rebuild'):
                for schedule in ('serial', 'weight_overlap', 'build_overlap'):
                    c = replace(root_config, weight_bits=bits, activation_bits=bits,
                                table_policy=policy, overlap=schedule != 'serial',
                                build_overlap=schedule == 'build_overlap',
                                table_buffers=2 if schedule == 'build_overlap' else 1)
                    report['experiment4'].append(dict(cfg=cfg, layer=name, shape=shape,
                        schedule=schedule, table_policy=policy, baseline=layer_info[name]['baseline'],
                        cost=compact_cost(*shape, c)))
        print(cfg, 'reuse sweep and pipeline schedule complete', flush=True)
    report['elapsed_seconds'] = time.perf_counter() - begin
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(args.output)
    print('Saved:', args.output, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=int, default=10)
    p.add_argument('--cfg', nargs='+', choices=['int2','int4'], default=['int4','int2'])
    p.add_argument('--k', nargs='+', type=int, default=[120,400])
    p.add_argument('--n', nargs='+', type=int, default=[8,16,32,64,84,120,128,256,512])
    p.add_argument('--group', type=int, choices=[2,4,8], default=4)
    p.add_argument('--groups', nargs='+', type=int, choices=[2,4,8], default=[2,4,8])
    p.add_argument('--bus', type=int, default=4)
    p.add_argument('--ports', type=int, default=4)
    p.add_argument('--builders', type=int, default=1)
    p.add_argument('--output-tile', type=int, default=128)
    p.add_argument('--memory', type=int, default=65536)
    p.add_argument('--table-policy', choices=['retain','rebuild'], default='rebuild')
    p.add_argument('--output', type=Path, default=ROOT/'results/lut_experiments/small.json')
    run(p.parse_args())


if __name__ == '__main__':
    main()
