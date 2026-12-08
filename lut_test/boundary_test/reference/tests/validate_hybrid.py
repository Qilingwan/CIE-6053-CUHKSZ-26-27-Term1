"""Full MNIST check of production INT4/INT2 FC machine code, batch-1 dispatch.

Other layers use NumPy here; test_e2e.py separately executes all five layers.
Run: python tests/validate_hybrid.py --images 10000
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul
from run_sim import model_for, source_signature, save_results

ROOT = Path(__file__).resolve().parents[1]


def main(images):
    _, _, x, y = load_mnist()
    if not 1 <= images <= len(x):
        raise ValueError('Invalid test image count')
    report = dict(source_signature=source_signature(), python=platform.python_version(),
                  numpy=np.__version__, validation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  dataset_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
                  scope='Actual RV32 machine code for fc1/fc2 on every image, dispatched at batch 1; other layers NumPy. Exact logits compared to reference.',
                  configs={})
    for cfg in ('int4', 'int2'):
        start = time.perf_counter()
        method, E = model_for(cfg)
        correct = checked = 0
        cycle_values = {'fc1': set(), 'fc2': set()}
        for offset in range(0, images, 128):
            batch = x[offset:min(offset+128, images)]
            reference = int_forward(E, batch)
            def mm(A, B, bits, name):
                nonlocal checked
                expected = A @ B
                if name not in ('fc1', 'fc2'):
                    return expected
                rows = []
                for row in A:
                    actual, stats = run_matmul(row[None, :], B, 'gemm_hybrid', bits)
                    rows.append(actual)
                    cycle_values[name].add(stats.cycles)
                actual = np.concatenate(rows).astype(np.int64)
                np.testing.assert_array_equal(actual, expected)
                checked += actual.size
                return actual
            logits = int_forward(E, batch, matmul=mm)
            np.testing.assert_array_equal(logits, reference)
            correct += int((logits.argmax(1) == y[offset:offset+len(batch)]).sum())
            if offset % 1024 == 0:
                print(f'{cfg}: {offset+len(batch)}/{images} exact', flush=True)
        report['configs'][cfg] = dict(images=images, correct=correct, accuracy=correct/images,
            integer_outputs_checked=checked, exact_logits=True,
            layer_cycles={k: sorted(v) for k,v in cycle_values.items()},
            model_sha256=hashlib.sha256((ROOT/f'checkpoints/int_{method}_{cfg}.pkl').read_bytes()).hexdigest(),
            elapsed_seconds=time.perf_counter()-start)
    save_results(str(ROOT/'results/hybrid_validation.json'), report)
    print(json.dumps(report['configs'], indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', type=int, default=10000)
    main(ap.parse_args().images)
