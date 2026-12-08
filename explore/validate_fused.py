"""Accuracy of the fused requantization pipeline and end-to-end machine-code checks.

1. NumPy reference (explore.fused) on all 10,000 MNIST test images for the INT8,
   INT4 and INT2 QAT models, against the original float-requant pipeline.
2. Ten test images, one per class: all five layers as machine code under
   gemm_reuse, gemm_reuse_sw (vs lenet.quant.int_forward) and gemm_fused
   (vs explore.fused.int_forward_fused); logits must match exactly.
Writes explore/results/fused_validation.json.
  python -m explore.validate_fused
"""
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul, EXTENSIONS
from explore.fused import int_forward_fused, export_fused

ROOT = Path(__file__).resolve().parents[1]
CFGS = ('int8', 'int4', 'int2')


def predictions(fn, x, bs=500):
    return np.concatenate([fn(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def main():
    _, _, x, y = load_mnist()
    images = [int(np.flatnonzero(y == c)[0]) for c in range(10)]
    R = dict(images_full=len(x), e2e_images=images, configs={})
    for cfg in CFGS:
        with open(ROOT / 'checkpoints' / f'int_qat_{cfg}.pkl', 'rb') as f:
            E = pickle.load(f)
        F = export_fused(E)
        p_orig = predictions(lambda b: int_forward(E, b), x)
        p_fused = predictions(lambda b: int_forward_fused(E, b, F), x)
        r = dict(accuracy_original=float((p_orig == y).mean()),
                 accuracy_fused=float((p_fused == y).mean()),
                 prediction_changes=int((p_orig != p_fused).sum()),
                 requant=[dict(layer=e['name'], m0=f['m0'], shift=f['shift'], qmax=f['qmax'],
                               nonzero_bias_q=int(np.count_nonzero(f['bias'])), outputs=len(f['bias']))
                          for e, f in zip(E, F)],
                 e2e={})
        for mode in EXTENSIONS:
            fused = mode == 'gemm_fused'
            ok = 0
            for i in images:
                xi = x[i:i + 1]
                if fused:
                    mm = lambda A, B, bits, name, rq: run_matmul(A, B, mode, bits, requant=rq)[0]
                    out, ref = int_forward_fused(E, xi, F, matmul=mm), int_forward_fused(E, xi, F)
                else:
                    mm = lambda A, B, bits, name: run_matmul(A, B, mode, bits)[0].astype(np.int64)
                    out, ref = int_forward(E, xi, matmul=mm), int_forward(E, xi)
                if not np.array_equal(out, ref):
                    raise AssertionError((cfg, mode, i, 'logits mismatch'))
                ok += 1
            r['e2e'][mode] = dict(images=ok, exact_logits=True)
        R['configs'][cfg] = r
        print(cfg, {k: r[k] for k in ('accuracy_original', 'accuracy_fused', 'prediction_changes')},
              {m: v['images'] for m, v in r['e2e'].items()}, flush=True)
    out = ROOT / 'explore' / 'results' / 'fused_validation.json'
    out.write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
