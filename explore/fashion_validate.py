"""Fashion-MNIST check of the quantized models and the accelerator pipeline.

1. Full test set (10,000 images): original integer pipeline vs fused
   requantization (explore.fused) for the INT8/INT4/INT2 QAT models.
2. One test image per class: all five layers as machine code under gemm_hybrid
   (vs lenet.quant.int_forward) and gemm_fused (vs explore.fused); logits must
   match exactly. Cycle totals are compared with the MNIST ablation results.
3. Share of zero activations (A == 0) per layer, Fashion-MNIST vs MNIST.
Writes explore/results/fashion_validation.json.
  python -m explore.fashion_validate      (after train.py / quantize.py --dataset fashion)
"""
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist, artifact_dirs
from lenet.quant import int_forward
from rvsim.kernels import run_matmul
from explore.fused import int_forward_fused, export_fused

ROOT = Path(__file__).resolve().parents[1]
CFGS = ('int8', 'int4', 'int2')
MODES = ('gemm_hybrid', 'gemm_fused')


def model(dataset, cfg):
    with open(Path(artifact_dirs(dataset)[0]) / f'int_qat_{cfg}.pkl', 'rb') as f:
        return pickle.load(f)


def predictions(fn, x, bs=500):
    return np.concatenate([fn(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def zero_share(E, x, bs=500):
    """Fraction of zero entries in each layer's A matrix over all images."""
    zeros, total = {}, {}
    for i in range(0, len(x), bs):
        trace = []
        int_forward(E, x[i:i + bs], trace=trace)
        for name, A, _, _ in trace:
            zeros[name] = zeros.get(name, 0) + int((A == 0).sum())
            total[name] = total.get(name, 0) + A.size
    return {n: zeros[n] / total[n] for n in zeros}


def simulate(E, F, xi, mode):
    """Run one image on the simulator; returns (logits, reference, per-layer cycles)."""
    cycles = {}
    if mode == 'gemm_fused':
        def mm(A, B, bits, name, rq, fmap):   # gemm_fused has no implicit im2col
            C, st = run_matmul(A, B, mode, bits, requant=rq)
            cycles[name] = st.cycles
            return C
        return int_forward_fused(E, xi, F, matmul=mm), int_forward_fused(E, xi, F), cycles

    def mm(A, B, bits, name):
        C, st = run_matmul(A, B, mode, bits)
        cycles[name] = st.cycles
        return C.astype(np.int64)
    return int_forward(E, xi, matmul=mm), int_forward(E, xi), cycles


def main():
    _, _, x, y = load_mnist('fashion')
    _, _, xm, _ = load_mnist('mnist')
    mnist_ablation = json.loads((ROOT / 'explore/results/ablation.json').read_text())['configs']
    images = [int(np.flatnonzero(y == c)[0]) for c in range(10)]
    R = dict(dataset='fashion', images_full=len(x), e2e_images=images, configs={})
    for cfg in CFGS:
        E = model('fashion', cfg)
        F = export_fused(E)
        p_orig = predictions(lambda b: int_forward(E, b), x)
        p_fused = predictions(lambda b: int_forward_fused(E, b, F), x)
        r = dict(accuracy_original=float((p_orig == y).mean()),
                 accuracy_fused=float((p_fused == y).mean()),
                 prediction_changes=int((p_orig != p_fused).sum()),
                 e2e={},
                 zero_activation_share=dict(fashion=zero_share(E, x),
                                            mnist=zero_share(model('mnist', cfg), xm)))
        for mode in MODES:
            per_image = []
            for i in images:
                out, ref, cyc = simulate(E, F, x[i:i + 1], mode)
                if not np.array_equal(out, ref):
                    raise AssertionError((cfg, mode, i, 'logits mismatch'))
                per_image.append(cyc)
            if any(c != per_image[0] for c in per_image):
                raise AssertionError((cfg, mode, 'cycles differ between images'))
            mnist_layers = {k: v['cycles'] for k, v in mnist_ablation[cfg][mode]['layers'].items()}
            r['e2e'][mode] = dict(images=len(images), exact_logits=True,
                                  cycles_total=sum(per_image[0].values()), cycles=per_image[0],
                                  same_as_mnist=per_image[0] == mnist_layers)
        R['configs'][cfg] = r
        print(cfg, {k: r[k] for k in ('accuracy_original', 'accuracy_fused', 'prediction_changes')},
              {m: (v['cycles_total'], v['same_as_mnist']) for m, v in r['e2e'].items()}, flush=True)
    out = ROOT / 'explore' / 'results' / 'fashion_validation.json'
    out.write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
