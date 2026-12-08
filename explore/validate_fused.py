"""Accuracy of the fused requantization pipeline and end-to-end machine-code checks.

1. NumPy reference (explore.fused) on all 10,000 test images for the INT8,
   INT4 and INT2 QAT models, against the original float-requant pipeline.
2. INT2 only: over all 10,000 images, the operand values of every 2-bit layer
   are checked to be binary activations {0,1} and ternary weights {-1,0,1}, and
   the popcount formulation popcount(a & w_pos) - popcount(a & w_neg) (as
   A @ [B == 1] - A @ [B == -1]) must reproduce the reference logits exactly.
3. Ten test images, one per class: all five layers as machine code under every
   mode in rvsim.kernels.EXTENSIONS (non-fused modes vs lenet.quant.int_forward,
   fused modes vs explore.fused.int_forward_fused); logits must match exactly.
Writes explore/results/fused_validation.json (other datasets:
fused_validation_<dataset>.json).
  python -m explore.validate_fused [--dataset fashion|cifar10]
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist, DATASETS
from lenet.quant import int_forward
from rvsim.kernels import run_matmul, EXTENSIONS
from explore.fused import int_forward_fused, export_fused, requantize
from explore.run_ablation import load_model

ROOT = Path(__file__).resolve().parents[1]
CFGS = ('int8', 'int4', 'int2')


def predictions(fn, x, bs=500):
    return np.concatenate([fn(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def ternary_check(E, F, x, bs=500):
    """Value ranges of the 2-bit layers and the exact popcount reference (full set)."""
    seen = {e['name']: set() for e in E if e['bits'] == 2}

    def popcount_mm(A, B, bits, name, rq, fmap):
        if bits == 2:
            seen[name] |= set(np.unique(A).tolist())
            acc = A @ (B == 1).astype(np.int64) - A @ (B == -1).astype(np.int64)
        else:
            acc = A @ B
        return acc if rq is None else requantize(acc, rq)

    same = all(np.array_equal(int_forward_fused(E, x[i:i + bs], F, matmul=popcount_mm),
                              int_forward_fused(E, x[i:i + bs], F))
               for i in range(0, len(x), bs))
    return dict(images=len(x), exact_logits=bool(same),
                activation_values={n: sorted(v) for n, v in seen.items()},
                weight_values={e['name']: sorted(np.unique(e['B']).tolist())
                               for e in E if e['bits'] == 2})


def main(dataset='mnist'):
    _, _, x, y = load_mnist(dataset)
    images = [int(np.flatnonzero(y == c)[0]) for c in range(10)]
    R = dict(dataset=dataset, images_full=len(x), e2e_images=images, configs={})
    for cfg in CFGS:
        E = load_model(dataset, cfg)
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
        if cfg == 'int2':
            r['ternary_check'] = ternary_check(E, F, x)
        for mode, ext in EXTENSIONS.items():
            fused = ext.get('fused', False)
            ok = 0
            for i in images:
                xi = x[i:i + 1]
                if fused:
                    mm = lambda A, B, bits, name, rq, fmap: run_matmul(
                        A, B, mode, bits, requant=rq, fmap=fmap if ext.get('implicit') else None)[0]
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
    name = 'fused_validation.json' if dataset == 'mnist' else f'fused_validation_{dataset}.json'
    (ROOT / 'explore' / 'results' / name).write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mnist', choices=list(DATASETS))
    main(ap.parse_args().dataset)
