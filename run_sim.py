"""Run quantized LeNet-5 inference on the RV32IM simulator.

For every bit-width config and every implementation (scalar RV32IM baseline,
GEMM_SET/CAL/WB on the 4x4 PE array, FlexBits DOT), each layer's matrix multiply
is executed as real machine code on the simulator. Results are checked
bit-exactly against numpy, and the final class prediction is checked against
the integer reference model.

Resumable: results are cached in results/sim.json; each call stops after --budget s.
  python run_sim.py --budget 150
"""
import argparse, hashlib, json, os, pickle, time
from pathlib import Path
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul, resolve_mode

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, 'checkpoints'); RES = os.path.join(HERE, 'results')
CFGS = ['int16', 'int8', 'int4', 'int2']
MODES = ['scalar', 'scalar_opt', 'dot', 'gemm', 'gemm_blk', 'gemm_hybrid']


def model_for(cfg):
    for m in ('qat', 'ptq'):
        f = os.path.join(CK, f'int_{m}_{cfg}.pkl')
        if os.path.exists(f):
            return m, pickle.load(open(f, 'rb'))
    raise FileNotFoundError(cfg)


def source_signature():
    """Invalidate old results when the simulator, model code, or runner changes."""
    h = hashlib.sha256()
    root = Path(HERE)
    for p in sorted([root / 'run_sim.py', *root.glob('rvsim/*.py'), *root.glob('lenet/*.py')]):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def cache_signature(cfg, method, x, image, label):
    h = hashlib.sha256(source_signature().encode())
    h.update(Path(CK, f'int_{method}_{cfg}.pkl').read_bytes())
    h.update(str((image, label, x.shape, x.dtype.str)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def save_results(path, results):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)
    os.replace(tmp, path)


def main(budget, img, cfgs=None, modes=None, force=False):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, 'sim.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    _, _, xte, yte = load_mnist()
    if not 0 <= img < len(xte):
        raise ValueError('Image index outside test set')
    x = xte[img:img + 1]
    t0 = time.time()
    for cfg in cfgs or CFGS:
        method, E = model_for(cfg)
        signature = cache_signature(cfg, method, x, img, int(yte[img]))
        ref = int_forward(E, x)
        for mode in modes or MODES:
            key = f'{cfg}/{mode}'
            if not force and R.get(key, {}).get('signature') == signature:
                continue
            if time.time() - t0 > budget:
                print('budget reached'); save_results(path, R); return
            layers = {}

            def mm(A, B, bits, name):
                ts = time.time()
                C, st = run_matmul(A, B, mode, bits)
                ok = bool(np.array_equal(C, (A @ B).astype(np.int32)))
                if not ok:
                    raise AssertionError((key, name, 'integer accumulator mismatch'))
                M, K = A.shape; N = B.shape[1]
                layers[name] = dict(M=M, K=K, N=N, bits=bits, macs=M * K * N, exact=ok,
                                    implementation=resolve_mode(mode, M, bits),
                                    wall_s=round(time.time() - ts, 2), **st.as_dict())
                return C.astype(np.int64)

            out = int_forward(E, x, matmul=mm)
            same = bool(np.array_equal(out, ref))
            if cfg != 'int16' and not same:
                raise AssertionError((key, 'final logits mismatch'))
            R[key] = dict(cfg=cfg, model=method, mode=mode, image=img, label=int(yte[img]),
                          signature=signature, source_signature=source_signature(),
                          pred=int(out.argmax()), matches_reference=same, layers=layers)
            tot = sum(l['cycles'] for l in layers.values())
            print(f'{key:14s} cycles={tot:>11,}  pred={out.argmax()} label={yte[img]} '
                  f'ref_match={same}  ({time.time() - t0:.0f}s)', flush=True)
            save_results(path, R)
    print('all done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--img', type=int, default=0)
    ap.add_argument('--cfg', nargs='+', choices=CFGS)
    ap.add_argument('--mode', nargs='+', choices=MODES)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    main(a.budget, a.img, a.cfg, a.mode, a.force)
