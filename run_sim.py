"""Run quantized LeNet-5 inference on the RV32IM simulator.

For every bit-width config and every implementation (scalar RV32IM baseline,
GEMM_SET/CAL/WB on the 4x4 PE array, FlexBits DOT), each layer's matrix multiply
is executed as real machine code on the simulator. Results are checked
bit-exactly against numpy, and the final class prediction is checked against
the integer reference model.

Resumable: results are cached in results/sim.json; each call stops after --budget s.
  python run_sim.py --budget 150
"""
import argparse, json, os, pickle, time
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, 'checkpoints'); RES = os.path.join(HERE, 'results')
CFGS = ['int16', 'int8', 'int4', 'int2']
MODES = ['scalar', 'scalar_opt', 'dot', 'gemm', 'gemm_blk']


def model_for(cfg):
    for m in ('qat', 'ptq'):
        f = os.path.join(CK, f'int_{m}_{cfg}.pkl')
        if os.path.exists(f):
            return m, pickle.load(open(f, 'rb'))
    raise FileNotFoundError(cfg)


def main(budget, img):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, 'sim.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    _, _, xte, yte = load_mnist()
    x = xte[img:img + 1]
    t0 = time.time()
    for cfg in CFGS:
        method, E = model_for(cfg)
        ref = int_forward(E, x)
        for mode in MODES:
            key = f'{cfg}/{mode}'
            if key in R:
                continue
            if time.time() - t0 > budget:
                print('budget reached'); json.dump(R, open(path, 'w'), indent=1); return
            layers = {}

            def mm(A, B, bits, name):
                ts = time.time()
                C, st = run_matmul(A, B, mode, bits)
                ok = bool(np.array_equal(C, (A @ B).astype(np.int32)))
                assert ok, (key, name)
                M, K = A.shape; N = B.shape[1]
                layers[name] = dict(M=M, K=K, N=N, bits=bits, macs=M * K * N, exact=ok,
                                    wall_s=round(time.time() - ts, 2), **st.as_dict())
                return C.astype(np.int64)

            out = int_forward(E, x, matmul=mm)
            same = bool(np.allclose(out, ref)) and int(out.argmax()) == int(ref.argmax())
            R[key] = dict(cfg=cfg, model=method, mode=mode, image=img, label=int(yte[img]),
                          pred=int(out.argmax()), matches_reference=same, layers=layers)
            tot = sum(l['cycles'] for l in layers.values())
            print(f'{key:14s} cycles={tot:>11,}  pred={out.argmax()} label={yte[img]} '
                  f'ref_match={same}  ({time.time() - t0:.0f}s)', flush=True)
            json.dump(R, open(path, 'w'), indent=1)
    print('all done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--img', type=int, default=0)
    a = ap.parse_args()
    main(a.budget, a.img)
