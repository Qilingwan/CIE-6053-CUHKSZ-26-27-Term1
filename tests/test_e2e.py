"""End-to-end check: simulator inference == integer reference model, on several images."""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul

CK = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
_, _, x, y = load_mnist()
n_ok = 0
for cfg in ('int8', 'int4', 'int2'):
    E = pickle.load(open(os.path.join(CK, f'int_qat_{cfg}.pkl'), 'rb'))
    for mode, imgs in (('gemm', range(10)), ('gemm_blk', range(10)), ('gemm_hybrid', range(10)), ('dot', range(5)), ('scalar', range(1, 2)), ('scalar_opt', range(2, 3))):
        for i in imgs:
            ref = int_forward(E, x[i:i + 1])
            out = int_forward(E, x[i:i + 1], matmul=lambda A, B, b, n: run_matmul(A, B, mode, b)[0].astype(np.int64))
            assert np.array_equal(out, ref), (cfg, mode, i)
            n_ok += 1
    print(cfg, 'ok')
print(f'{n_ok} simulator inferences match the integer reference exactly')
