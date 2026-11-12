"""Design-space sweep of the GEMM accelerator (blocked layout) for the INT8/INT4/INT2 models:
data-bus width (bytes/cycle) vs. bit-width -> total matmul cycles of one inference."""
import json, os, pickle
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul

HERE = os.path.dirname(os.path.abspath(__file__))
_, _, x, _ = load_mnist()
R = {}
for cfg in ('int8', 'int4', 'int2'):
    E = pickle.load(open(os.path.join(HERE, 'checkpoints', f'int_qat_{cfg}.pkl'), 'rb'))
    tr = []
    int_forward(E, x[:1], trace=tr)
    for bus in (4, 8, 16):
        tot = 0
        for name, A, B, bits in tr:
            _, st = run_matmul(A, B, 'gemm_blk', bits, accel_cycles=dict(bus_bytes=bus))
            tot += st.cycles
        R[f'{cfg}/bus{bus}'] = tot
        print(f'{cfg} bus={bus:2d}B/cycle  cycles={tot:,}')
json.dump(R, open(os.path.join(HERE, 'results', 'design_sweep.json'), 'w'), indent=1)
