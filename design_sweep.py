"""Design-space sweep of the GEMM accelerator (blocked layout) for the INT8/INT4/INT2 models:
data-bus width (bytes/cycle) vs. bit-width -> total matmul cycles of one inference."""
import json, os, pickle
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim.kernels import run_matmul
from run_sim import save_results
from result_checks import sweep_metadata, model_path, values_digest

HERE = os.path.dirname(os.path.abspath(__file__))
_, _, x, _ = load_mnist()
R = {}
metadata = sweep_metadata()
for cfg in ('int8', 'int4', 'int2'):
    with model_path(cfg)[1].open('rb') as file:
        E = pickle.load(file)
    tr = []
    int_forward(E, x[:1], trace=tr)
    for bus in (4, 8, 16):
        for mode in ('gemm_blk', 'gemm_hybrid'):
            tot = 0
            for name, A, B, bits in tr:
                C, st = run_matmul(A, B, mode, bits, accel_cycles=dict(bus_bytes=bus))
                np.testing.assert_array_equal(C.astype(np.int64), A @ B)
                tot += st.cycles
            key = f'{cfg}/bus{bus}' if mode == 'gemm_blk' else f'{cfg}/{mode}/bus{bus}'
            R[key] = tot
            print(f'{cfg} {mode} bus={bus:2d}B/cycle  cycles={tot:,}')
if metadata != sweep_metadata():
    raise RuntimeError('Sweep inputs changed during execution; results were not saved')
save_results(os.path.join(HERE, 'results', 'design_sweep.json'),
             dict(schema_version=1, metadata=metadata, results=R, values_sha256=values_digest(R)))
