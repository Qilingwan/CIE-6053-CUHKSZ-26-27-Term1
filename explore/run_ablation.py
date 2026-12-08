"""Ablation of the exploratory GEMM extensions on one LeNet-5 inference.

For INT8/INT4/INT2 (QAT models) every layer runs as machine code on the
simulator under gemm_hybrid (baseline), gemm_reuse, gemm_reuse_sw and
gemm_fused. Each layer is checked bit-exactly against NumPy and each final
logit vector against its reference model. Writes explore/results/ablation.json.
  python -m explore.run_ablation
"""
import collections
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist
from lenet.quant import int_forward
from rvsim import rv32
from rvsim.accel import DEFAULT_ACCEL_CYCLES
from rvsim.kernels import run_matmul, resolve_mode, gemm_plan, pad_to, EXTENSIONS
from explore.fused import int_forward_fused, requantize

ROOT = Path(__file__).resolve().parents[1]
CFGS = ('int8', 'int4', 'int2')
MODES = ('gemm_hybrid', *EXTENSIONS)
SCALAR_OPT_CYCLES = 3208434     # results/sim.json, unrolled RV32IM, identical for all configs
BUFS = (256, 512, 1024, 2048)
BUSES = (4, 8, 16)
ACCEL_CLASSES = ('gemm_set', 'gemm_qset', 'gemm_cal', 'gemm_wb', 'gemm_wbq')


class CycleTap:
    """Attribute simulated cycles to instruction classes (CPU vs accelerator)."""
    def __enter__(self):
        self.by = collections.Counter()
        self.orig = rv32.Stats.add
        tap = self

        def add(stats, cls, cyc):
            tap.by[cls] += cyc
            tap.orig(stats, cls, cyc)
        rv32.Stats.add = add
        return self

    def __exit__(self, *exc):
        rv32.Stats.add = self.orig


def layer_plan(mode, A, B, bits, accel):
    M, K = A.shape
    N = B.shape[1]
    geom = resolve_mode(mode, M, bits)
    vector = geom == 'gemm_vec'
    Mp = M if vector else pad_to(M, 4)
    Np = pad_to(N, 16 if vector else 4)
    cap = accel['tile_buf_bytes'] if EXTENSIONS.get(mode, {}).get('reuse') else None
    plan = gemm_plan(Mp, Np, K, bits, True, vector, cap)
    resident = None
    if plan['reuse']:
        resident = plan['tileA'] if plan['order'] == 'ij' else plan['tileB']
    return dict(geometry='1x16' if vector else '4x4', order=plan['order'], reuse=plan['reuse'],
                tileA_bytes=plan['tileA'], tileB_bytes=plan['tileB'], resident_bytes=resident)


def run(cfg, mode, E, x, accel_cycles=None):
    accel = dict(DEFAULT_ACCEL_CYCLES, **(accel_cycles or {}))
    layers = {}

    def mm(A, B, bits, name, rq=None):
        fused = mode == 'gemm_fused' and rq is not None
        with CycleTap() as tap:
            C, st = run_matmul(A, B, mode, bits, accel_cycles=accel_cycles,
                               requant=rq if fused else None)
        acc = A @ B
        expect = requantize(acc, rq) if fused else acc.astype(np.int32)
        if not np.array_equal(C.astype(np.int64), np.asarray(expect, np.int64)):
            raise AssertionError((cfg, mode, name, 'layer mismatch'))
        accel_cyc = sum(tap.by[c] for c in ACCEL_CLASSES)
        layers[name] = dict(M=A.shape[0], K=A.shape[1], N=B.shape[1], bits=bits,
                            fused_writeback=fused, **layer_plan(mode, A, B, bits, accel),
                            cycles=st.cycles, instret=st.instret,
                            mem_rd_bytes=st.mem_rd_bytes, mem_wr_bytes=st.mem_wr_bytes,
                            cycles_by_class={c: tap.by[c] for c in ACCEL_CLASSES if tap.by[c]},
                            cpu_cycles=st.cycles - accel_cyc)
        return C.astype(np.int64)

    if mode == 'gemm_fused':
        out = int_forward_fused(E, x, matmul=mm)
        ref = int_forward_fused(E, x)
    else:
        out = int_forward(E, x, matmul=mm)
        ref = int_forward(E, x)
    if not np.array_equal(out, ref):
        raise AssertionError((cfg, mode, 'final logits mismatch'))
    tot = {k: sum(l[k] for l in layers.values())
           for k in ('cycles', 'instret', 'mem_rd_bytes', 'mem_wr_bytes')}
    return dict(layers=layers, total=tot, pred=int(out.argmax()))


def main():
    _, _, xte, yte = load_mnist()
    x = xte[:1]
    R = dict(image=0, label=int(yte[0]), scalar_opt_cycles=SCALAR_OPT_CYCLES,
             accel_params=dict(DEFAULT_ACCEL_CYCLES), configs={})
    for cfg in CFGS:
        with open(ROOT / 'checkpoints' / f'int_qat_{cfg}.pkl', 'rb') as f:
            E = pickle.load(f)
        R['configs'][cfg] = {}
        base = None
        for mode in MODES:
            r = run(cfg, mode, E, x)
            base = base or r['total']['cycles']
            r['speedup_vs_hybrid'] = round(base / r['total']['cycles'], 3)
            r['speedup_vs_scalar_opt'] = round(SCALAR_OPT_CYCLES / r['total']['cycles'], 1)
            R['configs'][cfg][mode] = r
            t = r['total']
            print(f"{cfg} {mode:14s} cycles={t['cycles']:>7,} instret={t['instret']:>6,} "
                  f"rd={t['mem_rd_bytes']:>7,} wr={t['mem_wr_bytes']:>6,} "
                  f"x{r['speedup_vs_hybrid']:.2f} vs hybrid, x{r['speedup_vs_scalar_opt']} vs scalar",
                  flush=True)
    # Sensitivity of the full extension set to operand-buffer size and bus width.
    R['sweep'] = dict(mode='gemm_fused', tile_buf_bytes=list(BUFS), bus_bytes=list(BUSES), cycles={})
    for cfg in CFGS:
        with open(ROOT / 'checkpoints' / f'int_qat_{cfg}.pkl', 'rb') as f:
            E = pickle.load(f)
        for bus in BUSES:
            for buf in BUFS:
                t = run(cfg, 'gemm_fused', E, x, dict(bus_bytes=bus, tile_buf_bytes=buf))
                R['sweep']['cycles'][f'{cfg}/bus{bus}/buf{buf}'] = t['total']['cycles']
            print(cfg, f'bus={bus}', [R['sweep']['cycles'][f'{cfg}/bus{bus}/buf{b}'] for b in BUFS], flush=True)
    out = ROOT / 'explore' / 'results' / 'ablation.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
