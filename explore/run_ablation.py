"""Ablation of the exploratory accelerator extensions on one LeNet-5 inference.

For INT8/INT4/INT2 (QAT models) every layer runs as machine code on the
simulator under gemm_hybrid (baseline) and every mode in rvsim.kernels.EXTENSIONS
(gemm_reuse, gemm_reuse_sw, gemm_fused, gemm_implicit, gemm_ternary, gemm_final).
Each layer is checked bit-exactly against NumPy and each final
logit vector against its reference model. Writes explore/results/ablation.json
(other datasets: ablation_<dataset>.json, without the buffer/bus sweeps).
  python -m explore.run_ablation [--dataset fashion|cifar10]
"""
import argparse
import collections
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist, artifact_dirs, DATASETS
from lenet.quant import int_forward
from rvsim import rv32
from rvsim.accel import DEFAULT_ACCEL_CYCLES
from rvsim.kernels import run_matmul, resolve_mode, gemm_plan, pad_to, EXTENSIONS
from explore.fused import int_forward_fused, requantize

ROOT = Path(__file__).resolve().parents[1]
CFGS = ('int8', 'int4', 'int2')
MODES = ('gemm_hybrid', *EXTENSIONS)
BUFS = (256, 512, 1024, 2048)
BUSES = (4, 8, 16)
ACCEL_CLASSES = ('gemm_set', 'gemm_qset', 'gemm_fmap', 'gemm_cal', 'gemm_wb', 'gemm_wbq')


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


def layer_plan(mode, A, B, bits, accel, fmap):
    M, K = A.shape
    N = B.shape[1]
    ext = EXTENSIONS.get(mode, {})
    geom = resolve_mode(mode, M, bits)
    vector = geom == 'gemm_vec'
    Mp = M if vector else pad_to(M, 4)
    Np = pad_to(N, 16 if vector else 4)
    cap = accel['tile_buf_bytes'] if ext.get('reuse') else None
    ternary = ext.get('ternary', False) and bits == 2
    plan = gemm_plan(Mp, Np, K, bits, True, vector, cap, fmap is not None, ternary)
    resident = None
    if plan['reuse']:
        resident = plan['tileA'] if plan['order'] == 'ij' else plan['tileB']
    fmap_bytes = None if fmap is None else (int(np.size(fmap['x'])) * (1 if ternary else bits) + 7) // 8
    return dict(geometry='1x16' if vector else '4x4', order=plan['order'], reuse=plan['reuse'],
                implicit_im2col=fmap is not None, ternary=ternary, fmap_bytes=fmap_bytes,
                tileA_bytes=plan['tileA'], tileB_bytes=plan['tileB'], resident_bytes=resident)


def run(cfg, mode, E, x, accel_cycles=None):
    accel = dict(DEFAULT_ACCEL_CYCLES, **(accel_cycles or {}))
    layers = {}

    ext = EXTENSIONS.get(mode, {})

    def mm(A, B, bits, name, rq=None, fmap=None):
        fused = ext.get('fused', False) and rq is not None
        fmap = fmap if ext.get('implicit') else None
        with CycleTap() as tap:
            C, st = run_matmul(A, B, mode, bits, accel_cycles=accel_cycles,
                               requant=rq if fused else None, fmap=fmap)
        acc = A @ B
        expect = requantize(acc, rq) if fused else acc.astype(np.int32)
        if not np.array_equal(C.astype(np.int64), np.asarray(expect, np.int64)):
            raise AssertionError((cfg, mode, name, 'layer mismatch'))
        accel_cyc = sum(tap.by[c] for c in ACCEL_CLASSES)
        layers[name] = dict(M=A.shape[0], K=A.shape[1], N=B.shape[1], bits=bits,
                            fused_writeback=fused, **layer_plan(mode, A, B, bits, accel, fmap),
                            cycles=st.cycles, instret=st.instret,
                            mem_rd_bytes=st.mem_rd_bytes, mem_wr_bytes=st.mem_wr_bytes,
                            cycles_by_class={c: tap.by[c] for c in ACCEL_CLASSES if tap.by[c]},
                            cpu_cycles=st.cycles - accel_cyc)
        return C.astype(np.int64)

    if ext.get('fused'):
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


def load_model(dataset, cfg):
    with open(Path(artifact_dirs(dataset)[0]) / f'int_qat_{cfg}.pkl', 'rb') as f:
        return pickle.load(f)


def scalar_opt_cycles(E, x):
    """Unrolled RV32IM baseline. INT2/INT4 data are stored one byte per element in
    scalar code, so this is the same for the INT8/INT4/INT2 models."""
    total = 0

    def mm(A, B, bits, name):
        nonlocal total
        C, st = run_matmul(A, B, 'scalar_opt', bits)
        total += st.cycles
        return C.astype(np.int64)
    int_forward(E, x, matmul=mm)
    return total


def main(dataset='mnist'):
    _, _, xte, yte = load_mnist(dataset)
    x = xte[:1]
    scalar = scalar_opt_cycles(load_model(dataset, 'int8'), x)
    R = dict(dataset=dataset, image=0, label=int(yte[0]), scalar_opt_cycles=scalar,
             accel_params=dict(DEFAULT_ACCEL_CYCLES), configs={})
    for cfg in CFGS:
        E = load_model(dataset, cfg)
        R['configs'][cfg] = {}
        base = None
        for mode in MODES:
            r = run(cfg, mode, E, x)
            base = base or r['total']['cycles']
            r['speedup_vs_hybrid'] = round(base / r['total']['cycles'], 3)
            if 'gemm_fused' in R['configs'][cfg]:
                r['speedup_vs_fused'] = round(
                    R['configs'][cfg]['gemm_fused']['total']['cycles'] / r['total']['cycles'], 3)
            r['speedup_vs_scalar_opt'] = round(scalar / r['total']['cycles'], 1)
            R['configs'][cfg][mode] = r
            t = r['total']
            print(f"{cfg} {mode:14s} cycles={t['cycles']:>7,} instret={t['instret']:>6,} "
                  f"rd={t['mem_rd_bytes']:>7,} wr={t['mem_wr_bytes']:>6,} "
                  f"x{r['speedup_vs_hybrid']:.2f} vs hybrid, x{r['speedup_vs_scalar_opt']} vs scalar",
                  flush=True)
    name = 'ablation.json' if dataset == 'mnist' else f'ablation_{dataset}.json'
    if dataset != 'mnist':
        write(R, name)
        return
    # Sensitivity of the full extension set to operand-buffer size and bus width.
    R['sweep'] = dict(mode='gemm_fused', tile_buf_bytes=list(BUFS), bus_bytes=list(BUSES), cycles={})
    for cfg in CFGS:
        E = load_model(dataset, cfg)
        for bus in BUSES:
            for buf in BUFS:
                t = run(cfg, 'gemm_fused', E, x, dict(bus_bytes=bus, tile_buf_bytes=buf))
                R['sweep']['cycles'][f'{cfg}/bus{bus}/buf{buf}'] = t['total']['cycles']
            print(cfg, f'bus={bus}', [R['sweep']['cycles'][f'{cfg}/bus{bus}/buf{b}'] for b in BUFS], flush=True)
    # Bus-width sensitivity of the complete set (default buffers).
    R['sweep_final'] = dict(mode='gemm_final', bus_bytes=list(BUSES), cycles={})
    for cfg in CFGS:
        E = load_model(dataset, cfg)
        for bus in BUSES:
            R['sweep_final']['cycles'][f'{cfg}/bus{bus}'] = \
                run(cfg, 'gemm_final', E, x, dict(bus_bytes=bus))['total']['cycles']
        print(cfg, 'gemm_final bus', [R['sweep_final']['cycles'][f'{cfg}/bus{b}'] for b in BUSES], flush=True)
    write(R, name)


def write(R, name):
    out = ROOT / 'explore' / 'results' / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mnist', choices=list(DATASETS))
    main(ap.parse_args().dataset)
