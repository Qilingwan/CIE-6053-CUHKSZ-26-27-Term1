"""Statistical estimate of zero-skipping on top of gemm_final (not a simulation).

For every image of the MNIST test set the integer inputs of each layer are taken
from the fused NumPy reference (identical to the gemm_final machine code). A PE
step of a tile consumes `lanes` consecutive k values of all tile rows; it could be
skipped when all of those activations are zero. Using the same per-tile timing as
rvsim.accel (cal = cal_overhead + max(bus bursts, PE steps)), the cycles saved by
skipping s steps of a tile are max(b, pe) - max(b, pe - s), so a step only helps
when the tile is compute-bound. A second, upper variant also stops fetching the
weight rows of k values whose activations are zero in every tile row (tiles that
stream B). Data-dependent control, zero detection and the irregular fetch are not
modelled. Writes explore/results/zero_skip.json.
  python -m explore.zero_skip
"""
import json
import pickle
from pathlib import Path
import numpy as np
from lenet.data import load_mnist
from lenet.quant import layer_A
from rvsim.accel import DEFAULT_ACCEL_CYCLES, TERNARY_LANES
from rvsim.kernels import EXTENSIONS, gemm_plan, pad_to, resolve_mode
from explore.fused import export_fused, int_forward_fused, requantize

ROOT = Path(__file__).resolve().parents[1]
MODE = 'gemm_final'
CFGS = ('int8', 'int4', 'int2')


def layer_timing(M, K, N, bits, conv):
    """Plan, lanes and per-tile bus bursts (Mt x Nt) of one layer under MODE."""
    c, ext = DEFAULT_ACCEL_CYCLES, EXTENSIONS[MODE]
    vector = resolve_mode(MODE, M, bits) == 'gemm_vec'
    rows, cols = (1, 16) if vector else (4, 4)
    Mp, Np = pad_to(M, rows), pad_to(N, cols)
    ternary = ext['ternary'] and bits == 2
    implicit = ext['implicit'] and conv
    plan = gemm_plan(Mp, Np, K, bits, True, vector, c['tile_buf_bytes'], implicit, ternary)
    lanes = TERNARY_LANES if ternary else max(1, 8 // bits)
    Mt, Nt = Mp // rows, Np // cols
    burst = lambda n: -(-n // c['bus_bytes'])
    na, nb = plan['tileA'], plan['tileB']
    keep_a = na <= c['tile_buf_bytes']
    keep_b = nb <= c['tile_buf_bytes']
    a_load = np.ones((Mt, Nt), bool)
    b_load = np.ones((Mt, Nt), bool)
    if plan['reuse'] and plan['order'] == 'ij' and keep_a:
        a_load[:, 1:] = False
    if plan['reuse'] and plan['order'] == 'ji' and keep_b:
        b_load[1:, :] = False
    if na == 0:
        a_load[:] = False
    a_bursts = a_load * burst(na)
    return dict(plan=plan, rows=rows, cols=cols, Mt=Mt, Nt=Nt, lanes=lanes,
                pe=-(-K // lanes), a_bursts=a_bursts, b_load=b_load,
                bursts=a_bursts + b_load * burst(nb), b_bytes_per_k=cols * bits / 8)


def tile_savings(t, A, K):
    """Saved gemm_cal cycles per image: (compute-only, compute + weight rows)."""
    nb_img = A.shape[0]
    rows, Mt, lanes, pe = t['rows'], t['Mt'], t['lanes'], t['pe']
    Ap = np.zeros((nb_img, Mt * rows, K), bool)
    Ap[:, :A.shape[1]] = A != 0
    nz = Ap.reshape(nb_img, Mt, rows, K).any(axis=2)              # k value used by any tile row
    chunks = np.zeros((nb_img, Mt, pe * lanes), bool)
    chunks[:, :, :K] = nz
    skip = (~chunks.reshape(nb_img, Mt, pe, lanes).any(axis=3)).sum(axis=2)   # (img, Mt)
    zero_k = K - nz.sum(axis=2)                                   # all-zero k rows per row tile
    bus = DEFAULT_ACCEL_CYCLES['bus_bytes']
    b_cut = np.where(t['b_load'][None], np.ceil(
        (K - zero_k[:, :, None]) * t['b_bytes_per_k'] / bus), 0)
    b0 = t['bursts'][None]                                        # (1, Mt, Nt)
    base = np.maximum(b0, pe)
    s = skip[:, :, None]
    compute = (base - np.maximum(b0, pe - s)).sum(axis=(1, 2))
    upper = (base - np.maximum(t['a_bursts'][None] + b_cut, pe - s)).sum(axis=(1, 2))
    zero_steps = 1 - nz.mean(axis=(1, 2))                         # element-level, all tile rows
    return compute, upper, zero_steps, skip.sum(axis=1) / (Mt * pe)


def main(bs=500):
    _, _, x, _ = load_mnist()
    abl = json.loads((ROOT / 'explore' / 'results' / 'ablation.json').read_text())
    R = dict(mode=MODE, images=len(x), accel_params=dict(DEFAULT_ACCEL_CYCLES), configs={})
    for cfg in CFGS:
        with open(ROOT / 'checkpoints' / f'int_qat_{cfg}.pkl', 'rb') as f:
            E = pickle.load(f)
        F = export_fused(E)
        final = abl['configs'][cfg][MODE]
        timing = {}
        acc = {e['name']: dict(compute=[], upper=[], zero_steps=[], skip_frac=[]) for e in E}

        def mm(A, B, bits, name, rq, fmap):
            e = next(l for l in E if l['name'] == name)
            nb_img = len(xb)
            M, K, N = A.shape[0] // nb_img, A.shape[1], B.shape[1]
            if name not in timing:
                timing[name] = layer_timing(M, K, N, bits, e['type'] == 'conv')
                t = timing[name]
                model = int((DEFAULT_ACCEL_CYCLES['cal_overhead']
                             + np.maximum(t['bursts'], t['pe'])).sum())
                sim = final['layers'][name]['cycles_by_class']['gemm_cal']
                if model != sim:
                    raise AssertionError((cfg, name, 'tile timing model', model, sim))
            comp, upper, zs, sf = tile_savings(timing[name], A.reshape(nb_img, M, K), K)
            a = acc[name]
            a['compute'].append(comp); a['upper'].append(upper)
            a['zero_steps'].append(zs); a['skip_frac'].append(sf)
            out = A @ B
            return out if rq is None else requantize(out, rq)

        for i in range(0, len(x), bs):
            xb = x[i:i + bs]
            int_forward_fused(E, xb, F, matmul=mm)
        total = final['total']['cycles']
        comp = sum(np.concatenate(a['compute']) for a in acc.values())
        upper = sum(np.concatenate(a['upper']) for a in acc.values())
        pct = lambda v: {f'P{p}': int(np.percentile(v, p)) for p in (10, 50, 90)}
        R['configs'][cfg] = dict(
            final_cycles=total,
            saved_compute=dict(mean=float(comp.mean()), **pct(comp)),
            saved_with_weight_rows=dict(mean=float(upper.mean()), **pct(upper)),
            estimated_cycles=dict(compute=float(total - comp.mean()),
                                  with_weight_rows=float(total - upper.mean())),
            layers={n: dict(lanes=timing[n]['lanes'], pe_steps_per_tile=timing[n]['pe'],
                            zero_k_all_rows=float(np.concatenate(a['zero_steps']).mean()),
                            skippable_step_fraction=float(np.concatenate(a['skip_frac']).mean()),
                            saved_compute_mean=float(np.concatenate(a['compute']).mean()),
                            saved_with_weight_rows_mean=float(np.concatenate(a['upper']).mean()))
                    for n, a in acc.items()})
        r = R['configs'][cfg]
        print(cfg, total, r['saved_compute'], r['saved_with_weight_rows'], flush=True)
    out = ROOT / 'explore' / 'results' / 'zero_skip.json'
    out.write_text(json.dumps(R, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
