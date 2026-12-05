"""Build all tables (results/summary.md) and figures (results/figs/*.png)."""
import os, tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from result_checks import validate_report_inputs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
# Validate every input before creating or overwriting any report artifact.
acc, sim, sweep, validation = validate_report_inputs()
# Render into staging: a rendering failure also leaves published files intact.
staging = tempfile.TemporaryDirectory(prefix='.report-', dir=RES)
FIG = os.path.join(staging.name, 'figs')
os.makedirs(FIG, exist_ok=True)
CFGS = ['int16', 'int8', 'int4', 'int2']
MODES = ['scalar', 'scalar_opt', 'dot', 'gemm', 'gemm_blk']
MLABEL = dict(scalar='RV32IM scalar (naive)', scalar_opt='RV32IM scalar (unrolled)', dot='DOT (FlexBits)', gemm='GEMM 4x4', gemm_blk='GEMM 4x4 + blocked')
COL = dict(scalar='#b5b5b5', scalar_opt='#6b6b6b', dot='#e1a038', gemm='#3b75af', gemm_blk='#c4622d')
if all(f'{c}/gemm_hybrid' in sim for c in CFGS):
    MODES.append('gemm_hybrid')
MLABEL['gemm_hybrid'] = 'GEMM hybrid 4x4 / 1x16'
COL['gemm_hybrid'] = '#32865b'
LAYERS = ['conv1', 'conv2', 'fc1', 'fc2', 'fc3']
F_MHZ, P_BASE_MW, P_GEMM_MW = 100, 0.94, 1.06   # Session 2 slides, CMOS 55nm (RI5CY / RV-GEMM)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .3, 'savefig.dpi': 160, 'savefig.bbox': 'tight'})


def tot(cfg, mode, f='cycles'):
    return sum(l[f] for l in sim[f'{cfg}/{mode}']['layers'].values())


md = ['# Results summary', '',
      'All numbers produced by `train.py`, `quantize.py`, `run_sim.py`, `design_sweep.py`, `analyze.py`.', '']

# ---------- accuracy
md += ['## 1. Accuracy (MNIST test set, 10 000 images, integer matmul + host postprocessing)', '',
       '| Config | layer bits (conv1,conv2,fc1,fc2,fc3) | PTQ | QAT |', '|---|---|---|---|',
       f"| FP32 | - | {acc['fp32']*100:.2f}% | |"]
bitsdesc = dict(int16='16,16,16,16,16', int8='8,8,8,8,8', int4='8,4,4,4,8', int2='8,2,2,2,8')
for c in CFGS:
    q = acc.get(f'qat_{c}')
    md.append(f"| {c.upper()} | {bitsdesc[c]} | {acc[f'ptq_{c}']*100:.2f}% | {q*100:.2f}% |" if q else
              f"| {c.upper()} | {bitsdesc[c]} | {acc[f'ptq_{c}']*100:.2f}% (64-bit acc) / "
              f"{acc['ptq_int16_acc32']*100:.2f}% (32-bit acc, overflow) | - |")
md.append('')

fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(3); w = .36
ptq = [acc[f'ptq_{c}'] * 100 for c in CFGS[1:]]; qat = [acc[f'qat_{c}'] * 100 for c in CFGS[1:]]
b1 = ax.bar(x - w / 2, ptq, w, label='PTQ', color='#b9c7d6'); b2 = ax.bar(x + w / 2, qat, w, label='QAT', color='#1b3f66')
ax.axhline(acc['fp32'] * 100, ls='--', c='k', lw=1, label=f"FP32 {acc['fp32']*100:.2f}%")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() - 2.5, f'{r.get_height():.1f}', ha='center',
                fontsize=8, color='k' if bars is b1 else 'w')
ax.set_xticks(x, ['INT8', 'INT4\n(8-4-4-4-8)', 'INT2\n(8-2-2-2-8)']); ax.set_ylim(60, 103)
ax.set_ylabel('Test accuracy (%)'); ax.set_title('Quantized LeNet-5 accuracy'); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, fontsize=8, frameon=False)
fig.savefig(os.path.join(FIG, 'fig1_accuracy.png')); plt.close(fig)

# ---------- totals
md += ['## 2. One inference on the simulator (all 5 layers, matmul part)', '',
       '| Config | Implementation | Cycles | vs naive scalar | vs unrolled scalar | Instructions | Mem read (B) | Mem write (B) | MAC/cycle |',
       '|---|---|---|---|---|---|---|---|---|']
macs = sum(l['macs'] for l in sim['int8/scalar']['layers'].values())
for c in CFGS:
    for m in MODES:
        cy = tot(c, m)
        md.append(f"| {c.upper()}{'*' if c == 'int16' else ''} | {MLABEL[m]} | {cy:,} | {tot(c,'scalar')/cy:.1f}x | {tot(c,'scalar_opt')/cy:.1f}x | {tot(c,m,'instret'):,} | "
                  f"{tot(c,m,'mem_rd_bytes'):,} | {tot(c,m,'mem_wr_bytes'):,} | {macs/cy:.2f} |")
md += ['', f'Useful MACs per inference: {macs:,}. Every layer of every run was checked bit-exactly against '
       'numpy with 32-bit wrap-around arithmetic (what the hardware computes). For INT8/INT4/INT2 the full '
       'inference also matches the integer reference model exactly.',
       '', '\\* INT16 overflows the 32-bit accumulators, so its outputs differ from the 64-bit reference '
       '(see accuracy table); its rows are kept for cost comparison only.',
       '', 'Naive scalar = straightforward triple loop on the GEMM data layout; unrolled scalar = contiguous '
       'rows + K loop unrolled x4 (what a good compiler would emit for RV32IM). DOT loops are not unrolled. Scalar code has no sub-byte loads, '
       'so INT4/INT2 data are stored one element per byte there (same traffic as INT8).', '']

fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(CFGS)); w = .8 / len(MODES)
for i, m in enumerate(MODES):
    axs[0].bar(x + (i - (len(MODES)-1)/2) * w, [tot(c, m) for c in CFGS], w, label=MLABEL[m], color=COL[m])
    axs[1].bar(x + (i - (len(MODES)-1)/2) * w, [tot(c, m, 'mem_rd_bytes') / 1024 for c in CFGS], w, color=COL[m])
axs[0].set_yscale('log'); axs[0].set_ylabel('Cycles (log)'); axs[0].set_title('Cycles per inference')
axs[1].set_yscale('log'); axs[1].set_ylabel('KiB read (log)'); axs[1].set_title('Data-memory reads per inference')
for a in axs:
    a.set_xticks(x, [c.upper() for c in CFGS])
from matplotlib.ticker import FixedLocator, NullLocator
axs[1].yaxis.set_major_locator(FixedLocator([150, 300, 600, 1200]))
axs[1].yaxis.set_minor_locator(NullLocator())
axs[1].set_yticklabels(['150', '300', '600', '1200'])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, fontsize=8.5, loc='lower center', bbox_to_anchor=(.5, -.15), frameon=False)
fig.savefig(os.path.join(FIG, 'fig2_cycles_memory.png')); plt.close(fig)

# ---------- per layer
md += ['## 3. Per-layer view (INT8)', '',
       '| Layer | M x K x N | MACs | naive scalar | unrolled scalar | DOT.B | GEMM | GEMM MAC/cycle | PE utilisation |',
       '|---|---|---|---|---|---|---|---|---|']
for L in LAYERS:
    l = {m: sim[f'int8/{m}']['layers'][L] for m in MODES}
    g = l['gemm']
    util = g['macs'] / (16 * g['cycles'])
    md.append(f"| {L} | {g['M']}x{g['K']}x{g['N']} | {g['macs']:,} | {l['scalar']['cycles']:,} | {l['scalar_opt']['cycles']:,} | {l['dot']['cycles']:,} | "
              f"{g['cycles']:,} | {g['macs']/g['cycles']:.2f} | {util*100:.0f}% |")
md += ['', 'PE utilisation = useful MACs / (16 x cycles). FC layers with batch 1 have M = 1, so 3 of 4 PE rows '
       'multiply zero padding; conv1 has N = 6 channels, padded to 8.', '']

fig, ax = plt.subplots(figsize=(7, 3.0))
cmap = ['#1b3f66', '#3b75af', '#7fa8d1', '#e1a038', '#c4622d']
rows = [('int8/scalar', 'Scalar INT8'), ('int8/scalar_opt', 'Unrolled scalar INT8'), ('int8/dot', 'DOT.B INT8'), ('int8/gemm', 'GEMM INT8'), ('int2/gemm_blk', 'GEMM+blk INT2')]
for r, (k, lab) in enumerate(rows):
    ly = sim[k]['layers']; T = sum(ly[L]['cycles'] for L in LAYERS); left = 0
    for j, L in enumerate(LAYERS):
        v = ly[L]['cycles'] / T * 100
        ax.barh(r, v, left=left, color=cmap[j], label=L if r == 0 else None)
        if v > 6:
            ax.text(left + v / 2, r, f'{v:.0f}%', ha='center', va='center', color='w', fontsize=8)
        left += v
ax.set_yticks(range(len(rows)), [l for _, l in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel('Share of cycles (%)'); ax.legend(ncol=5, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.2), frameon=False); ax.grid(False)
ax.set_title('Where the cycles go (per layer)')
fig.savefig(os.path.join(FIG, 'fig3_layer_breakdown.png')); plt.close(fig)

# ---------- roofline
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ai = np.logspace(-2.3, 1.5, 200); BW = 4
ax.plot(ai, np.minimum(BW * ai, 16), c='#1b3f66', lw=2, label='PE array roof (16 MAC/cyc, 4 B/cyc)')
ax.plot(ai, np.minimum(BW * ai, 1), c='#8c8c8c', lw=2, label='scalar core roof (1 MAC/cyc)')
ax.plot(ai, np.minimum(BW * ai, 4), c='#e1a038', lw=1.5, ls='--', label='DOT.B roof (4 MAC/cyc)')
mk = dict(conv1='o', conv2='s', fc1='^', fc2='v', fc3='D')
for k, m in (('int8/scalar', 'scalar'), ('int8/scalar_opt', 'scalar_opt'), ('int8/dot', 'dot'), ('int8/gemm', 'gemm'), ('int2/gemm_blk', 'gemm_blk')):
    for L, l in sim[k]['layers'].items():
        I = l['macs'] / (l['mem_rd_bytes'] + l['mem_wr_bytes'])
        ax.scatter(I, l['macs'] / l['cycles'], marker=mk[L], color=COL[m], s=40, edgecolor='k', lw=.4, zorder=3)
from matplotlib.lines import Line2D
leg1 = ax.legend(fontsize=7, loc='upper left', title='Roofs', title_fontsize=7)
ax.add_artist(leg1)
hm = [Line2D([], [], ls='', marker='o', color=COL[m], markersize=6,
             label=MLABEL[m] + (' (INT2)' if m == 'gemm_blk' else ' (INT8)')) for m in MODES if m != 'gemm_hybrid']
hl = [Line2D([], [], ls='', marker=mk[L], color='w', markeredgecolor='k', markersize=6, label=L) for L in LAYERS]
leg2 = ax.legend(handles=hm, fontsize=7, loc='lower right', title='Implementation', title_fontsize=7)
ax.add_artist(leg2)
ax.legend(handles=hl, fontsize=7, loc='center right', title='Layer', title_fontsize=7)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(.02, 40)
ax.set_xlabel('Arithmetic intensity (MAC / byte of data traffic)'); ax.set_ylabel('Achieved MAC / cycle')
ax.set_title('Roofline of the RISC-V core + accelerators (4 B/cycle bus)')
fig.savefig(os.path.join(FIG, 'fig4_roofline.png')); plt.close(fig)

# ---------- energy estimate
md += ['## 4. ASIC cost / energy estimate (CMOS 55 nm, 100 MHz, Session 2 slide data)', '',
       'RI5CY baseline: 2.93 mm2, 0.94 mW. RV-GEMM (RI5CY + GEMM unit): 3.00 mm2 (+2.4%), 1.06 mW (+12.8%).', '',
       '| Config / implementation | Cycles | Latency @100 MHz | Energy per inference |', '|---|---|---|---|']
E0 = None
for k, p in (('int8/scalar_opt', P_BASE_MW), ('int8/dot', P_GEMM_MW), ('int8/gemm', P_GEMM_MW), ('int2/gemm_blk', P_GEMM_MW)):
    c, m = k.split('/'); cy = tot(c, m); t_ms = cy / (F_MHZ * 1e3); e = p * t_ms
    E0 = E0 or e
    md.append(f'| {c.upper()} {MLABEL[m]} | {cy:,} | {t_ms:.2f} ms | {e:.2f} uJ' + (' (baseline) |' if e == E0 else f' ({E0/e:.0f}x lower) |'))
md += ['', 'Baseline = unrolled scalar. Assumption: average power of the slide design is used for every accelerated case; '
       'only the matmul part of the network is counted.', '']

# ---------- design sweep
md += ['## 5. Design-space sweep: data-bus width (GEMM, blocked layout)', '',
       '| Config | 4 B/cycle | 8 B/cycle | 16 B/cycle |', '|---|---|---|---|']
for c in ('int8', 'int4', 'int2'):
    md.append(f"| {c.upper()} | " + ' | '.join(f"{sweep[f'{c}/bus{b}']:,}" for b in (4, 8, 16)) + ' |')
md += ['', 'Once the bus delivers >= 8 B/cycle every config is limited by the 4x4 PE array '
       '(compute roof); a wider/low-bit PE array is needed to profit further from INT4/INT2.', '']
fig, ax = plt.subplots(figsize=(5, 3.2))
for c, col, st, ms in zip(('int8', 'int4', 'int2'), ('#3b75af', '#e1a038', '#c4622d'), ('o-', 's-', 'o--'), (6, 10, 5)):
    ax.plot([4, 8, 16], [sweep[f'{c}/bus{b}'] for b in (4, 8, 16)], st, c=col, ms=ms,
            label=c.upper() + (' (same as INT4)' if c == 'int2' else ''))
ax.axhline(sweep['int8/bus16'], c='k', lw=.8, ls=':')
ax.text(4.2, sweep['int8/bus16'] - 2600, 'PE-array (compute) bound', fontsize=8)
ax.set_ylim(44000, 98000)
ax.set_xscale('log', base=2); ax.set_xticks([4, 8, 16], ['4', '8', '16'])
ax.set_xlabel('Data bus width (bytes / cycle)'); ax.set_ylabel('Cycles per inference'); ax.legend()
ax.set_title('GEMM accelerator: memory-bound -> compute-bound')
fig.savefig(os.path.join(FIG, 'fig5_bus_sweep.png')); plt.close(fig)

if 'gemm_hybrid' in MODES:
    md += ['## 6. Integrated hybrid geometry (batch 1)', '',
           'The normal runner selects 1x16 for M=1 with INT2/INT4, otherwise blocked 4x4. '
           'Both have 16 MACs per step; equal area, frequency and power are NOT established. '
           'Host packing, im2col and floating-point postprocessing are outside these cycle counts.', '',
           '| Config | Blocked 4x4 cycles | Hybrid cycles | Cycle reduction |', '|---|---|---|---|']
    for c in CFGS:
        base, hybrid = tot(c, 'gemm_blk'), tot(c, 'gemm_hybrid')
        md.append(f'| {c} | {base:,} | {hybrid:,} | {100*(1-hybrid/base):.2f}% |')
    md += ['', '| INT4 layer | Selected implementation | Old cycles | New cycles |', '|---|---|---|---|']
    for name in LAYERS:
        old = sim['int4/gemm_blk']['layers'][name]
        new = sim['int4/gemm_hybrid']['layers'][name]
        md.append(f"| {name} | {new['implementation']} | {old['cycles']:,} | {new['cycles']:,} |")
    md += ['', 'No borrowed ASIC power/area estimate is assigned to the hybrid geometry. '
           'LUT remains an experimental correctness/cost study in demos/, not the production execution path.', '',
           '| Hybrid config | 4 B/cycle | 8 B/cycle | 16 B/cycle |', '|---|---|---|---|']
    for c in ('int8', 'int4', 'int2'):
        md.append(f'| {c} | ' + ' | '.join(str(sweep[f'{c}/gemm_hybrid/bus{b}']) for b in (4,8,16)) + ' |')
    md.append('')
    if validation:
        md += ['### Full-set production validation', '', validation['scope'], '']
        for c, v in validation['configs'].items():
            md.append(f"- {c}: {v['images']:,} images, {v['integer_outputs_checked']:,} exact FC outputs, "
                      f"{v['correct']:,} correct predictions ({v['accuracy']*100:.2f}%).")
        md += ['', 'Separately, tests/test_e2e.py checks all five simulated matrix products in '
               '111 inferences across INT8/INT4/INT2 and all six runner modes.', '']
with open(os.path.join(staging.name, 'summary.md'), 'w', encoding='utf-8') as file:
    file.write('\n'.join(md))
os.makedirs(os.path.join(RES, 'figs'), exist_ok=True)
for name in os.listdir(FIG):
    os.replace(os.path.join(FIG, name), os.path.join(RES, 'figs', name))
os.replace(os.path.join(staging.name, 'summary.md'), os.path.join(RES, 'summary.md'))
staging.cleanup()
print('\n'.join(md))
