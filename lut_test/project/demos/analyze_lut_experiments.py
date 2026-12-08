"""Render a standalone LUT experiment report; never modifies main reports."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(source, output):
    report = json.loads(source.read_text(encoding='utf-8'))
    if report.get('schema_version') != 1:
        raise ValueError('Unsupported report schema')
    output.mkdir(parents=True, exist_ok=True)
    md = ['# LUT experiments 1, 2, 4', '',
          'LUT cycles: analytical task schedule. GEMM cycles: RV32 instruction simulation.',
          'Matmul only; no equal-area claim. Host timings are uncontrolled single-run samples.',
          f"Correctness sample: {len(report['image_indices'])} images; full test set: {report['full_test_set']}.", '',
          '## Experiment 1: layer selection', '',
          '| Config | LUT layers | Exact logits | Correct/images | Combined cycles | Speedup |',
          '|---|---|---|---|---|---|']
    for e in report['experiment1']:
        md.append(f"| {e['cfg']} | {','.join(e['layers']) or 'none'} | {e['exact_logits']} | {e['correct']}/{e['images']} | {e['combined_matmul_cycles']} | {e['speedup']:.3f} |" if e['feasible'] else f"| {e['cfg']} | {','.join(e['layers'])} | {e['exact_logits']} | {e['correct']}/{e['images']} | infeasible | - |")
    md += ['', '## Experiment 2: sampled crossover', '',
           'The first measured N with speedup > 1 is a sampled crossing, not a proven monotonic threshold.', '',
           '| Config | K | Group | Table policy | First sampled faster N |', '|---|---|---|---|---|']
    keys = sorted({(e['cfg'],e['shape'][1],e['group'],e['table_policy']) for e in report['experiment2']})
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for cfg,K,g,policy in keys:
        rows = sorted([e for e in report['experiment2'] if (e['cfg'],e['shape'][1],e['group'],e['table_policy']) == (cfg,K,g,policy)],key=lambda e:e['shape'][2])
        faster = [e['shape'][2] for e in rows if e['speedup'] is not None and e['speedup'] > 1]
        md.append(f"| {cfg} | {K} | {g} | {policy} | {min(faster) if faster else 'not observed'} |")
        valid = [e for e in rows if e['speedup'] is not None]
        if valid:
            ax = axes[0 if cfg == 'int4' else 1]
            ax.plot([e['shape'][2] for e in valid],[e['speedup'] for e in valid],marker='.',label=f'K={K}, g={g}, {policy}')
    for ax,cfg in zip(axes,['int4','int2']):
        ax.axhline(1,color='black',linestyle='--'); ax.set(xlabel='Output columns N',ylabel='Hybrid GEMM cycles / LUT cycles', title=cfg)
        if ax.lines and ax.get_legend_handles_labels()[0]: ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(output/'reuse.png',dpi=150); plt.close(fig)
    md += ['', '## Experiment 4: pipeline', '',
           'Stacked plot assigns overlapping wall time once, with priority compute > build > transfer.',
           'Service work is recorded separately in JSON; it must not be added as wall time.', '',
           '| Config/layer/policy | Schedule | Cycles | Local bytes | Hidden service cycles |', '|---|---|---|---|---|']
    valid=[]
    for e in report['experiment4']:
        c=e['cost']; label=f"{e['cfg']}/{e['layer']}/{e['table_policy']}"
        md.append(f"| {label} | {e['schedule']} | {c['cycles']} | {c['local_state_bytes']} | {c['hidden_service_cycles']} |" if c['feasible'] else f"| {label} | {e['schedule']} | infeasible: {c['reason']} | - | - |")
        if c['feasible']: valid.append(e)
    fig,ax=plt.subplots(figsize=(12,5)); bottom=[0]*len(valid)
    for kind in ('control','compute','build','transfer','idle'):
        values=[e['cost']['timeline_cycles'][kind] for e in valid]
        ax.bar(range(len(valid)),values,bottom=bottom,label=kind)
        bottom=[a+b for a,b in zip(bottom,values)]
    ax.set_xticks(range(len(valid)),[f"{e['cfg']} {e['layer']}\n{e['table_policy']}\n{e['schedule']}" for e in valid],rotation=90,fontsize=6)
    ax.set_ylabel('Modeled cycles'); ax.legend(); fig.tight_layout()
    fig.savefig(output/'pipeline.png',dpi=150); plt.close(fig)
    md += ['', '![Reuse](reuse.png)', '', '![Pipeline](pipeline.png)', '']
    (output/'summary.md').write_text('\n'.join(md),encoding='utf-8')
    print('Analysis saved:',output)


if __name__ == '__main__':
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=root/'results/lut_experiments/small.json')
    p.add_argument('--output',type=Path,default=root/'results/lut_experiments/analysis')
    args=p.parse_args(); analyze(args.input,args.output)
