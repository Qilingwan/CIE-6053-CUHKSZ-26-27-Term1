"""Reproducible full parameter scan; reads project code, writes independent results.

Run using aichip Python from the project root. No numerical results are inferred
from analytical timing; LUT arithmetic and RV32 baselines are checked separately.
"""
from pathlib import Path
import sys
import itertools
import gzip
import hashlib
import json
import pickle
import time
import platform
import math

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from demos.lut_feasibility import LUTConfig,PackedLUTWeights,lut_cost
from demos.run_lut_experiments import baseline
from lenet.data import _read
from lenet.quant import int_forward

OUT=ROOT/'results/lut_experiments/full_sensitivity'
OUT.mkdir(parents=True,exist_ok=True)
BUS=(4,8,16)
PORTS=(4,8,16)
BUILDERS=(1,4)
GROUPS=(2,4,8)
TILES=(32,128)
MEMORY=(256,1024,65536)
POLICIES=('retain','rebuild')
SCHEDULES=('serial','weight_overlap','build_overlap')
NS=(8,16,32,64,84,120,128,256,512)
begin=time.perf_counter()

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

metadata=dict(schema_version=1,python=platform.python_version(),numpy=np.__version__,
              buses=BUS,ports=PORTS,builders=BUILDERS,groups=GROUPS,tiles=TILES,memory_limits=MEMORY,
              schedules=SCHEDULES,policies=POLICIES,N=NS,K=[120,400],seed=6053,
              source_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in ('demos','rvsim','lenet') for p in sorted((ROOT/folder).glob('*.py'))},
              batch_script_sha256=sha(Path(__file__)),
              models={cfg:sha(ROOT/f'checkpoints/int_qat_{cfg}.pkl') for cfg in ('int4','int2')},
              dataset_sha256={p.name:sha(p) for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
              scope='M=1 analytical LUT scheduling; fresh RV32 GEMM baselines; fixed logical resources, not equal-area',
              capacity_method='Evaluate schedule once without a capacity bound. Feasibility for each bound is local_state_bytes <= bound; no spill implementation.',
              tolerance='All output comparisons exact; no floating tolerance',
              limitation='Abstract multiport LUT and independent builder; no physical bank/area/clock validation')
(OUT/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
best_fc={}
best_reuse={}
best_same={}
crossings={}
counts=dict(fc=0,reuse=0,arithmetic_cases=0,invariants=0)
feasible_counts={str(m):0 for m in MEMORY}
improved_counts={str(m):0 for m in MEMORY}
profile_best={}

def check_schedule(c):
    assert sum(c['timeline_cycles'].values())==c['cycles']
    assert c['hidden_service_cycles']>=0
    events=c['events']
    for resource in ('bus','builder','execute','control'):
        seq=sorted((e for e in events if e['resource']==resource),key=lambda e:e['start'])
        assert all(a['end']<=b['start'] for a,b in zip(seq,seq[1:])),resource
    counts['invariants']+=1

def scan(family,cfg,K,N,bases,stream,layer=None):
    bits=int(cfg[3:])
    for bus,ports,builders,g,tile,policy,schedule in itertools.product(BUS,PORTS,BUILDERS,GROUPS,TILES,POLICIES,SCHEDULES):
        c=LUTConfig(group=g,bus_bytes=bus,lookup_ports=ports,accumulator_lanes=ports,
                    builder_lanes=builders,weight_bits=bits,activation_bits=bits,
                    output_tile=tile,table_policy=policy,scheduled=True,
                    overlap=schedule!='serial',build_overlap=schedule=='build_overlap',
                    table_buffers=2 if schedule=='build_overlap' else 1)
        cost=lut_cost(1,K,N,c)
        check_schedule(cost)
        cap=cost['local_state_bytes']
        speedup=bases[bus]['gemm_hybrid']/cost['cycles']
        row=dict(family=family,cfg=cfg,layer=layer,K=K,N=N,bus=bus,ports=ports,
                 builders=builders,group=g,tile=tile,policy=policy,schedule=schedule,
                 cycles=cost['cycles'],capacity=cap,speedup=speedup,baseline=bases[bus],
                 feasible_limits=[m for m in MEMORY if cap<=m],
                 build_cycles=cost['table_build_cycles'],builds=cost['table_builds'],
                 hidden_service_cycles=cost['hidden_service_cycles'],timeline=cost['timeline_cycles'],
                 service=cost['service_cycles'],read_bytes=cost['read_bytes'])
        stream.write(json.dumps(row,separators=(',',':'))+'\n')
        counts[family]+=1
        for mem in MEMORY:
            if cap>mem:continue
            feasible_counts[str(mem)]+=1
            if speedup>1:improved_counts[str(mem)]+=1
            key=f'{cfg}/{layer or K}/bus{bus}/memory{mem}'
            store=best_fc if family=='fc' else best_reuse
            if key not in store or row['speedup']>store[key]['speedup']:
                store[key]=row
            if family=='fc':
                sk=f'{cfg}/{layer}/bus{bus}/memory{mem}/{schedule}'
                if sk not in best_same or row['cycles']<best_same[sk]['cycles']:best_same[sk]=row
            if family=='reuse':
                pk=f'{cfg}/K{K}/bus{bus}/memory{mem}/N{N}'
                if pk not in profile_best or row['speedup']>profile_best[pk]['speedup']:profile_best[pk]=row
                if speedup>1:
                    ck=f'{cfg}/K{K}/bus{bus}/ports{ports}/builders{builders}/g{g}/tile{tile}/{policy}/{schedule}/memory{mem}'
                    crossings[ck]=min(N,crossings.get(ck,N))

try:
    with gzip.open(OUT/'fc_sweep.jsonl.gz','wt',encoding='utf-8') as stream:
        x=_read('t10k-images-idx3-ubyte')[:1].astype(np.float32)/255
        for cfg in ('int4','int2'):
            with (ROOT/f'checkpoints/int_qat_{cfg}.pkl').open('rb') as f:model=pickle.load(f)
            trace=[];int_forward(model,x,trace=trace)
            for layer,A,B,bits in trace:
                if layer not in ('fc1','fc2'):continue
                bases={bus:{mode:baseline(A,B,bits,mode,bus) for mode in ('gemm_blk','gemm_hybrid')} for bus in BUS}
                for g in GROUPS:
                    actual=PackedLUTWeights(B,g,weight_bits=bits,activation_bits=bits).multiply(A)
                    np.testing.assert_array_equal(actual,(A@B).astype(np.int32));counts['arithmetic_cases']+=1
                scan('fc',cfg,A.shape[1],B.shape[1],bases,stream,layer)
                print('FC sweep complete:',cfg,layer,'records',counts['fc'],flush=True)
    with gzip.open(OUT/'reuse_sweep.jsonl.gz','wt',encoding='utf-8') as stream:
        for cfg in ('int4','int2'):
            bits=int(cfg[3:]);limit=1<<(bits-1)
            rng=np.random.default_rng(6053)
            for K in (120,400):
                for N in NS:
                    A=rng.integers(0,limit,(1,K),dtype=np.int64)
                    B=rng.integers(-limit,limit,(K,N),dtype=np.int64)
                    bases={bus:{mode:baseline(A,B,bits,mode,bus) for mode in ('gemm_blk','gemm_hybrid')} for bus in BUS}
                    for g in GROUPS:
                        np.testing.assert_array_equal(PackedLUTWeights(B,g,weight_bits=bits,activation_bits=bits).multiply(A),(A@B).astype(np.int32));counts['arithmetic_cases']+=1
                    scan('reuse',cfg,K,N,bases,stream)
                print('Reuse sweep complete:',cfg,K,'records',counts['reuse'],flush=True)
    summary=dict(counts=counts,feasible_counts=feasible_counts,improved_counts=improved_counts,
                 best_fc=best_fc,best_reuse=best_reuse,best_per_schedule=best_same,
                 sampled_crossings=crossings,profile_best=profile_best,
                 elapsed_seconds=time.perf_counter()-begin,status='complete')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharey=True)
    for i,cfg in enumerate(('int4','int2')):
        for j,bus in enumerate(BUS):
            ax=axes[i,j]
            for K in (120,400):
                for mem in (1024,65536):
                    rows=[profile_best.get(f'{cfg}/K{K}/bus{bus}/memory{mem}/N{N}') for N in NS]
                    valid=[r for r in rows if r]
                    ax.plot([r['N'] for r in valid],[r['speedup'] for r in valid],marker='.',label=f'K={K}, memory={mem} B')
            ax.axhline(1,color='black',linestyle='--');ax.set(title=f'{cfg}, bus={bus} B/cycle',xlabel='Output columns N',ylabel='Hybrid cycles / best modeled LUT cycles');ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUT/'best_reuse.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,cfg in zip(axes,('int4','int2')):
        labels=[];data=[];base=[]
        for layer in ('fc1','fc2'):
            for bus in BUS:
                key=f'{cfg}/{layer}/bus{bus}/memory65536'
                r=best_fc[key];labels.append(f'{layer}\nbus {bus}');data.append(r['cycles']);base.append(r['baseline']['gemm_hybrid'])
        ids=np.arange(len(labels));ax.bar(ids-.18,base,.36,label='Hybrid GEMM');ax.bar(ids+.18,data,.36,label='Best modeled LUT')
        ax.set_xticks(ids,labels);ax.set(title=cfg,ylabel='Matmul cycles');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'best_fc.png',dpi=160);plt.close(fig)
    print('Complete:',json.dumps(counts),'seconds',summary['elapsed_seconds'],flush=True)
except BaseException as error:
    (OUT/'failure.json').write_text(json.dumps(dict(type=type(error).__name__,message=str(error),counts=counts),indent=2),encoding='utf-8')
    raise
