"""Dense verification for each selected profile, not a global monotone threshold."""
from pathlib import Path
import sys,json,hashlib,time
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
import numpy as np
from demos.lut_feasibility import LUTConfig,lut_cost
from demos.run_lut_experiments import baseline
summary=json.loads((ROOT/'results/lut_experiments/full_sensitivity/summary.json').read_text())
begin=time.perf_counter();records=[];cases=0
for cfg in ('int4','int2'):
 for K in (120,400):
  for bus in (4,8,16):
   candidates=[v for k,v in summary['profile_best'].items() if k.startswith(f'{cfg}/K{K}/bus{bus}/memory65536/') and v['speedup']>1]
   if not candidates:continue
   selected=min(candidates,key=lambda v:v['N']);bits=int(cfg[3:]);schedule=selected['schedule']
   c=LUTConfig(group=selected['group'],bus_bytes=bus,lookup_ports=selected['ports'],accumulator_lanes=selected['ports'],builder_lanes=selected['builders'],weight_bits=bits,activation_bits=bits,output_tile=selected['tile'],table_policy=selected['policy'],overlap=schedule!='serial',build_overlap=schedule=='build_overlap',table_buffers=2 if schedule=='build_overlap' else 1,scheduled=True)
   rng=np.random.default_rng(6053);limit=1<<(bits-1);rows=[]
   for N in range(1,selected['N']+1):
    A=rng.integers(0,limit,(1,K),dtype=np.int64);B=rng.integers(-limit,limit,(K,N),dtype=np.int64)
    cy=baseline(A,B,bits,'gemm_hybrid',bus);cost=lut_cost(1,K,N,c)
    rows.append(dict(N=N,lut_cycles=cost['cycles'],baseline_cycles=cy,speedup=cy/cost['cycles'],capacity=cost['local_state_bytes']))
    cases+=1
   faster=[r['N'] for r in rows if r['speedup']>1]
   minimum=min(faster) if faster else None
   records.append(dict(cfg=cfg,K=K,bus=bus,selected_profile=selected,range=[1,selected['N']],first_faster_for_this_profile=minimum,all_rows=rows,
                       monotonic_after_first=all(r['speedup']>1 for r in rows if minimum is not None and r['N']>=minimum)))
   print(cfg,K,bus,'first faster for fixed selected profile',minimum,flush=True)
out=ROOT/'results/lut_experiments/full_sensitivity/refined_crossings.json'
out.write_text(json.dumps(dict(records=records,baseline_cases=cases,elapsed_seconds=time.perf_counter()-begin,
 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 interpretation='First winning integer N only for each fixed selected profile within the tested interval; does not prove global or monotonic break-even'),indent=2),encoding='utf-8')
