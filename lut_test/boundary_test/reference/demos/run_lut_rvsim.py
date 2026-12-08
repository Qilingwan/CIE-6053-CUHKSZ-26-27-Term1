"""Fixed candidate LUT instruction validation: FC1/FC2 only, batch 1.

python -B -m demos.run_lut_rvsim --images 10000 --e2e-images 10
All FC calls execute actual RV32 machine code. Other layers use NumPy in the
full-set check and execute hybrid GEMM for the independent e2e sample.
"""
import argparse
import json
import hashlib
import pickle
import time
import platform
from pathlib import Path
import numpy as np
from lenet.data import _read
from lenet.quant import int_forward
from rvsim.kernels import run_matmul,lut_asm
from rvsim.assembler import assemble
from rvsim.lut import DESCRIPTOR_ADDR,PROFILES
from demos.lut_feasibility import LUTConfig,lut_cost
from demos.run_lut_experiments import selected_images

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    start=time.perf_counter()
    x=_read('t10k-images-idx3-ubyte').astype(np.float32)/255
    y=_read('t10k-labels-idx1-ubyte')
    if not 1<=args.images<=len(y) or not 1<=args.e2e_images<=len(y):raise ValueError('Invalid image count')
    code,_=assemble(lut_asm(DESCRIPTOR_ADDR))
    report=dict(schema_version=1,python=platform.python_version(),numpy=np.__version__,bus_bytes=4,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in ('rvsim','lenet','demos') for p in sorted((ROOT/folder).glob('*.py'))},
        dataset_sha256={p.name:sha(p) for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
        assembly=lut_asm(DESCRIPTOR_ADDR),machine_code_hex=code.hex(),
        scope='Actual RV32 LUT instruction on FC1/FC2; task-scheduled abstract hardware timing, not RTL or equal-area',
        configs={})
    indices=selected_images(y,args.e2e_images)
    for cfg in ('int4','int2'):
        begin=time.perf_counter();path=ROOT/f'checkpoints/int_qat_{cfg}.pkl'
        with path.open('rb') as f:model=pickle.load(f)
        trace=[];int_forward(model,x[:1],trace=trace)
        layers={};baseline_total=candidate_total=0
        for name,A,B,bits in trace:
            expected=A@B
            ref,st=run_matmul(A,B,'gemm_hybrid',bits)
            np.testing.assert_array_equal(ref,expected.astype(np.int32))
            baseline_total+=st.cycles
            if name in ('fc1','fc2'):
                actual,sim=run_matmul(A,B,'lut',bits)
                np.testing.assert_array_equal(actual,expected.astype(np.int32))
                p=PROFILES[bits]
                predicted=lut_cost(1,A.shape[1],B.shape[1],LUTConfig(group=p['group'],builder_lanes=p['builders'],
                    lookup_ports=16,accumulator_lanes=16,weight_bits=bits,activation_bits=bits,
                    scheduled=True,overlap=True,build_overlap=True,table_buffers=2,output_tile=128))
                assert sim.lut['core_cycles']==predicted['cycles']
                details=dict(sim.lut);details.pop('events')
                layers[name]=dict(shape=[*A.shape,B.shape[1]],baseline=st.as_dict(),simulated=sim.as_dict(),device=details,
                                  analyzed_core_cycles=predicted['cycles'],sample_events=sim.lut['events'])
                candidate_total+=sim.cycles
            else:candidate_total+=st.cycles
        cycles={n:set() for n in ('fc1','fc2')};checked=correct=0
        for offset in range(0,args.images,64):
            batch=x[offset:min(args.images,offset+64)]
            expected=int_forward(model,batch)
            def mm(A,B,bits,name):
                nonlocal checked
                reference=A@B
                if name not in ('fc1','fc2'):return reference
                rows=[]
                for row in A:
                    actual,stats=run_matmul(row[None,:],B,'lut',bits)
                    rows.append(actual)
                    cycles[name].add(stats.cycles)
                value=np.concatenate(rows).astype(np.int64)
                np.testing.assert_array_equal(value,reference)
                checked+=value.size
                return value
            logits=int_forward(model,batch,matmul=mm)
            np.testing.assert_array_equal(logits,expected)
            correct+=int((logits.argmax(1)==y[offset:offset+len(batch)]).sum())
            if offset%1024==0:print(cfg,offset+len(batch),'/',args.images,'machine-code FC exact',flush=True)
        e2e=[]
        for index in indices:
            expected=int_forward(model,x[index:index+1])
            def all_sim(A,B,bits,name):
                actual,_=run_matmul(A,B,'lut' if name in ('fc1','fc2') else 'gemm_hybrid',bits)
                np.testing.assert_array_equal(actual.astype(np.int64),A@B)
                return actual.astype(np.int64)
            actual=int_forward(model,x[index:index+1],matmul=all_sim)
            np.testing.assert_array_equal(actual,expected)
            e2e.append(dict(image=index,label=int(y[index]),prediction=int(actual.argmax()),exact_logits=True))
        assert all(cycles[n]=={layers[n]['simulated']['cycles']} for n in cycles)
        report['configs'][cfg]=dict(images=args.images,full_test_set=args.images==len(y),correct=correct,accuracy=correct/args.images,
            exact_logits=True,integer_outputs_checked=checked,model_sha256=sha(path),layers=layers,
            layer_cycle_values={n:sorted(v) for n,v in cycles.items()},e2e=e2e,
            baseline_matmul_cycles=baseline_total,lut_matmul_cycles=candidate_total,
            cycle_reduction=1-candidate_total/baseline_total,elapsed_seconds=time.perf_counter()-begin)
        print(cfg,'complete',correct,'/',args.images,'total cycles',candidate_total,'vs',baseline_total,flush=True)
    report['elapsed_seconds']=time.perf_counter()-start
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(args.output)
    print('Saved',args.output,'seconds',report['elapsed_seconds'],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=int,default=100)
    p.add_argument('--e2e-images',type=int,default=10)
    p.add_argument('--output',type=Path,default=ROOT/'results/lut_rvsim/validation.json')
    run(p.parse_args())
