"""All MNIST layer outputs, all LUT groups, both checkpoints; batched arithmetic.

Each candidate equals the exact reference on every actual layer input, which
also establishes equivalence for individual/combined substitutions. Final
logits are independently checked using g=4 at all three candidate layers.
"""
from pathlib import Path
import sys,json,pickle,time,hashlib
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
import numpy as np
from lenet.data import _read
from lenet.quant import int_forward
from demos.lut_feasibility import PackedLUTWeights

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.perf_counter()
x=_read('t10k-images-idx3-ubyte').astype(np.float32)/255
y=_read('t10k-labels-idx1-ubyte')
report=dict(schema_version=1,images=len(y),batch_size=64,numpy=np.__version__,
            source_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in ('demos','lenet','rvsim') for p in sorted((ROOT/folder).glob('*.py'))},
            script_sha256=sha(Path(__file__)),dataset_sha256={p.name:sha(p) for p in sorted((ROOT/'data/mnist').glob('t10k*.gz'))},
            configs={},scope='Exact batched LUT numerical validation, not cycle measurement; all candidate groups on identical actual layer inputs')
for cfg in ('int4','int2'):
    path=ROOT/f'checkpoints/int_qat_{cfg}.pkl'
    with path.open('rb') as f:model=pickle.load(f)
    packed={(e['name'],g):PackedLUTWeights(e['B'],g,weight_bits=e['bits'],activation_bits=e['bits']) for e in model if e['name'] in ('conv2','fc1','fc2') for g in (2,4,8)}
    counts={f'{name}/g{g}':0 for name,g in packed}
    correct=0
    t=time.perf_counter()
    for offset in range(0,len(y),64):
        end=min(offset+64,len(y));batch=x[offset:end]
        reference=int_forward(model,batch)
        def mm(A,B,bits,name):
            ref=A@B
            if name not in ('conv2','fc1','fc2'):return ref
            selected=None
            for g in (2,4,8):
                actual=packed[name,g].multiply(A)
                np.testing.assert_array_equal(actual.astype(np.int64),ref)
                counts[f'{name}/g{g}']+=actual.size
                if g==4:selected=actual.astype(np.int64)
            return selected
        actual=int_forward(model,batch,matmul=mm)
        np.testing.assert_array_equal(actual,reference)
        correct+=int((actual.argmax(1)==y[offset:end]).sum())
        if offset%2048==0:print(cfg,end,'/',len(y),flush=True)
    report['configs'][cfg]=dict(model_sha256=sha(path),images=len(y),correct=correct,accuracy=correct/len(y),
                                exact_logits=True,checked_integer_outputs=counts,elapsed_seconds=time.perf_counter()-t)
report['elapsed_seconds']=time.perf_counter()-start
out=ROOT/'results/lut_experiments/all_groups_10000.json'
tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(out)
print('All groups full-set PASS',report['elapsed_seconds'],flush=True)
