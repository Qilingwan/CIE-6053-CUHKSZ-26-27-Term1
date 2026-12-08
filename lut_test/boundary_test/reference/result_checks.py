"""Read-only provenance and consistency checks before publishing reports.

These checks load test inputs and hash files; they never run model inference.
The simulator source signature deliberately remains compatible with existing
validated runs because no numerical or timing implementation changed here.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from lenet.data import _read
from run_sim import CFGS, MODES, cache_signature, source_signature

ROOT = Path(__file__).resolve().parent
LAYERS = ('conv1', 'conv2', 'fc1', 'fc2', 'fc3')
BUSES = (4, 8, 16)
SWEEP_MODES = ('gemm_blk', 'gemm_hybrid')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_path(cfg):
    for method in ('qat', 'ptq'):
        path = ROOT / 'checkpoints' / f'int_{method}_{cfg}.pkl'
        if path.exists():
            return method, path
    raise RuntimeError(f'Missing checkpoint for {cfg}')


def dataset_hashes():
    return {f't10k-{part}-idx{idx}-ubyte.gz': sha256(
                ROOT/'data/mnist'/f't10k-{part}-idx{idx}-ubyte.gz')
            for part, idx in (('images', 3), ('labels', 1))}


def sweep_metadata():
    return dict(source_signature=source_signature(),
                runner_sha256=sha256(ROOT/'design_sweep.py'),
                models={cfg: dict(method=model_path(cfg)[0],
                                 sha256=sha256(model_path(cfg)[1])) for cfg in CFGS[1:]},
                dataset_sha256=dataset_hashes(), image=0,
                buses=list(BUSES), modes=list(SWEEP_MODES))


def accuracy_metadata():
    models = [ROOT/'checkpoints/fp32.pkl', *sorted((ROOT/'checkpoints').glob('int_*.pkl'))]
    sources = [ROOT/'measure_accuracy.py', *sorted((ROOT/'lenet').glob('*.py'))]
    return dict(models={p.name: sha256(p) for p in models},
                sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                dataset_sha256=dataset_hashes(), numpy=np.__version__, images=10000)


def values_digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sweep_key(cfg, mode, bus):
    return f'{cfg}/bus{bus}' if mode == 'gemm_blk' else f'{cfg}/{mode}/bus{bus}'


def read_json(name):
    with (ROOT/'results'/name).open(encoding='utf-8') as file:
        return json.load(file)


def validate_report_inputs():
    """Return report inputs only when every prerequisite is current and complete."""
    acc, sim = read_json('accuracy.json'), read_json('sim.json')
    sweep, validation = read_json('design_sweep.json'), read_json('hybrid_validation.json')
    source = source_signature()
    require(set(sim) == {f'{c}/{m}' for c in CFGS for m in MODES},
            'Incomplete simulator results; rerun run_sim.py')
    require(all(e.get('source_signature') == source for e in sim.values()),
            'Simulator sources changed; rerun run_sim.py')
    require(validation.get('source_signature') == source,
            'Full-set validation sources changed; rerun tests/validate_hybrid.py')
    require(validation.get('validation_sha256') == sha256(ROOT/'tests/validate_hybrid.py'),
            'Validation script changed; rerun tests/validate_hybrid.py')
    require(validation.get('dataset_sha256') == dataset_hashes(),
            'Validation dataset changed; rerun tests/validate_hybrid.py')
    require(set(validation.get('configs', {})) == {'int4', 'int2'},
            'Missing full-set validation configurations')
    for cfg, v in validation['configs'].items():
        require(v.get('model_sha256') == sha256(model_path(cfg)[1]),
                f'{cfg} validation checkpoint changed; rerun tests/validate_hybrid.py')
        require(v.get('images') == 10000 and v.get('exact_logits') is True
                and v.get('integer_outputs_checked') == 2040000,
                f'{cfg} validation is not a complete successful MNIST test-set run')
        require(0 <= v['correct'] <= v['images'] and v['accuracy'] == v['correct']/v['images'],
                f'{cfg} validation accuracy/count mismatch')
        method, _ = model_path(cfg)
        require(acc.get(f'{method}_{cfg}') == v['accuracy'],
                f'{cfg} accuracy.json disagrees with full-set validation')
    accuracy_manifest = read_json('accuracy_manifest.json')
    require(accuracy_manifest.get('schema_version') == 1
            and accuracy_manifest.get('metadata') == accuracy_metadata()
            and accuracy_manifest.get('values_sha256') == values_digest(acc),
            'Accuracy provenance missing or stale; rerun measure_accuracy.py')

    # Uses the same data reader and normalization as load_mnist, without reading
    # training data or calling inference. Recompute the runner's full cache key.
    x = _read('t10k-images-idx3-ubyte').astype(np.float32) / 255
    y = _read('t10k-labels-idx1-ubyte')
    require(len({e['image'] for e in sim.values()}) == 1, 'Mixed simulator input images')
    for cfg in CFGS:
        method, _ = model_path(cfg)
        index = sim[f'{cfg}/{MODES[0]}']['image']
        require(type(index) is int and 0 <= index < len(x), 'Invalid simulator input index')
        expected = cache_signature(cfg, method, x[index:index+1], index, int(y[index]))
        for mode in MODES:
            entry = sim[f'{cfg}/{mode}']
            require(entry.get('signature') == expected and entry.get('model') == method
                    and entry.get('label') == int(y[index])
                    and entry.get('cfg') == cfg and entry.get('mode') == mode,
                    f'{cfg}/{mode} cache identity mismatch; rerun run_sim.py')
            require(set(entry['layers']) == set(LAYERS)
                    and all(l.get('exact') is True for l in entry['layers'].values()),
                    f'{cfg}/{mode} missing or failed layer checks')
            require(cfg == 'int16' or entry.get('matches_reference') is True,
                    f'{cfg}/{mode} failed reference check')

    require(sweep.get('schema_version') == 1 and sweep.get('metadata') == sweep_metadata(),
            'Sweep provenance missing or stale; rerun design_sweep.py')
    values = sweep['results']
    require(sweep.get('values_sha256') == values_digest(values),
            'Sweep values changed; rerun design_sweep.py')
    require(set(values) == {sweep_key(c,m,b) for c in CFGS[1:] for m in SWEEP_MODES for b in BUSES},
            'Incomplete sweep results; rerun design_sweep.py')
    require(all(type(v) is int and v > 0 for v in values.values()), 'Invalid sweep cycle counts')
    # Timing is data-independent in these kernels; the same shapes/widths at
    # bus=4 must agree even if run_sim was requested with a different test image.
    for cfg in CFGS[1:]:
        for mode in SWEEP_MODES:
            total = sum(l['cycles'] for l in sim[f'{cfg}/{mode}']['layers'].values())
            require(values[sweep_key(cfg,mode,4)] == total,
                    f'{cfg}/{mode}: sweep bus4 and simulator cycles disagree')
    for cfg, v in validation['configs'].items():
        require(v['layer_cycles'] == {n: [sim[f'{cfg}/gemm_hybrid']['layers'][n]['cycles']]
                                     for n in ('fc1', 'fc2')},
                f'{cfg} full-set FC timing disagrees with simulator')
    # Reporting must not silently launch the legacy INT16 accuracy experiment.
    require('ptq_int16_acc32' in acc, 'Missing INT16 accuracy; run measure_accuracy.py before reporting')
    return acc, sim, values, validation
