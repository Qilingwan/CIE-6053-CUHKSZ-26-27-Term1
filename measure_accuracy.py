"""Evaluate existing checkpoints and bind accuracy.json to model/data versions.

No training, calibration, weight export, or simulator execution. Includes the
INT16 accumulator-wrap accuracy formerly computed implicitly by analyze.py.
"""
import pickle
from pathlib import Path
import numpy as np
from lenet.data import _read
from lenet.model import accuracy
from lenet.quant import int_accuracy, int_forward
from run_sim import save_results
from result_checks import accuracy_metadata, values_digest

ROOT = Path(__file__).resolve().parent


def main():
    metadata = accuracy_metadata()
    x = _read('t10k-images-idx3-ubyte').astype(np.float32) / 255
    y = _read('t10k-labels-idx1-ubyte')
    if len(x) != 10000 or len(y) != 10000:
        raise ValueError('Expected the complete MNIST test set')
    with (ROOT/'checkpoints/fp32.pkl').open('rb') as file:
        params = pickle.load(file)['P']
    results = {'fp32': float(accuracy(params, x, y))}
    print('fp32', results['fp32'], flush=True)
    for path in sorted((ROOT/'checkpoints').glob('int_*.pkl')):
        with path.open('rb') as file:
            model = pickle.load(file)
        key = path.stem[len('int_'):]
        results[key] = float(int_accuracy(model, x, y))
        print(key, results[key], flush=True)
        if key == 'ptq_int16':
            def wrap(A, B, bits, name):
                return (A @ B).astype(np.int32).astype(np.int64)
            correct = sum(int((int_forward(model, x[i:i+500], wrap).argmax(1) == y[i:i+500]).sum())
                          for i in range(0, len(x), 500))
            results['ptq_int16_acc32'] = correct/len(x)
            print('ptq_int16_acc32', results['ptq_int16_acc32'], flush=True)
    if metadata != accuracy_metadata():
        raise RuntimeError('Accuracy inputs changed during evaluation; results were not saved')
    save_results(str(ROOT/'results/accuracy.json'), results)
    save_results(str(ROOT/'results/accuracy_manifest.json'),
                 dict(schema_version=1, metadata=metadata, values_sha256=values_digest(results)))


if __name__ == '__main__':
    main()
