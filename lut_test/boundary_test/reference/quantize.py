"""Post-training quantization (PTQ) + integer export for every config.
Also exports QAT models if their checkpoints exist.

Outputs checkpoints/int_<method>_<cfg>.pkl and results/accuracy.json
"""
import os, pickle, json
import numpy as np
from lenet.data import load_mnist
from lenet.model import accuracy
from lenet.quant import CONFIGS, calibrate, export_int, int_accuracy

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, 'checkpoints'); RES = os.path.join(HERE, 'results')

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    xtr, ytr, xte, yte = load_mnist()
    P = pickle.load(open(os.path.join(CK, 'fp32.pkl'), 'rb'))['P']
    path = os.path.join(RES, 'accuracy.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    R['fp32'] = float(accuracy(P, xte, yte))
    print('fp32', R['fp32'])
    for cfg, bits in CONFIGS.items():
        for method in ('ptq', 'qat'):
            if method == 'ptq':
                Pm, Q = P, calibrate(P, xtr[:2000], bits)
            else:
                f = os.path.join(CK, f'qat_{cfg}.pkl')
                if not os.path.exists(f):
                    continue
                S = pickle.load(open(f, 'rb'))
                if not S['done']:
                    continue
                Pm, Q = S['P'], S['Q']
            E = export_int(Pm, Q)
            acc = float(int_accuracy(E, xte, yte))
            pickle.dump(E, open(os.path.join(CK, f'int_{method}_{cfg}.pkl'), 'wb'))
            R[f'{method}_{cfg}'] = acc
            print(f'{method} {cfg:6s} bits={bits} integer-only test acc = {acc:.4f}', flush=True)
    json.dump(R, open(path, 'w'), indent=1)
