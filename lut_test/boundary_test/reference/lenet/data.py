import gzip, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data', 'mnist')


def _read(name):
    with gzip.open(os.path.join(ROOT, name + '.gz'), 'rb') as f:
        buf = f.read()
    if 'images' in name:
        return np.frombuffer(buf, np.uint8, offset=16).reshape(-1, 1, 28, 28)
    return np.frombuffer(buf, np.uint8, offset=8).astype(np.int64)


def load_mnist():
    """Images as float32 in [0,1], shape (N,1,28,28)."""
    xtr = _read('train-images-idx3-ubyte').astype(np.float32) / 255
    ytr = _read('train-labels-idx1-ubyte')
    xte = _read('t10k-images-idx3-ubyte').astype(np.float32) / 255
    yte = _read('t10k-labels-idx1-ubyte')
    return xtr, ytr, xte, yte
