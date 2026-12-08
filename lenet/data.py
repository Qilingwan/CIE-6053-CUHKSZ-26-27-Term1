import gzip, os
import numpy as np

PROJECT = os.path.join(os.path.dirname(__file__), '..')
# Both datasets use the MNIST idx format (28x28 grey, 10 classes).
# Value: data folder, and the sub-folder for checkpoints/results ('' = project root).
DATASETS = {'mnist': ('mnist', ''), 'fashion': ('fashion', 'fashion')}


def artifact_dirs(dataset='mnist'):
    """(checkpoints dir, results dir) for a dataset; MNIST keeps the original paths."""
    sub = DATASETS[dataset][1]
    return (os.path.join(PROJECT, 'checkpoints', sub), os.path.join(PROJECT, 'results', sub))


def _read(name, dataset='mnist'):
    folder = os.path.join(PROJECT, 'data', DATASETS[dataset][0])
    with gzip.open(os.path.join(folder, name + '.gz'), 'rb') as f:
        buf = f.read()
    if 'images' in name:
        return np.frombuffer(buf, np.uint8, offset=16).reshape(-1, 1, 28, 28)
    return np.frombuffer(buf, np.uint8, offset=8).astype(np.int64)


def load_mnist(dataset='mnist'):
    """Images as float32 in [0,1], shape (N,1,28,28). dataset: a key of DATASETS."""
    xtr = _read('train-images-idx3-ubyte', dataset).astype(np.float32) / 255
    ytr = _read('train-labels-idx1-ubyte', dataset)
    xte = _read('t10k-images-idx3-ubyte', dataset).astype(np.float32) / 255
    yte = _read('t10k-labels-idx1-ubyte', dataset)
    return xtr, ytr, xte, yte
