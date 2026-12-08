import gzip, os
import numpy as np

PROJECT = os.path.join(os.path.dirname(__file__), '..')
# Value: data folder, sub-folder for checkpoints/results ('' = project root), file format.
# 'idx': MNIST idx files (28x28 grey).  'cifar': CIFAR-10 binary batches (3x32x32 colour),
# each gzip-compressed as data/cifar10/<batch>.bin.gz (see data/cifar10/SHA256SUMS).
DATASETS = {'mnist': ('mnist', '', 'idx'), 'fashion': ('fashion', 'fashion', 'idx'),
            'cifar10': ('cifar10', 'cifar10', 'cifar')}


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


def _read_cifar(names, dataset):
    """CIFAR-10 binary records: 1 label byte + 3072 image bytes (3x32x32, CHW)."""
    folder = os.path.join(PROJECT, 'data', DATASETS[dataset][0])
    rec = []
    for n in names:
        with gzip.open(os.path.join(folder, n + '.gz'), 'rb') as f:
            rec.append(np.frombuffer(f.read(), np.uint8).reshape(-1, 3073))
    rec = np.concatenate(rec)
    return rec[:, 1:].reshape(-1, 3, 32, 32), rec[:, 0].astype(np.int64)


def load_mnist(dataset='mnist'):
    """Images as float32 in [0,1], shape (N,C,H,W). dataset: a key of DATASETS."""
    if DATASETS[dataset][2] == 'cifar':
        xtr, ytr = _read_cifar([f'data_batch_{i}.bin' for i in range(1, 6)], dataset)
        xte, yte = _read_cifar(['test_batch.bin'], dataset)
    else:
        xtr = _read('train-images-idx3-ubyte', dataset)
        ytr = _read('train-labels-idx1-ubyte', dataset)
        xte = _read('t10k-images-idx3-ubyte', dataset)
        yte = _read('t10k-labels-idx1-ubyte', dataset)
    return xtr.astype(np.float32) / 255, ytr, xte.astype(np.float32) / 255, yte
