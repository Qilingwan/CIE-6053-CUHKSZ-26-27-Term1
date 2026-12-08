"""Train LeNet-5 (FP32) and run quantization-aware fine-tuning, in pure numpy.

Runs are resumable: each invocation trains until --budget seconds are used,
saves a checkpoint, and continues where it stopped next time.

  python train.py fp32 --epochs 4
  python train.py qat --cfg int4 --epochs 2
  python train.py fp32 --epochs 4 --dataset fashion   # outputs under checkpoints/fashion/
  python train.py fp32 --epochs 15 --dataset cifar10 --halve-every 5 --flip --budget 150
"""
import argparse, os, pickle, time, json
import numpy as np
from lenet.data import load_mnist, artifact_dirs, DATASETS
from lenet.model import init_params, forward, backward, softmax_ce, Adam, accuracy
from lenet.quant import CONFIGS, calibrate, weight_scales

def run(mode, cfg, epochs, lr, budget, bs=64, seed=0, dataset='mnist', halve_every=1, flip=False):
    OUT = artifact_dirs(dataset)[0]
    os.makedirs(OUT, exist_ok=True)
    tag = 'fp32' if mode == 'fp32' else f'qat_{cfg}'
    ck = os.path.join(OUT, tag + '.pkl')
    xtr, ytr, xte, yte = load_mnist(dataset)
    xcal = xtr[:2000]
    if os.path.exists(ck):
        S = pickle.load(open(ck, 'rb'))
        if S['done']:
            print(tag, 'already done', S['log'][-1]); return S
    else:
        if mode == 'fp32':
            P = init_params(seed, xtr.shape[1:])
        else:
            P = pickle.load(open(os.path.join(OUT, 'fp32.pkl'), 'rb'))['P']
            P = {k: v.copy() for k, v in P.items()}
        S = dict(P=P, opt=None, epoch=0, step=0, done=False, log=[], Q=None)
        if mode == 'qat':
            S['Q'] = calibrate(P, xcal, CONFIGS[cfg])
    P = S['P']
    opt = Adam(P, lr)
    if S['opt']:
        opt.t, opt.m, opt.v = S['opt']['t'], S['opt']['m'], S['opt']['v']
    Q = S['Q']
    t0 = time.time()
    nsteps = len(xtr) // bs
    while S['epoch'] < epochs and time.time() - t0 < budget:
        perm = np.random.default_rng(seed + S['epoch']).permutation(len(xtr))
        # step decay: halve the learning rate every `halve_every` epochs
        opt.lr = lr * (0.5 ** (S['epoch'] // halve_every))
        while S['step'] < nsteps and time.time() - t0 < budget:
            idx = perm[S['step'] * bs:(S['step'] + 1) * bs]
            xb = xtr[idx]
            if flip:  # random horizontal flip (data augmentation), seeded by epoch and step
                m = np.random.default_rng((seed, S['epoch'], S['step'])).random(len(idx)) < 0.5
                xb = np.where(m[:, None, None, None], xb[..., ::-1], xb)
            if Q is not None:
                Q['wscale'] = weight_scales(P, Q['bits'])
            logits, cache, _ = forward(P, xb, Q, train=True)
            loss, d = softmax_ce(logits, ytr[idx])
            opt.step(P, backward(P, cache, d, Q))
            S['step'] += 1
        if S['step'] >= nsteps:
            if Q is not None:  # re-calibrate activation ranges after each epoch
                Q2 = calibrate(P, xcal, Q['bits'])
                Q['ascale'], Q['wscale'] = Q2['ascale'], Q2['wscale']
            acc = accuracy(P, xte, yte, Q)
            S['log'].append(dict(epoch=S['epoch'] + 1, test_acc=float(acc), loss=float(loss)))
            print(tag, S['log'][-1], flush=True)
            S['epoch'] += 1
            S['step'] = 0
    S['opt'] = opt.state()
    S['done'] = S['epoch'] >= epochs
    pickle.dump(S, open(ck, 'wb'))
    print(f"{tag}: epoch {S['epoch']}/{epochs} step {S['step']}/{nsteps} done={S['done']} "
          f"({time.time() - t0:.0f}s)")
    return S


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['fp32', 'qat'])
    ap.add_argument('--cfg', default='int8', choices=list(CONFIGS))
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--budget', type=float, default=1e9, help='seconds per invocation')
    ap.add_argument('--dataset', default='mnist', choices=list(DATASETS))
    ap.add_argument('--halve-every', type=int, default=1, help='epochs per learning-rate halving')
    ap.add_argument('--flip', action='store_true', help='random horizontal flips during training')
    a = ap.parse_args()
    lr = a.lr or (1e-3 if a.mode == 'fp32' else 2e-4)
    run(a.mode, a.cfg, a.epochs, lr, a.budget, dataset=a.dataset,
        halve_every=a.halve_every, flip=a.flip)
