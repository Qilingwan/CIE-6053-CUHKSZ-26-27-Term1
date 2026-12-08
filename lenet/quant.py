"""Quantization configs, calibration (PTQ) and integer export / integer-only inference.

Activations (always >= 0: image or ReLU output) use the range [0, 2^(b-1)-1],
weights use the symmetric range [-(2^(b-1)-1), 2^(b-1)-1]; both are signed b-bit
integers, which is what the GEMM / DOT hardware consumes.
Following common practice the first and last layers stay at 8 bit in the
low-bit (INT4 / INT2) configurations.
"""
import numpy as np
from .model import lenet5, NAMES, forward, best_scale, qmax, im2col, maxpool

CONFIGS = {
    'int16': {n: 16 for n in NAMES},
    'int8': {n: 8 for n in NAMES},
    'int4': dict(conv1=8, conv2=4, fc1=4, fc2=4, fc3=8),
    'int2': dict(conv1=8, conv2=2, fc1=2, fc2=2, fc3=8),
}


def weight_scales(P, bits):
    return {n: best_scale(P[n + '.w'], bits[n], False) for n in NAMES}


def calibrate(P, xcal, bits, rounds=2):
    """Sequential-ish calibration: first on the float model, then re-run with the
    quantized model so later layers see quantized upstream activations."""
    Q = dict(bits=bits, wscale=weight_scales(P, bits), ascale=None, in_shape=tuple(xcal.shape[1:]))
    _, _, ins = forward(P, xcal)
    Q['ascale'] = {n: best_scale(ins[n], bits[n], True) for n in NAMES}
    for _ in range(rounds - 1):
        _, _, ins = forward(P, xcal, Q)
        Q['ascale'] = {n: best_scale(ins[n], bits[n], True) for n in NAMES}
    return Q


# ------------------------------------------------------------------ integer model
def export_int(P, Q):
    """Integer weights (B matrices, K x N) + scales for every layer."""
    E = []
    # QAT checkpoints made before in_shape was recorded are all MNIST (1x28x28).
    for name, t, cin, cout, k, pad in lenet5(Q.get('in_shape', (1, 28, 28))):
        b = Q['bits'][name]
        sw, sa = Q['wscale'][name], Q['ascale'][name]
        wq = np.clip(np.round(P[name + '.w'] / sw), -qmax(b), qmax(b)).astype(np.int64)
        E.append(dict(name=name, type=t, k=k, pad=pad, cout=cout, bits=b,
                      sw=sw, sa=sa, B=wq.T.copy(), bias=P[name + '.b'].astype(np.float64)))
    return E


def quant_act(y, s, bits):
    return np.clip(np.round(y / s), 0, qmax(bits)).astype(np.int64)


def layer_A(e, a_q):
    """Build the A matrix (M x K) for a layer from its integer input."""
    if e['type'] == 'conv':
        cols, Ho, Wo = im2col(a_q, e['k'], e['pad'])
        return np.ascontiguousarray(cols), (Ho, Wo)
    return a_q.reshape(a_q.shape[0], -1), None


def post(e, acc, shp, nb, last):
    """Host-side requantization: int32 accumulator -> float -> bias/ReLU/pool."""
    y = acc.astype(np.float64) * (e['sw'] * e['sa']) + e['bias']
    if e['type'] == 'conv':
        Ho, Wo = shp
        y = y.reshape(nb, Ho, Wo, e['cout']).transpose(0, 3, 1, 2)
    if not last:
        y = np.maximum(y, 0)
        if e['type'] == 'conv':
            y, _ = maxpool(y)
    return y


def int_forward(E, x, matmul=None, trace=None):
    """Integer-only inference. matmul(A, B, bits, name) -> int acc; default numpy.
    trace (list) collects (name, A, B, bits) for every layer."""
    y = x.astype(np.float64)
    for i, e in enumerate(E):
        a_q = quant_act(y, e['sa'], e['bits'])
        A, shp = layer_A(e, a_q)
        if trace is not None:
            trace.append((e['name'], A, e['B'], e['bits']))
        acc = A @ e['B'] if matmul is None else matmul(A, e['B'], e['bits'], e['name'])
        y = post(e, acc, shp, x.shape[0], i == len(E) - 1)
    return y


def int_accuracy(E, x, y, bs=500):
    c = 0
    for i in range(0, len(x), bs):
        c += (int_forward(E, x[i:i + bs]).argmax(1) == y[i:i + bs]).sum()
    return c / len(x)
