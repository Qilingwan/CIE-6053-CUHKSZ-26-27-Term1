"""NumPy reference for the fused requantizing write-back (GEMM_QSET / GEMM_WBQ).

The original pipeline turns each int32 accumulator into float, adds the bias,
applies ReLU (and max-pool) and quantizes for the next layer on the host:
    q_next = clip(round((acc * sw * sa + bias) / s_next), 0, qmax_next)
The fused pipeline does the same with integers only, as the accelerator does:
    q = clip((((acc << F) + bias_q) * M0 + 2^(s-1)) >> s, 0, qmax_next),  s = shift + F
with bias_q = round(bias / (sw * sa) * 2^F), F = BIAS_FRAC_BITS, and
M0 * 2^-shift ~= sw * sa / s_next (M0 normalised to 31 bits). The F fractional
bias bits matter when the accumulator unit sw*sa is coarse (INT2/INT4 weights
and activations) but the next layer is 8-bit: rounding the bias to whole
accumulator units then shifts up to 2.3 output steps (INT2 fc2 -> fc3). Rounding and clamping are monotone, so quantizing
before the 2x2 max-pool gives the same result as pooling first; the host
therefore only max-pools 8-bit values and builds im2col.

This module is independent of the simulator: it is the oracle that the
GEMM_WBQ machine-code results are compared against bit for bit.
"""
import math
import numpy as np
from lenet.quant import qmax, quant_act, layer_A, post
from rvsim.accel import BIAS_FRAC_BITS


def fixed_point(r):
    """M0, shift with M0 in [2^30, 2^31) and M0 * 2^-shift ~= r (r > 0)."""
    e = math.floor(math.log2(r))
    m0 = round(r * 2.0 ** (30 - e))
    if m0 == 1 << 31:
        m0, e = m0 // 2, e + 1
    shift = 30 - e
    if not 0 < shift < 63:
        raise ValueError(f'Multiplier {r} out of the supported range')
    return m0, shift


def export_fused(E):
    """Per-layer GEMM_QSET parameters for every layer except the last."""
    F = []
    for e, nxt in zip(E[:-1], E[1:]):
        s = e['sw'] * e['sa']
        m0, shift = fixed_point(s / nxt['sa'])
        F.append(dict(m0=m0, shift=shift, qmax=qmax(nxt['bits']),
                      bias=np.round(e['bias'] / s * 2 ** BIAS_FRAC_BITS).astype(np.int64)))
    return F


def requantize(acc, rq):
    """Integer requantization of an (M, N) accumulator, exactly as GEMM_WBQ."""
    acc = np.asarray(acc, np.int64)
    if np.abs(acc).max(initial=0) >= 1 << 31:
        raise ValueError('Accumulator exceeds int32')
    s = rq['shift'] + BIAS_FRAC_BITS
    if s < 16:
        raise ValueError('shift + BIAS_FRAC_BITS must be at least 16')
    # t * M0 can exceed int64 (t < 2^44, M0 < 2^31), so split M0 = hi * 2^16 + lo:
    # floor((t*M0 + 2^(s-1)) / 2^s) = (t*hi + ((t*lo + 2^(s-1)) >> 16)) >> (s - 16).
    t = (acc << BIAS_FRAC_BITS) + rq['bias']
    hi, lo = rq['m0'] >> 16, rq['m0'] & 0xFFFF
    x = (t * hi + ((t * lo + (1 << (s - 1))) >> 16)) >> (s - 16)
    return np.clip(x, 0, rq['qmax'])


def maxpool_int(q, nb, Ho, Wo, cout):
    """(nb*Ho*Wo, cout) conv output -> 2x2 max-pooled (nb, cout, Ho/2, Wo/2)."""
    q = q.reshape(nb, Ho // 2, 2, Wo // 2, 2, cout)
    return q.max(axis=(2, 4)).transpose(0, 3, 1, 2)


def int_forward_fused(E, x, F=None, matmul=None):
    """Integer inference with fused requantization; returns float logits.

    matmul(A, B, bits, name, rq, fmap) -> int matrix: the 8-bit activations when
    rq is given, else int32 sums (last layer). fmap = dict(x=(C,H,W), k, pad), the
    integer input whose im2col is A, for convolutions of a single image (else
    None), so that implicit-im2col kernels can read it. Default: NumPy reference.
    """
    F = export_fused(E) if F is None else F
    nb = x.shape[0]
    a_q = quant_act(x.astype(np.float64), E[0]['sa'], E[0]['bits'])
    for i, e in enumerate(E):
        A, shp = layer_A(e, a_q)
        last = i == len(E) - 1
        rq = None if last else F[i]
        if matmul is None:
            acc = A @ e['B']
            out = acc if last else requantize(acc, rq)
        else:
            fmap = dict(x=a_q[0], k=e['k'], pad=e['pad']) \
                if e['type'] == 'conv' and nb == 1 else None
            out = np.asarray(matmul(A, e['B'], e['bits'], e['name'], rq, fmap), np.int64)
        if last:
            return post(e, out, shp, nb, True)
        a_q = maxpool_int(out, nb, *shp, e['cout']) if e['type'] == 'conv' else out


def fused_accuracy(E, x, y, bs=500):
    F = export_fused(E)
    c = sum(int((int_forward_fused(E, x[i:i + bs], F).argmax(1) == y[i:i + bs]).sum())
            for i in range(0, len(x), bs))
    return c / len(x)
