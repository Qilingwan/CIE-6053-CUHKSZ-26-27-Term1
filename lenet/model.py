"""LeNet-5 in numpy with manual backprop and optional fake quantization (STE).

Classic LeNet-5 on a 32x32 canvas (C = 1 for MNIST/Fashion-MNIST, 3 for CIFAR-10):
conv1 C->6 5x5 -> ReLU -> maxpool2        (6x14x14); 28x28 inputs are zero-padded by 2
conv2 6->16 5x5     -> ReLU -> maxpool2   (16x5x5 = 400)
fc1 400->120 ReLU, fc2 120->84 ReLU, fc3 84->10

Every layer is computed as a matrix multiply  Y[M,N] = A[M,K] @ B[K,N]:
  conv : A = im2col(input) (M = output pixels, K = C*k*k), B = W^T (N = out channels)
  fc   : A = input row,                                 B = W^T
which is exactly what is sent to the RISC-V simulator.
"""
import numpy as np

def lenet5(in_shape=(1, 28, 28)):
    """Layer list (name, type, in, out, kernel, pad) for a C x 28 x 28 or C x 32 x 32 input."""
    C, H, W = in_shape
    if H != W or H not in (28, 32):
        raise ValueError(f'Unsupported input shape {in_shape}')
    return [
        ('conv1', 'conv', C, 6, 5, (32 - H) // 2),
        ('conv2', 'conv', 6, 16, 5, 0),
        ('fc1', 'fc', 400, 120, 0, 0),
        ('fc2', 'fc', 120, 84, 0, 0),
        ('fc3', 'fc', 84, 10, 0, 0),
    ]


NAMES = [l[0] for l in lenet5()]


def init_params(seed=0, in_shape=(1, 28, 28)):
    rng = np.random.default_rng(seed)
    P = {}
    for name, t, cin, cout, k, _ in lenet5(in_shape):
        fan_in = cin * k * k if t == 'conv' else cin
        P[name + '.w'] = (rng.standard_normal((cout, fan_in)) * np.sqrt(2 / fan_in)).astype(np.float32)
        P[name + '.b'] = np.zeros(cout, np.float32)
    return P


# ------------------------------------------------------------------ im2col
def im2col(x, k, pad):
    """x (B,C,H,W) -> cols (B*Ho*Wo, C*k*k), column order (c, ki, kj)."""
    B, C, H, W = x.shape
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho, Wo = x.shape[2] - k + 1, x.shape[3] - k + 1
    s = x.strides
    win = np.lib.stride_tricks.as_strided(x, (B, Ho, Wo, C, k, k), (s[0], s[2], s[3], s[1], s[2], s[3]))
    return win.reshape(B * Ho * Wo, C * k * k), Ho, Wo


def col2im(dcols, xshape, k, pad):
    B, C, H, W = xshape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    Ho, Wo = Hp - k + 1, Wp - k + 1
    d = dcols.reshape(B, Ho, Wo, C, k, k)
    dx = np.zeros((B, C, Hp, Wp), dcols.dtype)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i + Ho, j:j + Wo] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dx[:, :, pad:pad + H, pad:pad + W] if pad else dx


def maxpool(x):
    B, C, H, W = x.shape
    v = x.reshape(B, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(B, C, H // 2, W // 2, 4)
    idx = v.argmax(-1)
    return np.take_along_axis(v, idx[..., None], -1)[..., 0], idx


def maxpool_back(d, idx, shape):
    B, C, H, W = shape
    g = np.zeros((B, C, H // 2, W // 2, 4), d.dtype)
    np.put_along_axis(g, idx[..., None], d[..., None], -1)
    return g.reshape(B, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(shape)


# ------------------------------------------------------------------ quantization
def qmax(bits):
    return (1 << (bits - 1)) - 1


def best_scale(x, bits, unsigned):
    """Per-tensor scale minimizing MSE over a grid of clipping ratios."""
    x = np.asarray(x, np.float32).ravel()
    if x.size > 200000:
        x = x[np.random.default_rng(0).choice(x.size, 200000, replace=False)]
    m = x.max() if unsigned else np.abs(x).max()
    if m == 0:
        return 1.0
    qm = qmax(bits)
    best, bs = np.inf, m / qm
    for r in np.linspace(0.2, 1.0, 33):
        s = m * r / qm
        lo = 0 if unsigned else -qm
        e = ((np.clip(np.round(x / s), lo, qm) * s - x) ** 2).mean()
        if e < best:
            best, bs = e, s
    return float(bs)


def fake_quant(x, s, bits, unsigned):
    qm = qmax(bits)
    lo = 0 if unsigned else -qm
    q = np.round(x / s)
    mask = (q >= lo) & (q <= qm)
    return (np.clip(q, lo, qm) * s).astype(np.float32), mask


# ------------------------------------------------------------------ forward / backward
def forward(P, x, Q=None, train=False):
    """Q: None (float) or dict(bits={layer:b}, ascale={layer:s}, wscale={layer:s}).
    Returns logits, cache, and the float inputs seen by each layer (for calibration)."""
    cache, inputs = {}, {}
    a = x
    layers = lenet5(x.shape[1:])
    for li, (name, t, cin, cout, k, pad) in enumerate(layers):
        if t == 'fc' and a.ndim == 4:
            a = a.reshape(a.shape[0], -1)
        inputs[name] = a
        c = {'in_shape': a.shape}
        w = P[name + '.w']
        if Q is not None:
            b = Q['bits'][name]
            a, c['amask'] = fake_quant(a, Q['ascale'][name], b, True)
            w, c['wmask'] = fake_quant(w, Q['wscale'][name], b, False)
        c['wq'] = w
        if t == 'conv':
            cols, Ho, Wo = im2col(a, k, pad)
            y = cols @ w.T + P[name + '.b']
            y = y.reshape(a.shape[0], Ho, Wo, cout).transpose(0, 3, 1, 2)
            c['cols'] = cols
        else:
            y = a @ w.T + P[name + '.b']
            c['cols'] = a
        if li < len(layers) - 1:
            c['relu'] = y > 0
            y = y * c['relu']
            if t == 'conv':
                c['pre_pool'] = y.shape
                y, c['pidx'] = maxpool(y)
        if train:
            cache[name] = c
        a = y
    return a, cache, inputs


def backward(P, cache, dlogits, Q=None):
    G = {}
    d = dlogits
    layers = lenet5(cache['conv1']['in_shape'][1:])
    for li in range(len(layers) - 1, -1, -1):
        name, t, cin, cout, k, pad = layers[li]
        c = cache[name]
        if li < len(layers) - 1:
            if t == 'conv':
                d = maxpool_back(d, c['pidx'], c['pre_pool'])
            d = d * c['relu']
        if t == 'conv':
            B = d.shape[0]
            dy = d.transpose(0, 2, 3, 1).reshape(-1, cout)
        else:
            dy = d
        gw = dy.T @ c['cols']
        if Q is not None:
            gw = gw * c['wmask']
        G[name + '.w'] = gw
        G[name + '.b'] = dy.sum(0)
        if li == 0:
            break
        dcols = dy @ c['wq']
        if t == 'conv':
            d = col2im(dcols, c['in_shape'], k, pad)
        else:
            d = dcols.reshape(c['in_shape'])
        if Q is not None:
            d = d * c['amask']
        if t == 'fc' and layers[li - 1][1] == 'conv':
            d = d.reshape(-1, 16, 5, 5)
    return G


def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    p[np.arange(len(y)), y] -= 1
    return loss, (p / len(y)).astype(np.float32)


class Adam:
    def __init__(self, P, lr=1e-3, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}

    def step(self, P, G):
        self.t += 1
        for k in P:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * G[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * G[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            P[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    def state(self):
        return dict(t=self.t, m=self.m, v=self.v)


def accuracy(P, x, y, Q=None, bs=1000):
    correct = 0
    for i in range(0, len(x), bs):
        logits, _, _ = forward(P, x[i:i + bs], Q)
        correct += (logits.argmax(1) == y[i:i + bs]).sum()
    return correct / len(x)
