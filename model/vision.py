import numpy as np

D_MODEL = 192
HEADS = 4
LAYERS = 4
D_HEAD = D_MODEL // HEADS

def _attention(x, wq, wk, wv, wo):
    n = x.shape[0]
    Q = (x @ wq).reshape(n, HEADS, D_HEAD).transpose(1, 0, 2)
    K = (x @ wk).reshape(n, HEADS, D_HEAD).transpose(1, 0, 2)
    V = (x @ wv).reshape(n, HEADS, D_HEAD).transpose(1, 0, 2)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(D_HEAD)
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(axis=-1, keepdims=True)
    out = w @ V
    return out.transpose(1, 0, 2).reshape(n, D_MODEL) @ wo

def _layernorm(x, g, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * g + b

