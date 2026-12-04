import numpy as np

def _attention(x, wq, wk, wv, wo, heads, d_head, mask=None):
    n = x.shape[0]

    if mask is None:
        mask = np.ones((n, n), dtype=np.float32)

    Q = (x @ wq).reshape(n, heads, d_head).transpose(1, 0, 2)
    K = (x @ wk).reshape(n, heads, d_head).transpose(1, 0, 2)
    V = (x @ wv).reshape(n, heads, d_head).transpose(1, 0, 2)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_head)
    scores = scores + (1 - mask) * (-1e9)
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(axis=-1, keepdims=True)
    out = w @ V
    return out.transpose(1, 0, 2).reshape(n, heads * d_head) @ wo

def _layernorm(x, g, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * g + b