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

class VisionEncoder:
    def __init__(self, d_patch, seed=42, scale=0.02):
        rng = np.random.RandomState(seed)
        self.embed = rng.randn(d_patch, D_MODEL).astype(np.float32) * scale
        self.layers = []
        for _ in LAYERS:
            self.layers.append(
                {
                    "wq": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wk": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wv": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wo": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "w1": rng.randn(D_MODEL, D_MODEL * 4).astype(np.float32) * scale,
                    "b1": np.zeros(D_MODEL * 4).astype(np.float32),
                    "w2": rng.randn(D_MODEL * 4, D_MODEL).astype(np.float32) * scale,
                    "b2": np.zeros(D_MODEL).astype(np.float32),
                    "ln1_g": np.ones(D_MODEL, np.float32),
                    "ln1_b": np.zeros(D_MODEL, np.float32),
                    "ln2_g": np.ones(D_MODEL, np.float32),
                    "ln2_b": np.zeros(D_MODEL, np.float32)
                }
            )

    def encode(self, x):
        x = x @ self.embed
        for L in self.layers:
            x = x + _attention(_layernorm(x, L["ln1_g"], L["ln1_b"]),
                               L["wq"], L["wk"], L["wv"], L["wo"])
            z = _layernorm(x, L["ln2_g"], L["ln2_b"])
            z = np.maximum(z @ L["w1"] + L["b1"], 0)
            x = x + z @ L["w2"] + L["b2"]
        return x