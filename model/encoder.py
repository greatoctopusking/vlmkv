import numpy as np
from utils import _attention
from utils import _layernorm
from config import *

D_MODEL = cfg_encoder_dim
HEADS = cfg_encoder_heads
LAYERS = cfg_encoder_layers
D_HEAD = D_MODEL // HEADS

class VisionEncoder:
    def __init__(self, d_patch, seed=cfg_seed, scale=cfg_scale):
        rng = np.random.RandomState(seed)
        self.embed = rng.randn(d_patch, D_MODEL).astype(np.float32) * scale
        self.layers = []
        for _ in range(LAYERS):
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
                               L["wq"], L["wk"], L["wv"], L["wo"],
                               HEADS, D_HEAD)
            z = _layernorm(x, L["ln2_g"], L["ln2_b"])
            z = np.maximum(z @ L["w1"] + L["b1"], 0)
            x = x + z @ L["w2"] + L["b2"]
        return x