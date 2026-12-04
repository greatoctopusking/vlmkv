import numpy as np

from utils import _attention
from utils import _layernorm
from config import *

LAYERS = cfg_decoder_layers
D_MODEL = cfg_decoder_dim
HEADS = cfg_decoder_heads
D_HEAD = D_MODEL // HEADS

def build_mask(L, V):
    mask = np.zeros((L, L), dtype=np.float32)
    for i in range(L):
        if i < V:
            mask[i, :V] = 1
        else:
            mask[i, :i + 1] = 1
    return mask

class Decoder:
    def __init__(self, embedder, seed=cfg_seed, scale=cfg_scale, max_new=cfg_max_new):
        self.embedder = embedder
        self.max_new = max_new
        rng = np.random.RandomState(seed)
        self.layers = []
        for _ in range(LAYERS):
            self.layers.append(
                {
                    "wq": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wk": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wv": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "wo": rng.randn(D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "w1": rng.randn(D_MODEL, 4 * D_MODEL).astype(np.float32) * scale,
                    "b1": np.zeros(4 * D_MODEL, np.float32),
                    "w2": rng.randn(4 * D_MODEL, D_MODEL).astype(np.float32) * scale,
                    "b2": np.zeros(D_MODEL, np.float32),
                    "ln1_g": np.ones(D_MODEL, np.float32),
                    "ln1_b": np.zeros(D_MODEL, np.float32),
                    "ln2_g": np.ones(D_MODEL, np.float32),
                    "ln2_b": np.zeros(D_MODEL, np.float32)
                }
            )

    def forward(self, x, mask):
        for L in self.layers:
            x = x + _attention(_layernorm(x, L["ln1_g"], L["ln1_b"]),
                               L["wq"], L["wk"], L["wv"], L["wo"],
                               HEADS, D_HEAD, mask)
            z = _layernorm(x, L["ln2_g"], L["ln2_b"])
            z = np.maximum(z @ L["w1"] + L["b1"], 0)
            x = x + z @ L["w2"] + L["b2"]
        return x

    def generate(self, visual_tokens, prompt_ids):
        prompt_tokens = self.embedder.embed(prompt_ids)
        tokens = np.concatenate([visual_tokens, prompt_tokens], axis=0)
        V = visual_tokens.shape[0]
        output = []
        for _ in range(self.max_new):
            L = tokens.shape[0]
            mask = build_mask(L, V)
            res = self.forward(tokens, mask)
            logits = self.embedder.logits(res)
            next_id = int(np.argmax(logits[-1]))
            output.append(next_id)
            tokens = np.concatenate([tokens, self.embedder.embed(np.array([next_id]))], axis=0)

        return output