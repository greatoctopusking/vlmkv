import numpy as np
from config import *

VOCAB_SIZE = cfg_vocab_size
D_MODEL = cfg_decoder_dim

class Embedder:
    def __init__(self, seed=cfg_seed, scale=cfg_scale):
        rng = np.random.RandomState(seed)
        self.w_in = rng.randn(VOCAB_SIZE, D_MODEL).astype(np.float32) * scale
        self.w_out = rng.randn(D_MODEL, VOCAB_SIZE).astype(np.float32) * scale

    def embed(self, ids):
        return self.w_in[np.asarray(ids)]

    def logits(self, x):
        return x @ self.w_out