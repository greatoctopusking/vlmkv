import numpy as np

VOCAB_SIZE = 8192
D_MODEL = 256

class Embedder:
    def __init__(self, seed=42, scale=0.02):
        rng = np.random.RandomState(seed)
        self.w_in = rng.randn(VOCAB_SIZE, D_MODEL).astype(np.float32) * scale
        self.w_out = rng.randn(D_MODEL, VOCAB_SIZE).astype(np.float32) * scale

    def embed(self, ids):
        return self.w_in[np.asarray(ids)]

    def logits(self, x):
        return x @ self.w_out