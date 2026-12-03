import numpy as np

D_IN = 192
D_OUT = 256

class Projector:
    def __init__(self, in_dim=D_IN, out_dim=D_OUT, seed=42, scale=0.02):
        rng = np.random.RandomState(seed)
        self.w = rng.randn(in_dim, out_dim).astype(np.float32) * scale

    def project(self, x):
        return x @ self.w