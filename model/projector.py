import numpy as np

from config import *

D_IN = cfg_encoder_dim
D_OUT = cfg_decoder_dim

class Projector:
    def __init__(self, in_dim=D_IN, out_dim=D_OUT, seed=cfg_seed, scale=cfg_scale):
        rng = np.random.RandomState(seed)
        self.w = rng.randn(in_dim, out_dim).astype(np.float32) * scale

    def project(self, x):
        return x @ self.w