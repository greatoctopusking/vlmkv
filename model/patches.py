import numpy as np
from config import *

IMG_SIZE = cfg_img_size
PATCH_GRID = cfg_patch_grid
PATCH_SIZE = cfg_patch_size
NUM_VTOKENS = PATCH_GRID ** 2
D_PATCH = PATCH_SIZE ** 2

def split(img):
    g, p = PATCH_GRID, PATCH_SIZE
    patched = img.reshape(g, p, g, p).transpose(0, 2, 1, 3).reshape(g * g, p * p)
    return patched.astype(np.float32)

def position_encoding():
    n, d = NUM_VTOKENS, D_PATCH
    pos = np.arange(n)[:, None]
    i = np.arange(d)[None, :]
    angle = pos / (10000 ** (2 * i / d))
    pe = np.empty((n, d), dtype=np.float32)
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe

def encode(img):
    return split(img) + position_encoding()