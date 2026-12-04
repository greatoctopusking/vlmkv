import numpy as np
from config import *

IMG_SIZE = cfg_img_size

def generate_image(img_id, size=IMG_SIZE):
    kind = img_id % 3
    rng = np.random.RandomState(img_id)
    y, x = np.mgrid[0:size, 0:size]
    if kind == 0:
        cx = rng.uniform(0.3, 0.7) * size
        cy = rng.uniform(0.3, 0.7) * size
        r = rng.uniform(0.15, 0.35) * size
        img = (((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2).astype(np.float32)

    if kind == 2:
        freq = rng.uniform(0.02, 0.08)
        phase = rng.uniform(0.0, 2 * np.pi)
        img = (0.5 + 0.5 * np.sin(2 * np.pi * freq * x + phase)).astype(np.float32)

    if kind == 3:
        cell = int(rng.uniform(8, 32))
        img = ((x // cell + y // cell) % 2).astype(np.float32)

    return img