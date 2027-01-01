from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw

def make_dataset(n: int = 1200, size: int = 16, seed: int = 7):
    """Create noisy grayscale square/circle images; labels: square=0, circle=1."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, size * size), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        im = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(im)
        margin = int(rng.integers(2, 5))
        x0 = margin + int(rng.integers(-1, 2)); y0 = margin + int(rng.integers(-1, 2))
        x1 = size - margin - 1 + int(rng.integers(-1, 2)); y1 = size - margin - 1 + int(rng.integers(-1, 2))
        label = int(rng.integers(0, 2))
        if label == 0:
            d.rectangle((x0, y0, x1, y1), fill=255)
        else:
            d.ellipse((x0, y0, x1, y1), fill=255)
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0, 0.06, a.shape), 0, 1)
        X[i] = a.reshape(-1); y[i] = label
    return X, y

def load_image(path, size=16):
    im = Image.open(path).convert("L").resize((size, size))
    return np.asarray(im, dtype=np.float32).reshape(1, -1) / 255.0
