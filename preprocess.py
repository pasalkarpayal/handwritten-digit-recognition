"""Turn a drawing into the same format as an MNIST digit."""
import numpy as np
from PIL import Image


def preprocess(img: Image.Image):
    """White ink on black background -> (1, 784) array in [0, 1], or None if blank."""
    gray = img.convert("L")
    box = gray.point(lambda p: 255 if p > 30 else 0).getbbox()
    if box is None:
        return None
    digit = gray.crop(box)
    # MNIST digits fit inside a 20x20 box, keeping their shape
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(s * scale)) for s in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)
    a = np.asarray(digit, dtype="float32")
    # ...and are placed so their centre of mass is in the middle of 28x28
    ys, xs = np.indices(a.shape)
    cy, cx = (ys * a).sum() / a.sum(), (xs * a).sum() / a.sum()
    top = int(np.clip(round(14 - cy), 0, 28 - a.shape[0]))
    left = int(np.clip(round(14 - cx), 0, 28 - a.shape[1]))
    out = np.zeros((28, 28), dtype="float32")
    out[top:top + a.shape[0], left:left + a.shape[1]] = a
    return (out / 255.0).reshape(1, 784)
