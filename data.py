"""Load MNIST: Keras download first, GitHub mirror (checksum verified) as backup."""
import gzip
import hashlib
import urllib.request

import numpy as np
from tensorflow import keras

MIRROR = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = [("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
         ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
         ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
         ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c")]


def _from_mirror():
    arrays = []
    for name, md5 in FILES:
        raw = urllib.request.urlopen(MIRROR + name, timeout=60).read()
        if hashlib.md5(raw).hexdigest() != md5:
            raise ValueError(f"Checksum mismatch for {name}")
        is_images = "images" in name
        a = np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if is_images else 8)
        arrays.append(a.reshape(-1, 28, 28) if is_images else a)
    return (arrays[0], arrays[1]), (arrays[2], arrays[3])


def load_mnist():
    try:
        train, test = keras.datasets.mnist.load_data()
    except Exception as e:
        print(f"Keras download failed ({e}); using mirror.")
        train, test = _from_mirror()
    flat = lambda x: x.reshape(-1, 784).astype("float32") / 255.0
    return (flat(train[0]), train[1]), (flat(test[0]), test[1])
