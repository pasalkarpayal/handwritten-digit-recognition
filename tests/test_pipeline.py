"""Run with: python -m pytest -q"""
import numpy as np
from PIL import Image, ImageDraw
from tensorflow import keras

from preprocess import preprocess

model = keras.models.load_model("models/digit_model.keras")


def test_blank_canvas():
    assert preprocess(Image.new("L", (280, 280))) is None


def test_drawn_one():
    img = Image.new("RGBA", (280, 280), "black")
    ImageDraw.Draw(img).line([(140, 40), (140, 240)], fill="white", width=20)
    x = preprocess(img)
    probs = model.predict(x, verbose=0)[0]
    assert x.shape == (1, 784) and 0 <= x.min() and x.max() <= 1
    assert np.isclose(probs.sum(), 1, atol=1e-5)
    assert probs.argmax() == 1


def test_architecture():
    assert [l.units for l in model.layers] == [128, 64, 10]
    assert model.count_params() == 109386
