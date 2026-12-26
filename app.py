"""Streamlit app: draw a digit, let the ANN read it."""
import base64
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from tensorflow import keras

from preprocess import preprocess

ROOT = Path(__file__).parent
BLUE = "#1d3fbb"

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✏️", layout="wide")
canvas = components.declare_component("digit_canvas", path=str(ROOT / "canvas"))


@st.cache_resource
def load_model():
    return keras.models.load_model(ROOT / "models" / "digit_model.keras")


def read_json(name):
    path = ROOT / "reports" / name
    return json.loads(path.read_text()) if path.exists() else None


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def architecture_figure():
    layers = [("Input\n784", 12), ("Hidden 1\n128, ReLU", 9),
              ("Hidden 2\n64, ReLU", 7), ("Output\n10, Softmax", 10)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ys = [[(n - 1) / 2 - i for i in range(n)] for _, n in layers]
    for x in range(3):
        for a in ys[x]:
            for b in ys[x + 1]:
                ax.plot([x, x + 1], [a, b], color="#9aa8d8", lw=0.3, zorder=1)
    for x, (name, n) in enumerate(layers):
        ax.scatter([x] * n, ys[x], s=130, color=BLUE, zorder=2)
        ax.text(x, -7.3, name, ha="center", va="top")
    ax.set_ylim(-9.5, 6.5)
    ax.axis("off")
    return fig


st.title("Handwritten Digit Recognition")
st.write("An artificial neural network (multilayer perceptron) trained on MNIST.")
recognise, arch, dash, explain = st.tabs(
    ["Recognise", "Architecture", "Model evaluation", "How it works"])

with recognise:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.write("Draw one large digit (0 to 9), then press Predict.")
        value = canvas(key="pad", default=None)
    with right:
        if not value or not value.get("image"):
            st.info("Your prediction will appear here.")
        else:
            png = base64.b64decode(value["image"].split(",")[1])
            x = preprocess(Image.open(io.BytesIO(png)))
            if x is None:
                st.warning("The canvas is blank. Draw a digit first.")
            else:
                probs = load_model().predict(x, verbose=0)[0]
                best = int(probs.argmax())
                a, b, c = st.columns(3)
                a.metric("Predicted digit", best)
                b.metric("Confidence", f"{probs[best]:.1%}")
                c.image(x.reshape(28, 28), width=110, caption="What the ANN sees")
                fig, ax = plt.subplots(figsize=(8, 3))
                bars = ax.bar(range(10), probs * 100, color="#b9c4ea")
                bars[best].set_color(BLUE)
                ax.bar_label(bars, fmt="%.1f", fontsize=8)
                ax.set(xticks=range(10), ylim=(0, 110), xlabel="Digit",
                       ylabel="Probability (%)")
                show(fig)

with arch:
    st.write("Only a few neurons per layer are drawn. The real sizes are labelled.")
    show(architecture_figure())
    st.table({"Layer": ["Hidden 1", "Hidden 2", "Output", "Total"],
              "Calculation": ["784×128 + 128", "128×64 + 64", "64×10 + 10", ""],
              "Trainable parameters": [100480, 8256, 650, 109386]})

with dash:
    ev, hist = read_json("evaluation.json"), read_json("history.json")
    if not ev:
        st.warning("No results found. Run train.py, then evaluate.py.")
    else:
        avg = ev["report"]["macro avg"]
        cols = st.columns(4)
        for col, label, v in zip(cols, ["Test accuracy", "Precision", "Recall", "F1 score"],
                                 [ev["accuracy"], avg["precision"], avg["recall"], avg["f1-score"]]):
            col.metric(label, f"{v:.2%}")
        st.caption(f"Measured on {ev['test_samples']:,} test images. Loss: {ev['loss']:.4f}")
        a, b = st.columns(2)
        with a:
            st.subheader("Confusion matrix")
            cm = ev["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(cm, cmap="Blues")
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i][j] > 500 else "black")
            ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted", ylabel="Actual")
            show(fig)
        with b:
            st.subheader("Training history")
            if hist:
                for key, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:
                    fig, ax = plt.subplots(figsize=(6, 2.4))
                    epochs = range(1, len(hist[key]) + 1)
                    ax.plot(epochs, hist[key], label="Training", color=BLUE)
                    ax.plot(epochs, hist["val_" + key], label="Validation", color="#d1495b")
                    ax.set(title=title, xlabel="Epoch")
                    ax.legend()
                    fig.tight_layout()
                    show(fig)

with explain:
    st.markdown("""
1. **Input.** Your drawing is shrunk to 28×28 pixels and unrolled into 784 numbers from 0 to 1.
2. **Weighted sum.** Each neuron computes `z = w1·x1 + w2·x2 + ... + b`.
3. **ReLU.** `max(0, z)` in the hidden layers lets the network learn curved patterns.
4. **Softmax.** Turns the 10 output scores into probabilities that add up to 100%.
5. **Loss.** Sparse categorical crossentropy is `-log(probability of the correct digit)`.
6. **Learning.** Backpropagation finds how each weight affected the loss, and Adam adjusts it.

**Limitation:** an MLP sees a flat list of pixels, so it does not understand shapes that move
or rotate. Draw large and upright. Confidence is not a guarantee of being correct.
""")
