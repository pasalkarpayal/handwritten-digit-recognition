"""Measure the saved model on the 10,000 unseen MNIST test images."""
import json

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

from data import load_mnist

_, (x_test, y_test) = load_mnist()
model = keras.models.load_model("models/digit_model.keras")
loss, _ = model.evaluate(x_test, y_test, verbose=0)
pred = model.predict(x_test, verbose=0).argmax(axis=1)
result = {
    "accuracy": accuracy_score(y_test, pred),
    "loss": loss,
    "test_samples": len(y_test),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "report": classification_report(y_test, pred, output_dict=True),
}
with open("reports/evaluation.json", "w") as f:
    json.dump(result, f)
print(f"Test accuracy: {result['accuracy']:.4f}  loss: {loss:.4f}")
print(classification_report(y_test, pred, digits=4))
