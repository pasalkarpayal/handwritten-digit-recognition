"""Train the MLP on MNIST and save it."""
import json

from tensorflow import keras

from data import load_mnist


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    keras.utils.set_random_seed(42)
    (x_train, y_train), _ = load_mnist()
    model = build_model()
    stop = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    history = model.fit(x_train, y_train, validation_split=0.1, epochs=20,
                        batch_size=128, callbacks=[stop], verbose=2)
    model.save("models/digit_model.keras")
    with open("reports/history.json", "w") as f:
        json.dump(history.history, f)
    print("Saved models/digit_model.keras")
