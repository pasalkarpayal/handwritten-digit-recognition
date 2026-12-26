# Handwritten Digit Recognition Using Artificial Neural Networks

A web application that recognises handwritten digits (0–9). Draw a digit on the canvas, and an Artificial Neural Network trained on the MNIST dataset predicts it and shows the probability of each digit.

## Features
- Drawing canvas with Predict and Clear buttons
- Predicted digit with confidence percentage
- Probability distribution for all 10 digits
- ANN architecture visualisation
- Model evaluation dashboard with confusion matrix and training history
- Explanation of how the network works

## Technologies
Python, TensorFlow/Keras, Streamlit, NumPy, Matplotlib, Scikit-learn, Pillow

## Model Architecture
The model is a Multilayer Perceptron (MLP).

| Layer | Neurons | Activation |
|---|---|---|
| Input | 784 | None |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Output | 10 | Softmax |

- **Optimizer:** Adam
- **Loss function:** Sparse categorical crossentropy
- **Trainable parameters:** 109,386

## Results
Measured on 10,000 MNIST test images (precision, recall and F1 are macro averages).

| Metric | Score |
|---|---|
| Accuracy | 97.33% |
| Precision | 97.36% |
| Recall | 97.28% |
| F1 score | 97.30% |
| Loss | 0.0895 |

## How It Works
1. The drawing is cropped, resized and centred on a 28×28 image.
2. The image is converted into 784 values between 0 and 1.
3. The network processes these values and outputs 10 probabilities.
4. The digit with the highest probability is the prediction.

## Project Structure
```text
├── app.py                  # Streamlit application
├── train.py                # Model training
├── evaluate.py             # Model evaluation
├── data.py                 # MNIST loading
├── preprocess.py           # Image preprocessing
├── requirements.txt        # Dependencies
├── canvas/index.html       # Drawing canvas
├── models/                 # Trained model
├── reports/                # Training and evaluation results
└── tests/                  # Pipeline tests
```

## Installation
Requires Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
An MLP treats an image as a flat list of pixels, so tilted or unusual handwriting may be predicted incorrectly.
