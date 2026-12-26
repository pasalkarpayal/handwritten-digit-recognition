# Handwritten Digit Recognition Using Artificial Neural Networks

Draw a digit (0-9) and a multilayer perceptron (no CNN) predicts it.

## Architecture
`784 input -> 128 ReLU -> 64 ReLU -> 10 Softmax` (109,386 parameters), Adam,
sparse categorical crossentropy.

## Results (measured on the 10,000 MNIST test images)
Accuracy **97.33%**, loss 0.0895. Retraining may give slightly different numbers.
Your own drawings can differ from MNIST, so expect more mistakes on them.

## Files
| File | Job |
|---|---|
| `app.py` | Streamlit interface |
| `train.py` | Builds, trains and saves the model |
| `evaluate.py` | Test metrics and confusion matrix |
| `data.py` | Loads and normalises MNIST |
| `preprocess.py` | Makes your drawing look like MNIST (crop, resize, centre) |
| `canvas/index.html` | Drawing pad with Predict and Clear |
| `models/digit_model.keras` | Trained model |
| `reports/` | Saved training history and evaluation |
| `tests/` | Pipeline tests |

Flow: MNIST -> `train.py` -> model -> `evaluate.py` -> reports -> `app.py`

## Run locally (Python 3.12)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Optional: `python train.py`, then `python evaluate.py`.
Tests: `pip install pytest` then `python -m pytest -q`.

## Push to GitHub
Create an empty repository on github.com, then in this folder:
```bash
git init
git add .
git commit -m "Digit recognition with ANN"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

## Deploy on Streamlit Community Cloud
1. Sign in at share.streamlit.io with GitHub.
2. Create an app, choose your repository, branch `main`, file `app.py`.
3. Under **Advanced settings**, select **Python 3.12**.
4. Deploy. The first build takes a few minutes.

## Viva questions
- **Why an MLP and not a CNN?** Project requirement; a CNN is usually more accurate on images.
- **Why divide by 255?** Inputs from 0 to 1 make training more stable.
- **Why softmax?** It gives 10 probabilities that sum to 1.
- **Why a validation split?** To stop training when the model starts overfitting.
