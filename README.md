# Task 04 – Capstone: End-to-End Handwritten Digit Classifier

## Project objective

Build a reproducible machine-learning workflow that starts with raw pixel measurements, trains a classifier, makes predictions on unseen examples, evaluates its performance, and examines the examples it gets wrong.

## Prediction problem and dataset

This project classifies small grayscale images of handwritten digits (`0` through `9`). It uses `load_digits`, a small educational dataset distributed with scikit-learn. Each image is 8 × 8 pixels, flattened into 64 numeric pixel features. The dataset is loaded directly in code, so no external CSV download is needed.

## Model and pipeline

The end-to-end scikit-learn `Pipeline` contains:

1. `StandardScaler` to standardize each pixel feature using statistics learned from the training data only.
2. `LogisticRegression` to predict one of the ten digit classes.

A stratified 80/20 train/test split is used with `random_state=42`. Stratification keeps the class proportions approximately consistent between the training and test sets. The test set is held out from model fitting and is used for the reported final evaluation.

## Reproduced test results

The included run uses the fixed split and model settings above. Its recorded results are:

- **Test accuracy:** 0.9722 (97.22%)
- **Test macro F1:** 0.9719
- **Misclassified test examples:** 10 out of 360

The main errors in this particular split involve visually similar handwritten forms. The most frequent confusion is actual digit `8` predicted as `1` (4 cases), followed by actual `1` predicted as `8` (2 cases). See `artifacts/misclassified_cases.csv` for each incorrect test case and its prediction confidence. Results are specific to this fixed split and should not be treated as a guarantee of performance on new data.

## How to run

### Option A — Run the notebook in Google Colab

1. Upload `notebooks/Task_04_Capstone_End_to_End.ipynb` to Google Colab.
2. Select **Runtime → Run all**.
3. The notebook loads the dataset, trains the pipeline, reports test performance, shows misclassified examples, and saves the model and reports in an `artifacts/` folder in the runtime.

### Option B — Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in the project folder.
3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Run the complete pipeline:

   ```bash
   python src/run_pipeline.py
   ```

The script writes these files to `artifacts/`:

- `digit_classifier.joblib` — fitted preprocessing and model pipeline
- `metrics.json` — dataset details and evaluation metrics
- `misclassified_cases.csv` — incorrect held-out predictions

## Example: make a prediction with the saved pipeline

After running the training script, use the saved pipeline with a row containing the 64 pixel values:

```python
import joblib
from sklearn.datasets import load_digits

model = joblib.load("artifacts/digit_classifier.joblib")
digits = load_digits()

# Predict the first image (one row with 64 pixel features).
predicted_digit = model.predict(digits.data[[0]])[0]
print("Predicted digit:", predicted_digit)
```

## Error analysis

The notebook and script compare true labels with predicted labels on the held-out test set. They export the dataset row index, actual digit, predicted digit, and maximum class probability for every error. The notebook also displays some misclassified 8 × 8 images so the mistakes can be inspected rather than relying only on one summary score.

## Assumptions and limitations

- The input is assumed to be an 8 × 8 grayscale image represented by 64 numeric pixel values in the same feature order as the scikit-learn dataset.
- The training and test examples are assumed to be representative of the same data distribution.
- The fixed random split makes the result reproducible, but one split does not measure every possible source of variation.
- This is a small educational dataset. Real handwriting images may differ in resolution, orientation, lighting, writing style, and preprocessing; this model has not been validated for production use.
- Logistic regression is a simple, interpretable baseline for a multiclass problem. Other models may perform differently, but this project prioritizes a clear, reproducible pipeline and honest error analysis.
- A prediction confidence is a model probability, not a guarantee that a prediction is correct.

## Repository contents

```text
Task_04_Capstone/
├── notebooks/
│   └── Task_04_Capstone_End_to_End.ipynb
├── src/
│   └── run_pipeline.py
├── artifacts/
│   ├── metrics.json
│   ├── misclassified_cases.csv
│   └── digit_classifier.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset reference

Scikit-learn documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
