"""End-to-end handwritten digit classification pipeline.

Run from the project root:
    python src/run_pipeline.py

The data is bundled with scikit-learn; no separate download is required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_raw_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Load the raw 8x8 pixel measurements and digit labels."""
    digits = load_digits()
    columns = [f"pixel_{i}" for i in range(digits.data.shape[1])]
    X = pd.DataFrame(digits.data, columns=columns)
    y = pd.Series(digits.target, name="digit")
    images = digits.images
    return X, y, images


def build_pipeline() -> Pipeline:
    """Create a preprocessing + classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, solver="lbfgs")),
        ]
    )


def run(output_dir: Path) -> dict[str, Any]:
    """Fit, evaluate, inspect errors, save artifacts, and make a prediction."""
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y, images = load_raw_data()
    indices = np.arange(len(y))
    X_train, X_test, y_train, y_test, _, test_indices = train_test_split(
        X,
        y,
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    confidence = probabilities.max(axis=1)

    accuracy = float(accuracy_score(y_test, predictions))
    macro_f1 = float(f1_score(y_test, predictions, average="macro"))
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    error_mask = predictions != y_test.to_numpy()
    errors = pd.DataFrame(
        {
            "dataset_index": test_indices[error_mask],
            "actual_digit": y_test.to_numpy()[error_mask],
            "predicted_digit": predictions[error_mask],
            "prediction_confidence": confidence[error_mask],
        }
    ).sort_values("prediction_confidence", ascending=False)
    errors.to_csv(output_dir / "misclassified_cases.csv", index=False)

    metrics = {
        "dataset": "scikit-learn load_digits",
        "task": "10-class handwritten digit classification (0-9)",
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "model": "StandardScaler + LogisticRegression(max_iter=3000, solver='lbfgs')",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "misclassified_count": int(error_mask.sum()),
        "classification_report": report,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(model, output_dir / "digit_classifier.joblib")

    # Demonstrate prediction on one unseen test example.
    sample_position = 0
    sample = X_test.iloc[[sample_position]]
    predicted_digit = int(model.predict(sample)[0])
    actual_digit = int(y_test.iloc[sample_position])
    sample_confidence = float(model.predict_proba(sample).max())

    print("=== End-to-end digit classification results ===")
    print(f"Rows: {len(y)} | Features: {X.shape[1]}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")
    print(f"Misclassified test cases: {int(error_mask.sum())} / {len(y_test)}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, digits=3, zero_division=0))
    print("\nExample prediction on a held-out row:")
    print(f"Actual digit: {actual_digit}")
    print(f"Predicted digit: {predicted_digit}")
    print(f"Model confidence: {sample_confidence:.3f}")
    print(f"\nSaved model and reports to: {output_dir.resolve()}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for model, metrics, and error-analysis CSV (default: artifacts)",
    )
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
