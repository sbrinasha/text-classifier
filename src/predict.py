"""Classify new text with the trained model.

Run from the project folder, after src/train.py:
    python src/predict.py "NASA is planning a new mission to Mars"
"""
import sys
from pathlib import Path

import joblib

MODEL = Path(__file__).resolve().parent.parent / "models" / "text_classifier.joblib"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if not MODEL.exists():
        sys.exit("No trained model yet. Run: python src/train.py")

    model = joblib.load(MODEL)
    text = " ".join(sys.argv[1:])
    probs = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)

    print(f"Prediction: {ranked[0][0]}  (confidence {ranked[0][1]:.0%})")
    for label, p in ranked[1:]:
        print(f"            {label}: {p:.0%}")


if __name__ == "__main__":
    main()
