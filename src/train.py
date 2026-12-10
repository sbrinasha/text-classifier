"""Train and evaluate a text classifier (TF-IDF + Logistic Regression).

Run from the project folder:
    python src/train.py                      # 20 Newsgroups (downloads once, ~15 MB)
    python src/train.py --csv data/my.csv    # your own CSV with columns: text,label

Outputs:
    results/metrics.json           accuracy, precision, recall, F1 (model vs baseline)
    results/classification_report.txt
    results/confusion_matrix.png
    models/text_classifier.joblib  the trained model, used by src/predict.py
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

# Four topics that are easy to tell apart at first. Change these later to make it harder.
NEWSGROUP_CATEGORIES = ["sci.space", "rec.autos", "comp.graphics", "talk.politics.misc"]


def load_data(csv_path=None):
    """Return a list of texts and a list of labels."""
    if csv_path:
        df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
        return df["text"].astype(str).tolist(), df["label"].astype(str).tolist()

    from sklearn.datasets import fetch_20newsgroups
    data = fetch_20newsgroups(subset="all", categories=NEWSGROUP_CATEGORIES,
                              remove=("headers", "footers", "quotes"))
    labels = [data.target_names[i] for i in data.target]
    # Drop empty posts (some are only quotes, which we removed)
    pairs = [(t, l) for t, l in zip(data.data, labels) if t.strip()]
    texts, labels = zip(*pairs)
    return list(texts), list(labels)


def scores(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f1, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", help="CSV file with 'text' and 'label' columns")
    parser.add_argument("--test-size", type=float, default=0.2, help="share of data held out for testing")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    texts, labels = load_data(args.csv)
    print(f"Loaded {len(texts)} documents, {len(set(labels))} classes")
    print(pd.Series(labels).value_counts().to_string(), "\n")

    # Stratified split keeps each class in the same proportion in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=args.test_size, stratify=labels, random_state=42)

    # Baseline: always guess the most common class. The real model must beat this.
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, max_df=0.9, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {"model": scores(y_test, y_pred),
               "baseline_most_frequent": scores(y_test, baseline.predict(X_test)),
               "n_train": len(X_train), "n_test": len(X_test)}

    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)
    print("Model:   ", metrics["model"])
    print("Baseline:", metrics["baseline_most_frequent"])

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "classification_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues",
                                            xticks_rotation=30, colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)

    # Top words per class: what the model actually learned
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    clf = model.named_steps["clf"]
    print("\nTop words per class:")
    rows = clf.coef_ if len(clf.classes_) > 2 else [-clf.coef_[0], clf.coef_[0]]
    for cls, weights in zip(clf.classes_, rows):
        top = [vocab[i] for i in weights.argsort()[-8:][::-1]]
        print(f"  {cls}: {', '.join(top)}")

    joblib.dump(model, MODELS / "text_classifier.joblib")
    print(f"\nSaved results to {RESULTS} and model to {MODELS}")


if __name__ == "__main__":
    main()
