# Text Classifier: TF-IDF + Logistic Regression

Mini-project 1 of my Machine Learning Engineer prep plan. It sorts text documents into topics automatically, the same kind of content classification used in document-processing systems.

## What it does

1. Loads labelled text (the 20 Newsgroups dataset by default, or your own CSV).
2. Splits it 80/20 into training and test sets, keeping each class in the same proportion (stratified).
3. Turns text into numbers with **TF-IDF** (word and two-word-phrase importance).
4. Trains a **Logistic Regression** classifier.
5. Compares it against a **baseline** that always guesses the most common class.
6. Reports accuracy, precision, recall and F1, saves a confusion matrix, and lists the words each class relies on.

## Setup (Mac)

```bash
cd text-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

```bash
python src/train.py                                       # first run downloads the dataset (~15 MB)
python src/predict.py "NASA is planning a new mission to Mars"
```

To use your own data, make a CSV with two columns, `text` and `label`, and run:

```bash
python src/train.py --csv data/my_data.csv
```

To explore step by step, open the notebook: `jupyter notebook notebooks/01_explore.ipynb`

## Results

Fill this in after your first run (numbers are in `results/metrics.json`).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Baseline (most frequent class) | | | | |
| TF-IDF + Logistic Regression | | | | |

![Confusion matrix](results/confusion_matrix.png)

## What I learned

- Which classes get confused with each other, and why (look at the confusion matrix):
- What the top words per class tell me about what the model learned:
- One thing I changed and how it affected the scores:

## Ideas to try next

- Change `NEWSGROUP_CATEGORIES` in `src/train.py` to two similar topics (for example `comp.graphics` and `comp.windows.x`). Do the scores drop?
- Swap Logistic Regression for `MultinomialNB` (Naïve Bayes) and compare.
- Try `ngram_range=(1, 1)` vs `(1, 2)` and see whether two-word phrases help.
