# Text Classifier: TF-IDF + Logistic Regression

It sorts text documents into topics automatically, the same kind of content classification used in document-processing systems.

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

Trained on 3,603 posts from 4 newsgroups (sci.space, comp.graphics, rec.autos, talk.politics.misc), tested on a held-out 20% (721 posts).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Baseline (most frequent class) | 0.265 | 0.066 | 0.250 | 0.105 |
| TF-IDF + Logistic Regression | **0.899** | **0.897** | **0.899** | **0.898** |

Per class:

| Class | Precision | Recall | F1 | Test posts |
|---|---|---|---|---|
| comp.graphics | 0.93 | 0.91 | 0.92 | 191 |
| rec.autos | 0.89 | 0.93 | 0.91 | 188 |
| sci.space | 0.91 | 0.86 | 0.88 | 191 |
| talk.politics.misc | 0.86 | 0.90 | 0.88 | 151 |

![Confusion matrix](results/confusion_matrix.png)

Top words the model relies on for each class:

| Class | Top words |
|---|---|
| comp.graphics | graphics, image, file, 3d, files, computer, thanks, format |
| rec.autos | car, cars, engine, dealer, ford, oil, drive, toyota |
| sci.space | space, orbit, moon, nasa, shuttle, launch, earth, sky |
| talk.politics.misc | people, government, clinton, gay, tax, men, sex, children |

## What I learned

- **The model clearly beats the baseline.** Guessing the most common class gives 26.5% accuracy; the model reaches 89.9%, with every class between 0.88 and 0.92 F1, so no topic is being ignored.
- **sci.space has the lowest recall (0.86).** About 14% of space posts were labelled as another topic; the confusion matrix shows where they went.
- **The top words show what the model actually learned.** Most are real topic words (orbit, nasa, engine, dealer), but some are habits of the data rather than the topic: "thanks" ranks highly for comp.graphics because people asking for graphics help often end their posts with it.
- **Accuracy alone isn't enough.** Macro precision, recall and F1 treat each class equally, which matters when classes are different sizes (talk.politics.misc has fewer posts than the others).

## Ideas to try next

- Change `NEWSGROUP_CATEGORIES` in `src/train.py` to two similar topics (for example `comp.graphics` and `comp.windows.x`). Do the scores drop?
- Swap Logistic Regression for `MultinomialNB` (Naïve Bayes) and compare.
- Try `ngram_range=(1, 1)` vs `(1, 2)` and see whether two-word phrases help.
