"""Trains the baseline logistic regression on each half of the vocabulary —
content words only, function words only — to test whether the signal is
redundantly encoded (paper Section V-E.1)."""

import json

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from metrics import evaluate
from paths import RESULTS_DIR, TEST_CSV, TRAIN_CSV

VOCAB_SPLIT = RESULTS_DIR / "vocab_split.json"
from train import build_vectorizer


def function_words_only(text, analyzer=build_vectorizer().build_preprocessor(),
                        tokenize=build_vectorizer().build_tokenizer()):
    """Keep only stop-word tokens, using the vectorizer's own tokenisation."""
    return " ".join(t for t in tokenize(analyzer(text)) if t in ENGLISH_STOP_WORDS)


def main():
    train_df = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)
    y_train, y_test = train_df["label"], test_df["label"].values

    # Content-only is exactly the LR-Content ablation's feature set.
    variants = {
        "full text": (build_vectorizer(), lambda s: s),
        "content words only": (build_vectorizer(stop_words="english"), lambda s: s),
        "function words only": (build_vectorizer(), lambda s: s.map(function_words_only)),
    }
    results = {}
    for name, (vectorizer, transform) in variants.items():
        pipe = Pipeline([("tfidf", vectorizer),
                         ("clf", LogisticRegression(max_iter=1000))])
        pipe.fit(transform(train_df["text"]), y_train)
        scores = evaluate(y_test, pipe.predict(transform(test_df["text"])))
        results[name] = scores
        print(f"{name:22s} accuracy {scores['accuracy']:.4f}  "
              f"FAR {scores['false_accusation_rate']:.4f}  f1 {scores['f1']:.4f}")
    with open(VOCAB_SPLIT, "w") as fh:
        json.dump(results, fh, indent=2)
    return results


if __name__ == "__main__":
    main()
