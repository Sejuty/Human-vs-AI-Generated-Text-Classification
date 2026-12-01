"""How far surface formatting alone separates the classes, with no words at
all, before and after data_prep's normalisation. A high score means the corpus carries cues that say nothing about
writing style, and sets the floor any detector should be judged against."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import clean, grouped_split
from metrics import evaluate
from paths import (DATASET_CSV, SURFACE_BASELINE, TEST_CSV, TRAIN_CSV,
                   ensure_dirs)

FEATURE_SETS = {
    "length only": ["log_chars", "log_words"],
    "formatting only": ["newlines", "space_before_punct", "split_contractions",
                        "curly_quotes", "opener", "digits", "caps_ratio"],
    "all surface features": None,
}


def surface_features(texts):
    s = pd.Series(texts).astype(str)
    return pd.DataFrame({
        "log_chars": np.log1p(s.str.len()),
        "log_words": np.log1p(s.str.split().str.len()),
        "newlines": s.str.count("\n"),
        # Tokenised text ("word ." rather than "word.", "do n't").
        "space_before_punct": s.str.count(r" [.,!?;:]"),
        "split_contractions": s.str.count(r"\w (?:n't|'s|'re|'ve|'ll|'d|'m)\b"),
        "curly_quotes": s.str.count("[\u2018\u2019\u201c\u201d]"),
        "opener": s.str.match(r"^(Sure|Yes|No|It is|It's|There are)\b").astype(int),
        "digits": s.str.count(r"\d"),
        "caps_ratio": s.str.count(r"[A-Z]") / s.str.len().clip(lower=1),
    })


def fit_and_score(train_df, test_df):
    x_train, x_test = surface_features(train_df["text"]), surface_features(test_df["text"])
    out = {}
    for name, cols in FEATURE_SETS.items():
        cols = cols or list(x_train.columns)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x_train[cols], train_df["label"])
        out[name] = evaluate(test_df["label"], model.predict(x_test[cols]))
    return out, x_test


def main():
    ensure_dirs()
    results = {}

    # Before normalisation: the raw texts of the same split, untrimmed.
    raw = clean(pd.read_csv(DATASET_CSV, keep_default_na=False))
    raw_train, _, raw_test = grouped_split(raw)
    results["raw"], raw_x = fit_and_score(raw_train, raw_test)

    # After: the splits every model is trained on.
    train_df = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)
    results["normalised"], x_test = fit_and_score(train_df, test_df)

    for stage in ("raw", "normalised"):
        print(f"\n{stage}:")
        for name, m in results[stage].items():
            print(f"  {name:22s} test accuracy {m['accuracy']:.4f}  "
                  f"FAR {m['false_accusation_rate']:.4f}")

    for stage, x, labels in (("raw", raw_x, raw_test["label"]),
                             ("normalised", x_test, test_df["label"])):
        summary = x.groupby(labels.map({0: "human", 1: "AI"}).values).mean()
        print(f"\nPer-class means on the test split ({stage}):")
        print(summary.round(3).T.to_string())
        results[f"class_means_{stage}"] = summary.round(4).T.to_dict()

    with open(SURFACE_BASELINE, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved to {SURFACE_BASELINE}")


if __name__ == "__main__":
    main()
