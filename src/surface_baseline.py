"""How far surface formatting alone separates the classes, with no words at
all. A high score means the corpus carries cues that say nothing about
writing style, and sets the floor any detector should be judged against."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import evaluate
from paths import SURFACE_BASELINE, TEST_CSV, TRAIN_CSV, ensure_dirs

FEATURE_SETS = {
    "length only": ["log_chars", "log_words"],
    "formatting only": ["newlines", "space_before_punct", "opener", "digits",
                        "caps_ratio"],
    "all surface features": None,
}


def surface_features(texts):
    s = pd.Series(texts).astype(str)
    return pd.DataFrame({
        "log_chars": np.log1p(s.str.len()),
        "log_words": np.log1p(s.str.split().str.len()),
        "newlines": s.str.count("\n"),
        # HC3's human answers are tokenised ("word ." rather than "word.").
        "space_before_punct": s.str.count(r" [.,!?;:]"),
        "opener": s.str.match(r"^(Sure|Yes|No|It is|It's|There are)\b").astype(int),
        "digits": s.str.count(r"\d"),
        "caps_ratio": s.str.count(r"[A-Z]") / s.str.len().clip(lower=1),
    })


def main():
    ensure_dirs()
    train_df, test_df = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    x_train, x_test = surface_features(train_df["text"]), surface_features(test_df["text"])

    results = {}
    for name, cols in FEATURE_SETS.items():
        cols = cols or list(x_train.columns)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x_train[cols], train_df["label"])
        results[name] = evaluate(test_df["label"], model.predict(x_test[cols]))
        print(f"{name:22s} test accuracy {results[name]['accuracy']:.4f}")

    print("\nPer-class means on the test split:")
    summary = x_test.groupby(test_df["label"].map({0: "human", 1: "AI"})).mean()
    print(summary.round(2).T.to_string())
    results["class_means"] = summary.round(4).T.to_dict()

    with open(SURFACE_BASELINE, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved to {SURFACE_BASELINE}")


if __name__ == "__main__":
    main()
