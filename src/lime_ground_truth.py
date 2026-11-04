"""Compares LIME's word weights with attributions that can be computed
exactly, instead of judging LIME only by indirect tests.

Two references, both signed towards the AI class:
  occlusion  the exact change in P(AI) when every occurrence of one word is
             deleted, which is the quantity LIME's surrogate approximates;
  linear     coefficient x TF-IDF value, summed per word (an n-gram's share is
             split evenly between its words). Exact for logistic regression."""

import json
import re
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from explain import explain_text
from paths import (BASELINE_MODEL, CONTENT_MODEL, LIME_GROUND_TRUTH, SVM_MODEL,
                   TEST_CSV, ensure_dirs)

N_TEXTS = 100
NUM_FEATURES = 10
TOP_K = 5
TOKEN_SPLIT = re.compile(r"\W+")   # LIME's default tokenisation

MODELS = {
    "LogisticRegression": BASELINE_MODEL,
    "LinearSVM": SVM_MODEL,
    "LogisticRegression-Content": CONTENT_MODEL,
}


def vocabulary(text):
    return sorted({t.lower() for t in TOKEN_SPLIT.split(text) if t})


def occlusion(pipeline, text, words):
    """P(AI) before minus after deleting each word (all occurrences)."""
    edited = [re.sub(rf"\b{re.escape(w)}\b", " ", text, flags=re.IGNORECASE)
              for w in words]
    probs = pipeline.predict_proba([text] + edited)[:, 1]
    return dict(zip(words, probs[0] - probs[1:]))


def linear_attribution(pipeline, text):
    """Exact per-word share of the logit for a linear TF-IDF model, or None."""
    clf = pipeline.named_steps.get("clf")
    if not hasattr(clf, "coef_"):
        return None
    vec = pipeline.named_steps["tfidf"]
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    contrib = defaultdict(float)
    for j, value in zip(x.indices, x.data):
        tokens = names[j].split()
        for t in tokens:
            contrib[t] += clf.coef_[0][j] * value / len(tokens)
    return contrib


def agreement(lime, reference, vocab):
    """Rank correlation on LIME's words, and overlap of the two top-k lists."""
    words = list(lime)
    ref = [reference.get(w, 0.0) for w in words]
    rho = spearmanr(list(lime.values()), ref).statistic if len(set(ref)) > 1 else np.nan
    top_lime = sorted(lime, key=lambda w: -abs(lime[w]))[:TOP_K]
    top_ref = sorted(vocab, key=lambda w: -abs(reference.get(w, 0.0)))[:TOP_K]
    return rho, len(set(top_lime) & set(top_ref)) / TOP_K


def main():
    ensure_dirs()
    texts = pd.read_csv(TEST_CSV)["text"].astype(str).tolist()[:N_TEXTS]

    results = {}
    for name, path in MODELS.items():
        pipeline = joblib.load(path)
        scores = defaultdict(list)
        for text in texts:
            lime = defaultdict(float)
            for word, weight in explain_text(text, num_features=NUM_FEATURES,
                                             pipeline=pipeline):
                lime[word.lower()] += weight
            vocab = vocabulary(text)
            scores["chance_overlap"].append(min(TOP_K, len(vocab)) / len(vocab))

            refs = {"occlusion": occlusion(pipeline, text, vocab)}
            linear = linear_attribution(pipeline, text)
            if linear is not None:
                refs["linear"] = linear
            for ref_name, ref in refs.items():
                rho, overlap = agreement(lime, ref, vocab)
                scores[f"{ref_name}_spearman"].append(rho)
                scores[f"{ref_name}_top{TOP_K}_overlap"].append(overlap)

        results[name] = {k: float(np.nanmean(v)) for k, v in scores.items()}
        results[name]["n_texts"] = len(texts)
        print(f"\n{name}")
        for k, v in results[name].items():
            print(f"  {k:24s} {v:.3f}" if isinstance(v, float) else f"  {k:24s} {v}")

    with open(LIME_GROUND_TRUTH, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved to {LIME_GROUND_TRUTH}")


if __name__ == "__main__":
    main()
