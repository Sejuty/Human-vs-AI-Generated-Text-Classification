"""Compares LIME's word weights with attributions that can be computed
exactly, instead of judging LIME only by indirect tests.

Two references, both signed towards the AI class:
  occlusion  the exact change in P(AI) when every occurrence of one word is
             deleted. LIME instead fits a linear surrogate to random deletions
             of many words at once, so occlusion is a related single-word
             quantity rather than the one LIME estimates; it needs only forward
             passes and is computed for every candidate.
  linear     coefficient x TF-IDF value, summed per word (an n-gram's share is
             split evenly between its words). Exact for logistic regression.

Agreement is measured on the union of LIME's selected words and the
reference's top words, with absent words weighted zero, so a word LIME
misses counts against it; recall@5 is the share of the reference's five most
important words that appear among LIME's selected words."""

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
from paths import (BASELINE_MODEL, CONTENT_MODEL, LIME_GROUND_TRUTH,
                   LIME_TEST_EXPLANATIONS, QUICK, SVM_MODEL, TEST_CSV,
                   XGBOOST_MODEL, ensure_dirs)

N_TEXTS = 10 if QUICK else 100
NUM_FEATURES = 8       # as validate_lime.py, whose explanations are reused
TOP_K = 5
TOKEN_SPLIT = re.compile(r"\W+")   # LIME's default tokenisation


def load_models():
    from advanced_model import load_advanced_model
    models = {
        "LogisticRegression": lambda: joblib.load(BASELINE_MODEL),
        "LinearSVM": lambda: joblib.load(SVM_MODEL),
        "XGBoost": lambda: joblib.load(XGBOOST_MODEL),
        "LogisticRegression-Content": lambda: joblib.load(CONTENT_MODEL),
    }
    if not QUICK:
        models["DistilBERT"] = load_advanced_model
    return models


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
    named = getattr(pipeline, "named_steps", {})
    clf = named.get("clf")
    if not hasattr(clf, "coef_"):
        return None
    vec = named["tfidf"]
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    contrib = defaultdict(float)
    for j, value in zip(x.indices, x.data):
        tokens = names[j].split()
        for t in tokens:
            contrib[t] += clf.coef_[0][j] * value / len(tokens)
    return contrib


def agreement(lime, reference, vocab):
    """Spearman on LIME's words alone and on the union with the reference's
    top words; top-k overlap; recall of the reference's top-k."""
    words = list(lime)
    ref = [reference.get(w, 0.0) for w in words]
    rho_lime = spearmanr(list(lime.values()), ref).statistic if len(set(ref)) > 1 else np.nan

    top_ref_union = sorted(vocab, key=lambda w: -abs(reference.get(w, 0.0)))[:len(lime)]
    union = sorted(set(words) | set(top_ref_union))
    a = [lime.get(w, 0.0) for w in union]
    b = [reference.get(w, 0.0) for w in union]
    rho_union = spearmanr(a, b).statistic if len(set(a)) > 1 and len(set(b)) > 1 else np.nan

    top_lime = sorted(lime, key=lambda w: -abs(lime[w]))[:TOP_K]
    top_ref = sorted(vocab, key=lambda w: -abs(reference.get(w, 0.0)))[:TOP_K]
    overlap = len(set(top_lime) & set(top_ref)) / TOP_K
    recall = len(set(top_ref) & set(words)) / TOP_K
    return rho_lime, rho_union, overlap, recall


def cached_explanations():
    try:
        return json.loads(LIME_TEST_EXPLANATIONS.read_text())
    except FileNotFoundError:
        return {}


def main():
    ensure_dirs()
    texts = pd.read_csv(TEST_CSV, keep_default_na=False)["text"].astype(str).tolist()[:N_TEXTS]
    cache = cached_explanations()

    results = {}
    for name, loader in load_models().items():
        pipeline = loader()
        cached = cache.get(name)
        if cached is not None and len(cached) < len(texts):
            cached = None
        print(f"\n{name}: {'reusing' if cached else 'computing'} LIME explanations")
        scores = defaultdict(list)
        for i, text in enumerate(texts):
            pairs = cached[i] if cached else explain_text(
                text, num_features=NUM_FEATURES, pipeline=pipeline)
            lime = defaultdict(float)
            for word, weight in pairs:
                lime[word.lower()] += weight
            vocab = vocabulary(text)
            scores["chance_overlap"].append(min(TOP_K, len(vocab)) / len(vocab))

            refs = {"occlusion": occlusion(pipeline, text, vocab)}
            linear = linear_attribution(pipeline, text)
            if linear is not None:
                refs["linear"] = linear
            for ref_name, ref in refs.items():
                rho_lime, rho_union, overlap, recall = agreement(lime, ref, vocab)
                scores[f"{ref_name}_spearman"].append(rho_lime)
                scores[f"{ref_name}_spearman_union"].append(rho_union)
                scores[f"{ref_name}_top{TOP_K}_overlap"].append(overlap)
                scores[f"{ref_name}_recall{TOP_K}"].append(recall)

        results[name] = {k: float(np.nanmean(v)) for k, v in scores.items()}
        results[name]["n_texts"] = len(texts)
        for k, v in results[name].items():
            print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")

    with open(LIME_GROUND_TRUTH, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved to {LIME_GROUND_TRUTH}")


if __name__ == "__main__":
    main()
