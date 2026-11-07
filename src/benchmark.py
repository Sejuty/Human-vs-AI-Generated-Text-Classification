"""Measures every criterion for every candidate model and writes the decision
matrix that select_model.py ranks."""

import json
import os
import random
import time

import joblib
import numpy as np
import pandas as pd

from fuzzify import measured_tfn
from metrics import (bootstrap_ci, bootstrap_mean_ci, confusion, evaluate,
                     format_table, mcnemar_holm)

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from paths import (BASELINE_MODEL, CONTENT_MODEL, DECISION_MATRIX,
                   DISTILBERT_DIR, QUICK, SIGNIFICANCE, SVM_MODEL, TEST_CSV, VAL_CSV,
                   XGBOOST_MODEL, ensure_dirs)

# Criterion order is fixed here and relied on by select_model.py.
# Every criterion is measured on the validation split, which is what the
# ranking sees; the test split is only scored for the final report.
#   sensitivity            share of AI texts caught (replaces accuracy, which
#                          would count errors on human texts twice alongside
#                          the false-accusation rate)
#   faithfulness           share of each prediction's margin removed by deleting
#                          LIME's words, minus that removed by deleting as many
#                          random tokens (explain.deletion_test)
#   stability              Jaccard overlap of the top-5 LIME words across
#                          three perturbation seeds
CRITERIA = ["sensitivity", "false_accusation_rate", "latency_ms", "size_mb",
            "lime_seconds", "faithfulness", "stability"]
DIRECTIONS = ["benefit", "cost", "cost", "cost", "cost", "benefit", "benefit"]

# Measured and reported, never ranked as criteria.
DESCRIPTIVE = ["accuracy", "balanced_accuracy", "content_share"]

# Measured and reported, but excluded from the ranking: this model has no
# stop-word features, so its explanations are made of content words by
# construction.
ABLATIONS = {"LogisticRegression-Content"}

LATENCY_TEXTS = 100      # texts per latency repeat
LATENCY_REPEATS = 5      # repeats, to get a (min, median, max) spread
LIME_TEXTS = 100         # explanations per model: timing, content share, faithfulness
STABILITY_TEXTS = 20     # texts re-explained under three seeds
LIME_SAMPLES = 1000      # must match explain.NUM_SAMPLES to be representative
if QUICK:
    LATENCY_TEXTS, LIME_TEXTS, STABILITY_TEXTS = 20, 10, 3


def dir_size_bytes(path):
    """Total size on disk, recursing into a directory if needed."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def measure_latency(pipeline, texts):
    """Single-text prediction time in ms. Returns the (min, median, max) of
    the per-repeat medians and the inter-quartile range over every timing."""
    pipeline.predict([texts[0]])  # warm-up, discarded

    per_repeat, pooled = [], []
    for _ in range(LATENCY_REPEATS):
        times = []
        for text in texts:
            start = time.perf_counter()
            pipeline.predict([text])
            times.append((time.perf_counter() - start) * 1000.0)
        per_repeat.append(float(np.median(times)))
        pooled += times

    spread = (min(per_repeat), float(np.median(per_repeat)), max(per_repeat))
    return spread, [float(np.percentile(pooled, q)) for q in (25, 50, 75)]


def measure_lime(pipeline, texts):
    """Times one LIME explanation per text and, on the same explanation,
    measures content share and runs the deletion test.

    Returns (time quartiles (q25, median, q75) in s, (min, max) time, mean
    content share, per-text deletion results)."""
    from explain import deletion_test, explain_text

    rng = random.Random(0)
    times, shares, deletions = [], [], []
    for text in texts:
        start = time.perf_counter()
        weights = explain_text(text, pipeline=pipeline, num_samples=LIME_SAMPLES)
        times.append(time.perf_counter() - start)

        total = sum(abs(w) for _, w in weights)
        content = sum(abs(w) for word, w in weights
                      if word.lower() not in ENGLISH_STOP_WORDS)
        shares.append(100.0 * content / total if total else 0.0)

        proba = pipeline.predict_proba([text])[0]
        predicted = int(np.argmax(proba))
        result = deletion_test(pipeline, text, weights, predicted,
                               float(proba[predicted]), rng)
        if result is not None:
            deletions.append(result)

    quartiles = [float(np.percentile(times, q)) for q in (25, 50, 75)]
    return quartiles, (min(times), max(times)), float(np.mean(shares)), deletions


def measure_stability(pipeline, texts):
    """Per-text mean top-5 Jaccard across seed pairs, bootstrapped over texts."""
    from explain import explanation_stability

    per_text, correlations = [], []
    for text in texts:
        c, _, j = explanation_stability(pipeline, text, num_samples=LIME_SAMPLES)
        per_text.append(float(np.mean(j)))
        correlations += c
    return bootstrap_mean_ci(per_text), (float(np.mean(correlations))
                                         if correlations else float("nan"))


def load_models():
    """Every candidate, as (name, pipeline, path_on_disk)."""
    from advanced_model import load_advanced_model

    models = [
        ("LogisticRegression", joblib.load(BASELINE_MODEL), BASELINE_MODEL),
        ("LinearSVM", joblib.load(SVM_MODEL), SVM_MODEL),
        ("XGBoost", joblib.load(XGBOOST_MODEL), XGBOOST_MODEL),
        ("LogisticRegression-Content", joblib.load(CONTENT_MODEL), CONTENT_MODEL),
    ]
    if not QUICK:
        models.append(("DistilBERT", load_advanced_model(), DISTILBERT_DIR))
    return models


def score(pipeline, df):
    """Metrics, confusion matrix, intervals and predictions on one split."""
    y_true = df["label"].values
    predictions = pipeline.predict(df["text"].astype(str).tolist())
    metrics = evaluate(y_true, predictions)
    metrics["balanced_accuracy"] = (metrics["sensitivity"] + metrics["specificity"]) / 2
    return {
        "metrics": metrics,
        "confusion": confusion(y_true, predictions).tolist(),
        "intervals": {m: list(bootstrap_ci(y_true, predictions, m))
                      for m in ("accuracy", "sensitivity", "false_accusation_rate")},
    }, predictions


def main():
    ensure_dirs()
    val_df = pd.read_csv(VAL_CSV, keep_default_na=False)
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)
    val_texts = val_df["text"].astype(str).tolist()

    # Fixed subsets so every model is measured on identical inputs.
    latency_texts = val_texts[:LATENCY_TEXTS]
    lime_texts = val_texts[:LIME_TEXTS]
    stability_texts = val_texts[:STABILITY_TEXTS]

    records, test_predictions = {}, {}
    for name, pipeline, path in load_models():
        print(f"\n{'=' * 60}\nBenchmarking {name}\n{'=' * 60}")

        val, _ = score(pipeline, val_df)
        test, test_predictions[name] = score(pipeline, test_df)
        for split, res in (("validation", val), ("test", test)):
            m = res["metrics"]
            print(f"  {split:10s} accuracy {m['accuracy']:.4f}  sensitivity "
                  f"{m['sensitivity']:.4f}  false accusations {m['false_accusation_rate']:.4f}")

        print("  timing latency...")
        latency_spread, latency_iqr = measure_latency(pipeline, latency_texts)
        print(f"  latency     {latency_spread[1]:.2f} ms  (IQR {latency_iqr[0]:.2f}-{latency_iqr[2]:.2f})")

        size_mb = dir_size_bytes(path) / (1024 * 1024)
        print(f"  size        {size_mb:.2f} MB")

        print(f"  {len(lime_texts)} LIME explanations (time, content share, deletion test)...")
        lime_q, lime_range, content_share, deletions = measure_lime(pipeline, lime_texts)
        faith = bootstrap_mean_ci([d["excess_margin_share"] for d in deletions])
        print(f"  lime        {lime_q[1]:.2f} s per explanation  (IQR {lime_q[0]:.2f}-{lime_q[2]:.2f})")
        print(f"  content     {content_share:.1f}% of explanation weight")
        print(f"  faithful    excess margin share {faith[1]:+.4f}  [{faith[0]:+.4f}, {faith[2]:+.4f}]")

        print(f"  stability over {len(stability_texts)} texts x 3 seeds...")
        stab, stab_corr = measure_stability(pipeline, stability_texts)
        print(f"  stability   top-5 Jaccard {stab[1]:.3f}  [{stab[0]:.3f}, {stab[2]:.3f}]")

        crisp = {
            "sensitivity": val["metrics"]["sensitivity"],
            "false_accusation_rate": val["metrics"]["false_accusation_rate"],
            "latency_ms": latency_spread[1],
            "size_mb": size_mb,
            "lime_seconds": lime_q[1],
            "faithfulness": faith[1],
            "stability": stab[1],
            # Descriptive only.
            "accuracy": val["metrics"]["accuracy"],
            "balanced_accuracy": val["metrics"]["balanced_accuracy"],
            "content_share": content_share,
        }
        intervals = {
            **val["intervals"],
            "latency_ms": list(latency_spread),
            "latency_iqr": latency_iqr,
            "lime_seconds": lime_q,
            "lime_range": list(lime_range),
            "faithfulness": list(faith),
            "stability": list(stab),
        }

        records[name] = {
            "ablation": name in ABLATIONS,
            "metrics": val["metrics"],
            "confusion": val["confusion"],
            "test": test,
            # Row-aligned with test.csv, for per-domain and per-generator
            # breakdowns.
            "test_predictions": [int(v) for v in test_predictions[name]],
            "crisp": crisp,
            "intervals": intervals,
            # What fuzzy TOPSIS consumes: one TFN per criterion, built from
            # the measurement spread (see fuzzify.py).
            "tfn": {c: list(measured_tfn(c, crisp, intervals))
                    for c in CRITERIA + ["content_share"]},
            "explanation": {
                "lime_drop": float(np.mean([d["lime_drop"] for d in deletions])),
                "random_token_drop": float(np.mean([d["random_token_drop"] for d in deletions])),
                "stability_correlation": stab_corr,
                "n_deletion_texts": len(deletions),
            },
        }

    payload = {
        "criteria": CRITERIA,
        "directions": DIRECTIONS,
        "descriptive": DESCRIPTIVE,
        "split_for_criteria": "validation",
        "models": records,
    }
    with open(DECISION_MATRIX, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\n\n{'=' * 60}\nDecision matrix (validation split)\n{'=' * 60}")
    rows = [
        [name] + [f"{rec['crisp'][c]:.4f}" for c in CRITERIA + DESCRIPTIVE]
        for name, rec in records.items()
    ]
    print(format_table(rows, ["model"] + CRITERIA + DESCRIPTIVE))
    print(f"\nSaved to {DECISION_MATRIX}")

    # Paired significance on the test split, ablation excluded.
    candidates = {n: p for n, p in test_predictions.items() if n not in ABLATIONS}
    tests = mcnemar_holm(test_df["label"].values, candidates)
    print(f"\n{'=' * 60}\nExact McNemar on the test split, Holm-adjusted\n{'=' * 60}")
    print(format_table(
        [[f"{t['a']} vs {t['b']}", t["b_count"], t["c_count"], f"{t['p']:.2g}",
          f"{t['p_holm']:.2g}", "yes" if t["significant_holm"] else "no"]
         for t in tests],
        ["comparison", "b", "c", "p", "Holm-adjusted p", "significant"]))
    with open(SIGNIFICANCE, "w") as fh:
        json.dump(tests, fh, indent=2)
    print(f"Saved to {SIGNIFICANCE}")


if __name__ == "__main__":
    main()
