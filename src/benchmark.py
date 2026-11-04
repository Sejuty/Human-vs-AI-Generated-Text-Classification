"""Measures every criterion for every candidate model and writes the decision
matrix that select_model.py ranks."""

import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from fuzzify import classify, fuzzify
from metrics import bootstrap_ci, confusion, evaluate, format_table, mcnemar_holm

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from paths import (BASELINE_MODEL, CONTENT_MODEL, DECISION_MATRIX,
                   DISTILBERT_DIR, SIGNIFICANCE, SVM_MODEL, TEST_CSV, VAL_CSV,
                   XGBOOST_MODEL, ensure_dirs)

# Criterion order is fixed here and relied on by select_model.py.
# Quality criteria are measured on the validation split, which is what the
# ranking sees; the test split is only scored for the final report.
CRITERIA = ["accuracy", "false_accusation_rate", "latency_ms", "size_mb",
            "lime_seconds", "content_share"]
DIRECTIONS = ["benefit", "cost", "cost", "cost", "cost", "benefit"]

# Measured and reported, but excluded from the ranking: this model scores
# ~100% on content_share by construction, having no stop-word features.
ABLATIONS = {"LogisticRegression-Content"}

LATENCY_TEXTS = 100      # texts per latency repeat
LATENCY_REPEATS = 5      # repeats, to get a (min, median, max) spread
LIME_TEXTS = 100         # explanations per model, for timing and content share
LIME_SAMPLES = 1000      # must match explain.NUM_SAMPLES to be representative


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
    """Median milliseconds for a single-text prediction, repeated."""
    pipeline.predict([texts[0]])  # warm-up, discarded

    per_repeat = []
    for _ in range(LATENCY_REPEATS):
        times = []
        for text in texts:
            start = time.perf_counter()
            pipeline.predict([text])
            times.append((time.perf_counter() - start) * 1000.0)
        per_repeat.append(float(np.median(times)))

    return (min(per_repeat), float(np.median(per_repeat)), max(per_repeat))


def measure_lime(pipeline, texts):
    """Returns ((min, median, max) seconds per explanation, mean content
    share)."""
    from explain import explain_text

    times, shares = [], []
    for text in texts:
        start = time.perf_counter()
        weights = explain_text(text, pipeline=pipeline, num_samples=LIME_SAMPLES)
        times.append(time.perf_counter() - start)

        total = sum(abs(w) for _, w in weights)
        content = sum(abs(w) for word, w in weights
                      if word.lower() not in ENGLISH_STOP_WORDS)
        shares.append(100.0 * content / total if total else 0.0)

    return (min(times), float(np.median(times)), max(times)), float(np.mean(shares))


def load_models():
    """Every candidate, as (name, pipeline, path_on_disk)."""
    from advanced_model import load_advanced_model

    return [
        ("LogisticRegression", joblib.load(BASELINE_MODEL), BASELINE_MODEL),
        ("LinearSVM", joblib.load(SVM_MODEL), SVM_MODEL),
        ("XGBoost", joblib.load(XGBOOST_MODEL), XGBOOST_MODEL),
        ("LogisticRegression-Content", joblib.load(CONTENT_MODEL), CONTENT_MODEL),
        ("DistilBERT", load_advanced_model(), DISTILBERT_DIR),
    ]


def score(pipeline, df):
    """Metrics, confusion matrix, intervals and predictions on one split."""
    y_true = df["label"].values
    predictions = pipeline.predict(df["text"].astype(str).tolist())
    return {
        "metrics": evaluate(y_true, predictions),
        "confusion": confusion(y_true, predictions).tolist(),
        "intervals": {m: list(bootstrap_ci(y_true, predictions, m))
                      for m in ("accuracy", "false_accusation_rate")},
    }, predictions


def main():
    ensure_dirs()
    val_df, test_df = pd.read_csv(VAL_CSV), pd.read_csv(TEST_CSV)
    val_texts = val_df["text"].astype(str).tolist()

    # Fixed subsets so every model is timed on identical inputs.
    latency_texts = val_texts[:LATENCY_TEXTS]
    lime_texts = val_texts[:LIME_TEXTS]

    records, test_predictions = {}, {}
    for name, pipeline, path in load_models():
        print(f"\n{'=' * 60}\nBenchmarking {name}\n{'=' * 60}")

        val, _ = score(pipeline, val_df)
        test, test_predictions[name] = score(pipeline, test_df)
        for split, res in (("validation", val), ("test", test)):
            m = res["metrics"]
            print(f"  {split:10s} accuracy {m['accuracy']:.4f}  false accusations "
                  f"{m['false_accusation_rate']:.4f}  f1 {m['f1']:.4f}")

        print("  timing latency...")
        latency_tfn = measure_latency(pipeline, latency_texts)
        print(f"  latency     {latency_tfn[1]:.2f} ms  (single text)")

        size_mb = dir_size_bytes(path) / (1024 * 1024)
        print(f"  size        {size_mb:.2f} MB")

        print(f"  timing {len(lime_texts)} LIME explanations...")
        lime_tfn, content_share = measure_lime(pipeline, lime_texts)
        print(f"  lime        {lime_tfn[1]:.2f} s per explanation")
        print(f"  content     {content_share:.1f}% of explanation weight")

        crisp = {
            "accuracy": val["metrics"]["accuracy"],
            "false_accusation_rate": val["metrics"]["false_accusation_rate"],
            "latency_ms": latency_tfn[1],
            "size_mb": size_mb,
            "lime_seconds": lime_tfn[1],
            "content_share": content_share,
        }
        categories = {c: classify(c, v) for c, v in crisp.items()}
        print("  rated       " + ", ".join(
            f"{c}={categories[c]}" for c in CRITERIA))

        records[name] = {
            "ablation": name in ABLATIONS,
            "metrics": val["metrics"],
            "confusion": val["confusion"],
            "test": test,
            "crisp": crisp,
            # Linguistic ratings and the TFN each one looks up. This is
            # what fuzzy TOPSIS consumes.
            "linguistic": {
                c: {"category": categories[c], "tfn": list(fuzzify(c, crisp[c]))}
                for c in CRITERIA
            },
            # Measurement spread.
            "intervals": {
                **val["intervals"],
                "latency_ms": list(latency_tfn),
                "lime_seconds": list(lime_tfn),
            },
        }

    payload = {
        "criteria": CRITERIA,
        "directions": DIRECTIONS,
        "split_for_criteria": "validation",
        "models": records,
    }
    with open(DECISION_MATRIX, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\n\n{'=' * 60}\nDecision matrix (validation split)\n{'=' * 60}")
    rows = [
        [name] + [f"{rec['crisp'][c]:.4f}" for c in CRITERIA]
        for name, rec in records.items()
    ]
    print(format_table(rows, ["model"] + CRITERIA))
    print(f"\nSaved to {DECISION_MATRIX}")

    # Paired significance on the test split, ablation excluded.
    candidates = {n: p for n, p in test_predictions.items() if n not in ABLATIONS}
    tests = mcnemar_holm(test_df["label"].values, candidates)
    print(f"\n{'=' * 60}\nExact McNemar on the test split, Holm-corrected\n{'=' * 60}")
    print(format_table(
        [[f"{t['a']} vs {t['b']}", t["b_count"], t["c_count"], f"{t['p']:.2g}",
          f"{t['holm_threshold']:.4f}", "yes" if t["significant_holm"] else "no"]
         for t in tests],
        ["comparison", "b", "c", "p", "Holm threshold", "significant"]))
    with open(SIGNIFICANCE, "w") as fh:
        json.dump(tests, fh, indent=2)
    print(f"Saved to {SIGNIFICANCE}")


if __name__ == "__main__":
    main()
