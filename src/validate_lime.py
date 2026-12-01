"""Checks that the LIME explanations this project relies on are actually
describing the models, rather than merely looking plausible."""

import json
import random
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

from explain import (NUM_SAMPLES, SEEDS, deletion_test, explain_text,
                     explanation_stability)
from metrics import bootstrap_mean_ci, format_table

from paths import (BASELINE_MODEL, CONTENT_MODEL, LIME_TEST_EXPLANATIONS,
                   LIME_VALIDATION, QUICK, SVM_MODEL, TEST_CSV, XGBOOST_MODEL,
                   ensure_dirs)

N_FAITHFULNESS = 100  # texts used for the deletion test
N_STABILITY = 20      # texts re-explained under several seeds
if QUICK:
    N_FAITHFULNESS, N_STABILITY = 10, 3

# Minimum mean probability drop for the deletion test to count as passing.
FAITHFULNESS_FLOOR = 0.05


def faithfulness(pipeline, texts, num_samples=NUM_SAMPLES, keep=None):
    """Deletion test over `texts`: mean drop in predicted-class probability
    after deleting the words LIME says support the prediction, against
    deleting random words (matched on word types, and on tokens) and the
    most frequent words. Per-text work is `explain.deletion_test`."""
    rng = random.Random(0)
    per_text = []
    sharpness, confidences = [], []
    for text in texts:
        weights = explain_text(text, pipeline=pipeline, num_features=8,
                               num_samples=num_samples)
        if keep is not None:
            keep.append([[w, float(s)] for w, s in weights])
        predicted = int(pipeline.predict([text])[0])
        before = float(pipeline.predict_proba([text])[0][predicted])
        result = deletion_test(pipeline, text, weights, predicted, before, rng)
        if result is None:
            continue
        per_text.append(result)
        sharpness.append(max(abs(s) for _, s in weights))
        confidences.append(before)
    return summarise_deletion(per_text, sharpness, confidences)


def summarise_deletion(per_text, sharpness=None, confidences=None):
    col = {k: [r[k] for r in per_text] for k in per_text[0]}
    out = {
        "mean_drop": float(np.mean(col["lime_drop"])),
        "min_drop": float(np.min(col["lime_drop"])),
        "random_words_mean_drop": float(np.mean(col["random_type_drop"])),
        "random_tokens_mean_drop": float(np.mean(col["random_token_drop"])),
        "frequent_words_mean_drop": float(np.mean(col["frequent_drop"])),
        "excess_drop": list(bootstrap_mean_ci(col["excess_drop"])),
        "excess_margin_share": list(bootstrap_mean_ci(col["excess_margin_share"])),
        "mean_lime_tokens": float(np.mean(col["lime_tokens"])),
        "mean_random_tokens": float(np.mean(col["random_tokens"])),
        "n_texts": len(per_text),
    }
    if sharpness:
        out["median_sharpness"] = float(np.median(sharpness))
        out["mean_confidence"] = float(np.mean(confidences))
        # Negative correlation is the expected sign: the more confident
        # the model, the flatter the local explanation.
        out["confidence_sharpness_r"] = (
            float(np.corrcoef(confidences, sharpness)[0, 1])
            if len(set(np.round(confidences, 6))) > 1 else float("nan"))
    return out


def stability(pipeline, texts, seeds=SEEDS, num_samples=NUM_SAMPLES):
    """Agreement of explanations of the same text under different
    perturbation seeds. The per-text re-explanation is
    `explain.explanation_stability`; this aggregates it over `texts`.
    Jaccard is averaged per text first, so the interval is over texts."""
    correlations, overlaps, per_text_jaccard = [], [], []
    for text in texts:
        c, o, j = explanation_stability(pipeline, text, num_features=10,
                                        num_samples=num_samples, seeds=seeds)
        correlations += c
        overlaps += o
        per_text_jaccard.append(float(np.mean(j)))

    return {
        "mean_weight_correlation": float(np.mean(correlations)) if correlations else float("nan"),
        "min_weight_correlation": float(np.min(correlations)) if correlations else float("nan"),
        "mean_word_overlap": float(np.mean(overlaps)),
        "top_k_jaccard": list(bootstrap_mean_ci(per_text_jaccard)),
        "min_text_jaccard": float(np.min(per_text_jaccard)),
        "n_seeds": len(seeds),
        "n_texts": len(texts),
    }


def load_models():
    from advanced_model import load_advanced_model
    from explain import load_model
    return [
        ("LogisticRegression", lambda: load_model(BASELINE_MODEL)),
        ("LinearSVM", lambda: load_model(SVM_MODEL)),
        ("XGBoost", lambda: load_model(XGBOOST_MODEL)),
        ("LogisticRegression-Content", lambda: load_model(CONTENT_MODEL)),
    ] + ([] if QUICK else [("DistilBERT", load_advanced_model)])


def main():
    ensure_dirs()
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)
    texts = test_df["text"].astype(str).tolist()

    # Fixed slices so every model is measured on identical inputs.
    faith_texts = texts[:N_FAITHFULNESS]
    stab_texts = texts[:N_STABILITY]

    results, explanations = {}, {}
    for name, loader in load_models():
        print(f"\n{'=' * 66}\n{name}\n{'=' * 66}")
        pipeline = loader()

        print("  deletion test...")
        kept = []
        f = faithfulness(pipeline, faith_texts, keep=kept)
        explanations[name] = kept
        print(f"    mean probability drop   {f['mean_drop']:+.4f}  "
              f"(min {f['min_drop']:+.4f} over {f['n_texts']} texts)")
        print(f"    random words (types)    {f['random_words_mean_drop']:+.4f}")
        print(f"    random words (tokens)   {f['random_tokens_mean_drop']:+.4f}  "
              f"({f['mean_random_tokens']:.1f} vs {f['mean_lime_tokens']:.1f} tokens)")
        print(f"    most frequent removed   {f['frequent_words_mean_drop']:+.4f}")
        print(f"    median peak |weight|    {f['median_sharpness']:.4f}")
        print(f"    mean confidence         {f['mean_confidence']:.4f}")

        print("  stability across seeds...")
        s = stability(pipeline, stab_texts)
        print(f"    weight correlation      {s['mean_weight_correlation']:.3f}  "
              f"(min {s['min_weight_correlation']:.3f})")
        print(f"    word overlap            {s['mean_word_overlap']:.3f}")
        print(f"    top-5 Jaccard           {s['top_k_jaccard'][1]:.3f}  "
              f"(min per text {s['min_text_jaccard']:.3f})")

        results[name] = {"faithfulness": f, "stability": s}

    # ---- Summary -------------------------------------------------------
    print(f"\n\n{'=' * 66}\nSUMMARY\n{'=' * 66}\n")
    print(format_table(
        [[n,
          f"{v['faithfulness']['mean_drop']:+.4f}",
          f"{v['faithfulness']['random_tokens_mean_drop']:+.4f}",
          f"{v['faithfulness']['frequent_words_mean_drop']:+.4f}",
          f"{v['faithfulness']['median_sharpness']:.4f}",
          f"{v['stability']['mean_weight_correlation']:.3f}",
          f"{v['stability']['top_k_jaccard'][1]:.3f}",
          f"{v['faithfulness']['mean_confidence']:.3f}"]
         for n, v in results.items()],
        ["model", "LIME drop", "random (tokens)", "frequent", "sharpness",
         "stab. corr", "top-5 Jaccard", "confidence"]))

    with open(LIME_VALIDATION, "w") as fh:
        json.dump(results, fh, indent=2)
    with open(LIME_TEST_EXPLANATIONS, "w") as fh:
        json.dump(explanations, fh)
    print(f"\nWritten to {LIME_VALIDATION}")

    # ---- Assertions ----------------------------------------------------
    print(f"\n{'=' * 66}\nCHECKS\n{'=' * 66}")
    failures = []
    for name, v in results.items():
        drop = v["faithfulness"]["mean_drop"]
        if drop < FAITHFULNESS_FLOOR:
            failures.append(
                f"{name}: mean probability drop {drop:+.4f} is below "
                f"{FAITHFULNESS_FLOOR} — the highlighted words do not appear "
                f"to be what the model is using")
        elif drop <= 2 * v["faithfulness"]["random_tokens_mean_drop"]:
            failures.append(
                f"{name}: deleting LIME's words ({drop:+.4f}) is not clearly "
                f"worse for the model than deleting as many random tokens "
                f"({v['faithfulness']['random_tokens_mean_drop']:+.4f})")
        else:
            print(f"  {name:20} deletion test passed  ({drop:+.4f}, token-matched "
                  f"random {v['faithfulness']['random_tokens_mean_drop']:+.4f})")

        corr = v["stability"]["mean_weight_correlation"]
        if not np.isnan(corr) and corr < 0.5:
            failures.append(
                f"{name}: cross-seed weight correlation {corr:.3f} is low — "
                f"explanations are dominated by sampling noise")

    # Reported, not fatal: a failure is a finding for the paper, and stopping
    # here would abort the rest of the pipeline.
    if failures:
        print()
        for f in failures:
            print(f"  FAIL  {f}")
    else:
        print("\nLIME is behaving as required on every model.")


if __name__ == "__main__":
    main()
