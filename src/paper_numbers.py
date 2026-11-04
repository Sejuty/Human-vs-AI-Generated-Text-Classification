"""Prints every number the paper (conference_101719.tex) shows in red, in the
order it appears, read from the JSON outputs of the pipeline. Run it after the
full pipeline (RERUN_PLAN.md) and copy the values over the red \\todo{} ones.

Also recomputes the three figures no other script saves: the closeness with
the ablation ranked, the URL_n effect on the grouped split, and the
vocabulary split (retrains a few logistic regressions; about a minute)."""

import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import weights as weighting
from data_prep import clean, grouped_split, strip_placeholders
from metrics import evaluate
from paths import (DATASET_CSV, DECISION_MATRIX, LIME_GROUND_TRUTH,
                   LIME_VALIDATION, REPEATED_SPLITS, ROOT, SIGNIFICANCE,
                   SURFACE_BASELINE)
from topsis import topsis
from train import build_pipeline

CANDIDATES = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]
ALL = CANDIDATES[:3] + ["LogisticRegression-Content", "DistilBERT"]
ABL = "LogisticRegression-Content"


def load(path):
    return json.loads(path.read_text())


def head(title):
    print(f"\n=== {title}")


def main():
    dm, sel = load(DECISION_MATRIX), load(ROOT / "models" / "selected.json")
    sig, rep = load(SIGNIFICANCE), load(REPEATED_SPLITS)
    lime, gt, surf = load(LIME_VALIDATION), load(LIME_GROUND_TRUTH), load(SURFACE_BASELINE)
    m = dm["models"]
    test = {n: m[n]["test"] for n in ALL}
    crisp = {n: m[n]["crisp"] for n in ALL}

    head("Table: test performance (acc, CI, FAR, CI, sensitivity)")
    for n in ALL:
        t, i = test[n]["metrics"], test[n]["intervals"]
        print(f"{n:28s} {t['accuracy']:.4f} [{i['accuracy'][0]:.3f}, {i['accuracy'][2]:.3f}]  "
              f"{t['false_accusation_rate']:.3f} [{i['false_accusation_rate'][0]:.3f}, "
              f"{i['false_accusation_rate'][2]:.3f}]  {t['sensitivity']:.4f}")
    db = test["DistilBERT"]["confusion"]   # rows true [human, ai], cols predicted
    print(f"DistilBERT misses {db[1][0]} AI texts; false accusations {db[0][1]} of {sum(db[0])}")
    print("classical false accusations:", {n: test[n]["confusion"][0][1] for n in CANDIDATES[:3]})

    head("Table: baselines (test)")
    for k in ("length only", "formatting only", "all surface features"):
        print(f"surface {k:22s} acc {surf[k]['accuracy']:.3f}  FAR {surf[k]['false_accusation_rate']:.3f}")
    cm = surf["class_means"]
    print(f"space before punct human {cm['human']['space_before_punct']:.1f} vs AI {cm['AI']['space_before_punct']:.3f}; "
          f"newlines AI {cm['AI']['newlines']:.1f} vs human {cm['human']['newlines']:.2f}")
    import vocab_split
    print("vocabulary split (full / content / function):")
    vocab_split.main()

    head("URL_n effect on the grouped split (LR test accuracy)")
    raw = clean(pd.read_csv(DATASET_CSV))
    for tag, df in (("raw", raw), ("stripped", raw.assign(text=raw["text"].map(strip_placeholders)))):
        train, _, te = grouped_split(df)
        p = build_pipeline().fit(train["text"], train["label"])
        print(f"{tag:9s} {evaluate(te['label'], p.predict(te['text']))['accuracy']:.4f}")

    head("Table: McNemar, Holm")
    for r in sig:
        print(f"{r['a']} vs {r['b']}: b={r['b_count']} c={r['c_count']} p={r['p']:.2g} "
              f"{'sig.' if r['significant_holm'] else '--'}")

    head("Table: repeated splits")
    for n, s in rep["summary"].items():
        print(f"{n:20s} {s['test_accuracy_mean']:.3f} ± {s['test_accuracy_sd']:.3f}  "
              f"{s['test_far_mean']:.3f} ± {s['test_far_sd']:.3f}  TOPSIS {s['topsis_first']}/5  fuzzy {s['fuzzy_first']}/5")
    s = rep["summary"]
    print(f"DistilBERT - LinearSVM mean gap: {100 * (s['DistilBERT']['test_accuracy_mean'] - s['LinearSVM']['test_accuracy_mean']):.1f} points")

    head("Table: criteria (validation)")
    for n in ALL:
        c = crisp[n]
        print(f"{n:28s} {c['accuracy']:.4f} {c['false_accusation_rate']:.3f} {c['latency_ms']:.2f} "
              f"{c['size_mb']:.2f} {c['lime_seconds']:.2f} {c['content_share']:.1f}")
    cheapest = {k: min(crisp[n][k] for n in CANDIDATES) for k in ("latency_ms", "size_mb", "lime_seconds")}
    print("DistilBERT vs cheapest candidate: " + ", ".join(
        f"{k} {crisp['DistilBERT'][k] / v:.0f}x" for k, v in cheapest.items()))
    acc = [crisp[n]["accuracy"] for n in CANDIDATES]
    print(f"validation accuracy spread {100 * (max(acc) - min(acc)):.1f} points")
    vc = m["LinearSVM"]["confusion"]
    n_val, correct = sum(map(sum, vc)), vc[0][0] + vc[1][1]
    print(f"LinearSVM validation: {correct}/{n_val} correct, {correct - (int(0.95 * n_val) + 1)} to spare above the 95% band edge; "
          f"{vc[0][1]}/{sum(vc[0])} false accusations")

    head("Table: TOPSIS / fuzzy closeness")
    for n in sel["topsis_ranking"]:
        print(f"{n:20s} {sel['topsis_closeness'][n]:.4f}  {sel['fuzzy_closeness'][n]:.4f}")
    crit = dm["criteria"]
    x = np.array([[crisp[n][c] for c in crit] for n in ALL])
    cc = topsis(x, weighting.crisp_weights(crit), dm["directions"])["closeness"]
    print("with the ablation ranked: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(ALL, cc)))

    head("Table: robustness")
    for w in sel["sensitivity_winner_changes"]:
        print(f"{w['method']}: {w['from']} -> {w['to']} at quality weight {w['quality_weight']}")
    print("without content share:", sel["ranking_without_content_share"])
    print("by normalisation:", sel["ranking_by_normalisation"])
    print("Pareto front:", sel["pareto_front"])
    for norm, shares in sel["first_place_share_random_weights"].items():
        print(f"random weights, {norm}: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in shares.items()))

    head("Table: LIME validation")
    for n in ALL:
        f, st = lime[n]["faithfulness"], lime[n]["stability"]
        print(f"{n:28s} {f['mean_drop']:+.3f} min {f['min_drop']:+.3f} random {f['random_words_mean_drop']:+.3f} "
              f"frequent {f['frequent_words_mean_drop']:+.3f} | stab {st['mean_weight_correlation']:.3f} "
              f"min {st['min_weight_correlation']:.3f} | sharp {f['median_sharpness']:.3f} conf {f['mean_confidence']:.3f} "
              f"| LIME/random {f['mean_drop'] / f['random_words_mean_drop']:.0f}x")

    head("Table: LIME vs exact attributions")
    for n, r in gt.items():
        print(n, {k: round(v, 3) for k, v in r.items() if k != "n_texts"})
    shares = [crisp[n]["content_share"] for n in CANDIDATES]
    print(f"function-word share of explanations: {100 - max(shares):.0f}% to {100 - min(shares):.0f}%")


if __name__ == "__main__":
    main()
