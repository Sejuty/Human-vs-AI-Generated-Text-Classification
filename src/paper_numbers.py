"""Prints every number the paper (paper/accused_by_default_*.tex) reports, grouped by
the table or paragraph it belongs to, read from the JSON outputs of the
pipeline. Run it after the full pipeline (README, "Running it")."""

import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from metrics import evaluate
from paths import (DECISION_MATRIX, GENERALISATION, LIME_GROUND_TRUTH,
                   LIME_VALIDATION, REPEATED_SPLITS, RESULTS_DIR, ROOT,
                   SEED_SPREAD, SIGNIFICANCE, SURFACE_BASELINE, TEST_CSV,
                   ensure_dirs)

CANDIDATES = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]
ABL = "LogisticRegression-Content"


def load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        print(f"  [missing {path.name}]")
        return None


def head(title):
    print(f"\n=== {title}")


def fmt_ci(t, digits=3):
    return f"{t[1]:.{digits}f} [{t[0]:.{digits}f}, {t[2]:.{digits}f}]"


def main():
    ensure_dirs()
    dm, sel = load(DECISION_MATRIX), load(ROOT / "models" / "selected.json")
    m = dm["models"]
    names = [n for n in CANDIDATES + [ABL] if n in m]
    ranked = [n for n in CANDIDATES if n in m]
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)
    dataset = pd.read_csv(ROOT / "data" / "dataset.csv", keep_default_na=False)

    head("Dataset")
    print(f"{len(dataset)} rows, {dataset['source_id'].nunique()} source documents")
    print("pairs per domain:", dataset[dataset.label == 0]["domain"].value_counts().sort_index().to_dict())
    print("AI texts per generator:", dataset[dataset.label == 1]["generator"].value_counts().to_dict())
    for split in ("train", "val", "test"):
        print(f"{split}: {len(pd.read_csv(ROOT / 'data' / f'{split}.csv'))} rows")

    head("Table: test performance (accuracy, sensitivity, FAR with 95% CI; balanced accuracy)")
    for n in names:
        t = m[n]["test"]
        print(f"{n:28s} acc {fmt_ci(t['intervals']['accuracy'], 4)}  "
              f"sens {fmt_ci(t['intervals']['sensitivity'])}  "
              f"FAR {fmt_ci(t['intervals']['false_accusation_rate'])}  "
              f"bal {t['metrics']['balanced_accuracy']:.4f}")
    for n in ranked:
        cm = m[n]["test"]["confusion"]  # rows true [human, ai]
        print(f"  {n}: misses {cm[1][0]} of {sum(cm[1])} AI; false accusations {cm[0][1]} of {sum(cm[0])}")

    head("Per-domain and per-generator test accuracy / FAR")
    for col in ("domain", "generator"):
        groups = test_df["domain"] if col == "domain" else \
            test_df["question_id"].map(test_df[test_df.label == 1].set_index("question_id")["generator"])
        rows = []
        for g in sorted(groups.unique()):
            mask = (groups == g).values
            cells = []
            for n in ranked:
                pred = np.array(m[n]["test_predictions"])[mask]
                e = evaluate(test_df["label"].values[mask], pred)
                cells.append(f"{e['accuracy']:.3f}/{e['false_accusation_rate']:.3f}")
            rows.append(f"  {g:14s} n={mask.sum():3d}  " + "  ".join(cells))
        print(f"by {col} ({' | '.join(ranked)}):")
        print("\n".join(rows))

    head("Baselines (test)")
    surf = load(SURFACE_BASELINE)
    if surf:
        for stage in ("raw", "normalised"):
            for k, v in surf[stage].items():
                print(f"surface {stage:10s} {k:22s} acc {v['accuracy']:.3f}  FAR {v['false_accusation_rate']:.3f}")
        cm = surf["class_means_raw"]
        print("raw per-class means (human vs AI): " + ", ".join(
            f"{k} {cm['human'][k]:.2f}/{cm['AI'][k]:.2f}" for k in cm["human"]))
    vocab = load(RESULTS_DIR / "vocab_split.json")
    if vocab:
        for k, v in vocab.items():
            print(f"vocabulary {k:20s} acc {v['accuracy']:.3f}  FAR {v['false_accusation_rate']:.3f}")

    head("Table: McNemar on the test split, Holm-adjusted")
    for r in load(SIGNIFICANCE):
        print(f"{r['a']} vs {r['b']}: b={r['b_count']} c={r['c_count']} p={r['p']:.2g} "
              f"Holm p={r['p_holm']:.2g} {'sig.' if r['significant_holm'] else '--'}")

    head("Table: repeated splits (test, mean ± sd) and corrected resampled t-tests")
    rep = load(REPEATED_SPLITS)
    if rep:
        k = len(rep["runs"])
        for n, s in rep["summary"].items():
            print(f"{n:20s} acc {s['test_accuracy_mean']:.3f} ± {s['test_accuracy_sd']:.3f}  "
                  f"sens {s['test_sensitivity_mean']:.3f} ± {s['test_sensitivity_sd']:.3f}  "
                  f"FAR {s['test_false_accusation_rate_mean']:.3f} ± {s['test_false_accusation_rate_sd']:.3f}  "
                  f"TOPSIS {s['topsis_first']}/{k}  fuzzy {s['fuzzy_first']}/{k}  "
                  f"quality-only {s['quality_only_first']}/{k}")
        for metric, rows in rep["tests"].items():
            print(f"  {metric}:")
            for r in rows:
                print(f"    {r['a']} vs {r['b']}: diff {r['mean_diff']:+.4f} t {r['t']:.2f} "
                      f"p {r['p']:.3g} Holm {r['p_holm']:.3g} {'sig.' if r['significant_holm'] else '--'}")

    head("DistilBERT seed spread (main split)")
    seeds = load(SEED_SPREAD)
    if seeds:
        for seed, s in seeds.items():
            print(f"seed {seed}: val acc {s['val']['accuracy']:.4f}  test acc {s['test']['accuracy']:.4f}  "
                  f"test FAR {s['test']['false_accusation_rate']:.4f}")
        accs = [s["test"]["accuracy"] for s in seeds.values()]
        print(f"test accuracy range {min(accs):.4f}-{max(accs):.4f}")

    head("Table: criteria (validation)")
    for n in names:
        c, iv = m[n]["crisp"], m[n]["intervals"]
        print(f"{n:28s} sens {c['sensitivity']:.4f} FAR {c['false_accusation_rate']:.3f} "
              f"lat {c['latency_ms']:.2f} (IQR {iv['latency_iqr'][0]:.2f}-{iv['latency_iqr'][2]:.2f}) "
              f"size {c['size_mb']:.2f} LIME {c['lime_seconds']:.2f} "
              f"(IQR {iv['lime_seconds'][0]:.2f}-{iv['lime_seconds'][2]:.2f}) "
              f"faith {c['faithfulness']:+.3f} stab {c['stability']:.3f} | "
              f"acc {c['accuracy']:.4f} content {c['content_share']:.1f}")
    cheapest = {k: min(m[n]["crisp"][k] for n in ranked) for k in ("latency_ms", "size_mb", "lime_seconds")}
    if "DistilBERT" in m:
        print("DistilBERT vs cheapest candidate: " + ", ".join(
            f"{k} {m['DistilBERT']['crisp'][k] / v:.0f}x" for k, v in cheapest.items()))
    shares = [m[n]["crisp"]["content_share"] for n in ranked]
    print(f"function-word share of explanations: {100 - max(shares):.0f}% to {100 - min(shares):.0f}%")

    head("Table: TOPSIS / fuzzy (computed ideals) / fuzzy (Chen ideals) closeness")
    for n in sel["topsis_ranking"]:
        print(f"{n:20s} {sel['topsis_closeness'][n]:.4f}  {sel['fuzzy_closeness'][n]:.4f}  "
              f"{sel['fuzzy_chen_closeness'][n]:.4f}")
    print("orders:", sel["topsis_ranking"], sel["fuzzy_ranking"], sel["fuzzy_chen_ranking"])

    head("Table: robustness")
    for k, v in sel["weight_invariance"].items():
        print(f"{k:12s} TOPSIS {v['topsis'][0]}  fuzzy {v['fuzzy'][0]}")
    for c, v in sel["leave_one_criterion_out"].items():
        print(f"without {c:22s} TOPSIS {v['topsis'][0]}  fuzzy {v['fuzzy'][0]}")
    print("content share instead of faithfulness+stability:", sel["content_share_variant"])
    print("no explanation criteria:", sel["without_explanation_criteria"])
    print("closeness with ablation ranked:", {k: round(v, 3) for k, v in sel["closeness_with_ablation"].items()})
    print("Pareto front:", sel["pareto_front"])
    print("by normalisation:", sel["ranking_by_normalisation"])
    for norm, sh in sel["first_place_share_random_weights"].items():
        print(f"random weights, {norm}: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in sh.items()))
    for w in sel["sensitivity_winner_changes"]:
        print(f"{w['method']}: {w['from']} -> {w['to']} at quality weight {w['quality_weight']:.3f}")
    print(f"stated quality weight {sel['stated_quality_weight']:.3f}")

    head("Table: LIME validation (test)")
    lime = load(LIME_VALIDATION)
    if lime:
        for n, v in lime.items():
            f, st = v["faithfulness"], v["stability"]
            print(f"{n:28s} LIME {f['mean_drop']:+.3f} min {f['min_drop']:+.3f} "
                  f"random(types) {f['random_words_mean_drop']:+.3f} random(tokens) {f['random_tokens_mean_drop']:+.3f} "
                  f"frequent {f['frequent_words_mean_drop']:+.3f} | excess {f['excess_drop'][1]:+.3f} "
                  f"margin share {f['excess_margin_share'][1]:+.3f} | "
                  f"corr {st['mean_weight_correlation']:.3f} min {st['min_weight_correlation']:.3f} "
                  f"Jaccard {st['top_k_jaccard'][1]:.3f} | sharp {f['median_sharpness']:.3f} "
                  f"conf {f['mean_confidence']:.3f} | LIME/random(tokens) "
                  f"{f['mean_drop'] / max(f['random_tokens_mean_drop'], 1e-9):.1f}x")

    head("Table: LIME vs exact attributions (test)")
    gt = load(LIME_GROUND_TRUTH)
    if gt:
        for n, r in gt.items():
            print(n, {k: round(v, 3) for k, v in r.items() if k != "n_texts"})

    head("Table: matched false-accusation rate (thresholds fitted on validation human texts)")
    ff = load(RESULTS_DIR / "fixed_far.json")
    if ff:
        for n, e in ff["models"].items():
            cells = "  ".join(
                f"{t:.0%}: thr {e[f'far_{t}']['threshold']:.4f} sens {fmt_ci([e[f'far_{t}']['test']['intervals']['sensitivity'][i] for i in range(3)])} "
                f"FAR {e[f'far_{t}']['test']['false_accusation_rate']:.3f}"
                for t in ff["targets"])
            print(f"{n:28s} AUROC {e['auroc_test']:.3f}  {cells}")
        for t, rows in ff["mcnemar_sensitivity"].items():
            print(f"  McNemar on AI texts at {float(t):.0%}: " + "; ".join(
                f"{r['a']} vs {r['b']} Holm p={r['p_holm']:.2g}" for r in rows))
        print("TOPSIS at matched FAR:", {k: round(v, 3) for k, v in ff["topsis_at_far"].items()})
        print("Fuzzy at matched FAR:", {k: round(v, 3) for k, v in ff["fuzzy_at_far"].items()})

    head("SMAA-2 rank acceptability (first, second, third, fourth) and method agreement")
    sm = load(RESULTS_DIR / "smaa.json")
    if sm:
        for scenario, s in sm["scenarios"].items():
            print(f"{scenario}: " + "; ".join(
                f"{n} " + "/".join(f"{100 * v:.1f}" for v in b) for n, b in s["rank_acceptability"].items()))
            if "confidence_factor" in s:
                print("  confidence factors:", {n: round(v, 3) for n, v in s["confidence_factor"].items()})
                print("  central weights:", {n: {c: round(v, 2) for c, v in w.items()} if w else None
                                             for n, w in s["central_weights"].items()})
    ma = load(RESULTS_DIR / "method_agreement.json")
    if ma:
        for r in ma["rankings"]:
            print(f"  {r['weights']:8s} {r['method']:13s} tau {r['kendall_tau']:+.2f}  {' > '.join(r['ranking'])}")
        for k, w in ma["weights"].items():
            print(f"  weights {k}: " + ", ".join(f"{c} {v:.3f}" for c, v in w.items()))

    head("Table: held-out-domain recalibration (target FAR 5%)")
    rc = load(RESULTS_DIR / "recalibration.json")
    if rc:
        for domain, fold in rc["folds"].items():
            for n, r in fold.items():
                ks = "  ".join(f"{k}-shot {v['far_mean']:.3f}/{v['sens_mean']:.3f}" for k, v in r["k_shot"].items())
                print(f"{domain:10s} {n:20s} AUROC {r['auroc']:.3f}  FAR@0.5 {r['default']['false_accusation_rate']:.3f}  "
                      f"in-domain {r['in_domain']['false_accusation_rate']:.3f}  {ks}  best sens {r['oracle_sensitivity']:.3f}")

    head("Table: generalisation (held-out generator / domain)")
    gen = load(GENERALISATION)
    if gen:
        for f in gen["folds"]:
            cells = "  ".join(f"{n} {s['accuracy']:.3f}/{s['false_accusation_rate']:.3f}"
                              for n, s in f["scores"].items())
            extra = f"  TOPSIS {f['topsis_ranking']}" if "topsis_ranking" in f else ""
            print(f"{f['kind']:9s} {f['held_out']:12s} n={f['n_test']}  {cells}{extra}")


if __name__ == "__main__":
    main()
