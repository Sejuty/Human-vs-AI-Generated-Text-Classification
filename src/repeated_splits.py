"""Re-runs training and selection on several source-grouped splits, so the
reported results and the selected model come with a spread rather than
resting on one split, and model differences can be tested across splits.

Per split, every candidate is retrained, and sensitivity, false-accusation
rate and accuracy are re-measured on that split's validation and test sets.
Faithfulness and stability are re-measured on 20 validation texts for the
classical models; for DistilBERT, at about 14 s per explanation, they and
the cost criteria (latency, size, LIME time) are taken from the main run's
decision_matrix.json (run benchmark.py first).

Differences between candidates are tested with Nadeau and Bengio's corrected
resampled t-test over the splits, Holm-corrected across pairs."""

import argparse
import json
import random
import shutil
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import weights as weighting
from data_prep import grouped_split, load_dataset
from fuzzify import fuzzy_directions, measured_tfn
from metrics import bootstrap_ci, bootstrap_mean_ci, evaluate, format_table
from paths import DECISION_MATRIX, REPEATED_SPLITS, ROOT, ensure_dirs
from stats import pairwise_corrected_tests
from topsis import fuzzy_topsis, topsis
from train import build_pipeline
from train_candidates import build_svm, build_xgboost

SEEDS = list(range(1, 11))   # the main run uses 42
SPLIT_METRICS = ("accuracy", "sensitivity", "false_accusation_rate")
QUALITY = ["sensitivity", "false_accusation_rate", "faithfulness", "stability"]
EXPLAIN_TEXTS = 20


def train_all(train_df, seed, with_transformer):
    """Fit every candidate on train_df; yields (name, fitted pipeline)."""
    for name, build in (("LogisticRegression", build_pipeline),
                        ("LinearSVM", build_svm), ("XGBoost", build_xgboost)):
        yield name, build().fit(train_df["text"], train_df["label"])
    if with_transformer:
        from advanced_model import TransformerPipeline
        from train_advanced import fine_tune
        out_dir = ROOT / ".cache" / f"distilbert_split{seed}"
        fine_tune(train_df, out_dir, seed=seed)
        yield "DistilBERT", TransformerPipeline(out_dir)
        shutil.rmtree(out_dir, ignore_errors=True)


def explanation_criteria(pipeline, texts):
    """Faithfulness and stability on a small sample, as in benchmark.py."""
    from explain import deletion_test, explain_text, explanation_stability

    rng = random.Random(0)
    excess, jaccard = [], []
    for text in texts:
        weights = explain_text(text, pipeline=pipeline)
        proba = pipeline.predict_proba([text])[0]
        predicted = int(np.argmax(proba))
        result = deletion_test(pipeline, text, weights, predicted,
                               float(proba[predicted]), rng)
        if result is not None:
            excess.append(result["excess_margin_share"])
        _, _, j = explanation_stability(pipeline, text)
        jaccard.append(float(np.mean(j)))
    return bootstrap_mean_ci(excess), bootstrap_mean_ci(jaccard)


def split_record(payload, name, val_df, predictions, explained):
    """This split's criteria for one model: re-measured where possible, the
    main run's values otherwise."""
    main = payload["models"][name]
    crisp, intervals = dict(main["crisp"]), dict(main["intervals"])
    y = val_df["label"].values
    for m in ("sensitivity", "false_accusation_rate"):
        lo, mid, hi = bootstrap_ci(y, predictions, m)
        crisp[m], intervals[m] = mid, [lo, mid, hi]
    if explained is not None:
        faith, stab = explained
        crisp["faithfulness"], intervals["faithfulness"] = faith[1], list(faith)
        crisp["stability"], intervals["stability"] = stab[1], list(stab)
    return crisp, intervals


def rank(payload, records):
    """TOPSIS and fuzzy TOPSIS on this split's criteria, plus the winner when
    all weight is on the quality criteria."""
    criteria, directions = payload["criteria"], payload["directions"]
    names = list(records)
    crisp = np.array([[records[n][0][c] for c in criteria] for n in names])
    fuzzy = np.array([[measured_tfn(c, *records[n]) for c in criteria] for n in names])
    w = weighting.crisp_weights(criteria)
    cr = topsis(crisp, w, directions)
    fz = fuzzy_topsis(fuzzy, weighting.fuzzy_weights(criteria), fuzzy_directions(criteria))
    quality_only = np.where([c in QUALITY for c in criteria], w, 0.0)
    q = topsis(crisp, quality_only, directions)
    return ([names[i] for i in cr["ranking"]], [names[i] for i in fz["ranking"]],
            names[int(q["ranking"][0])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="skip DistilBERT (smoke test; it is then not ranked)")
    parser.add_argument("--splits", type=int, default=len(SEEDS),
                        help="number of re-drawn splits (default 10)")
    args = parser.parse_args()

    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    df = load_dataset()

    runs = []
    for seed in SEEDS[:args.splits]:
        print(f"\n{'=' * 60}\nSplit seed {seed}\n{'=' * 60}")
        train_df, val_df, test_df = grouped_split(df, seed=seed)
        run = {"seed": seed, "n_train": len(train_df), "n_test": len(test_df),
               "val": {}, "test": {}}
        records = {}
        explain_texts = val_df["text"].astype(str).tolist()[:EXPLAIN_TEXTS]
        for name, pipeline in train_all(train_df, seed, not args.quick):
            preds = {}
            for split, part in (("val", val_df), ("test", test_df)):
                preds[split] = pipeline.predict(part["text"].astype(str).tolist())
                m = evaluate(part["label"], preds[split])
                run[split][name] = {k: m[k] for k in SPLIT_METRICS}
            explained = (None if name == "DistilBERT"
                         else explanation_criteria(pipeline, explain_texts))
            records[name] = split_record(payload, name, val_df, preds["val"], explained)
            run["val"][name].update({c: records[name][0][c]
                                     for c in ("faithfulness", "stability")})
            t = run["test"][name]
            print(f"  {name:20s} test acc {t['accuracy']:.4f}  sens {t['sensitivity']:.4f}  "
                  f"FAR {t['false_accusation_rate']:.4f}  faith {records[name][0]['faithfulness']:+.3f}  "
                  f"stab {records[name][0]['stability']:.3f}")
        run["topsis_ranking"], run["fuzzy_ranking"], run["quality_only_winner"] = rank(payload, records)
        print(f"  TOPSIS: {' > '.join(run['topsis_ranking'])}")
        print(f"  Fuzzy:  {' > '.join(run['fuzzy_ranking'])}")
        print(f"  All weight on quality: {run['quality_only_winner']}")
        runs.append(run)

    names = list(runs[0]["test"])
    summary = {}
    for n in names:
        entry = {}
        for m in SPLIT_METRICS:
            vals = [r["test"][n][m] for r in runs]
            entry[f"test_{m}_mean"] = float(np.mean(vals))
            entry[f"test_{m}_sd"] = float(np.std(vals, ddof=1))
        entry.update({
            "topsis_first": sum(r["topsis_ranking"][0] == n for r in runs),
            "fuzzy_first": sum(r["fuzzy_ranking"][0] == n for r in runs),
            "quality_only_first": sum(r["quality_only_winner"] == n for r in runs),
        })
        summary[n] = entry

    # Corrected resampled t-tests across splits, Holm-corrected per metric.
    n_train = float(np.mean([r["n_train"] for r in runs]))
    n_test = float(np.mean([r["n_test"] for r in runs]))
    tests = {m: pairwise_corrected_tests({n: [r["test"][n][m] for r in runs] for n in names},
                                         n_train, n_test)
             for m in SPLIT_METRICS}

    print(f"\n{'=' * 60}\nAcross {len(runs)} source-grouped splits\n{'=' * 60}")
    print(format_table(
        [[n, f"{s['test_accuracy_mean']:.4f} ± {s['test_accuracy_sd']:.4f}",
          f"{s['test_sensitivity_mean']:.4f} ± {s['test_sensitivity_sd']:.4f}",
          f"{s['test_false_accusation_rate_mean']:.4f} ± {s['test_false_accusation_rate_sd']:.4f}",
          f"{s['topsis_first']}/{len(runs)}", f"{s['fuzzy_first']}/{len(runs)}",
          f"{s['quality_only_first']}/{len(runs)}"]
         for n, s in summary.items()],
        ["model", "test accuracy", "sensitivity", "false accusation rate",
         "TOPSIS 1st", "fuzzy 1st", "quality-only 1st"]))
    for m, rows in tests.items():
        print(f"\nCorrected resampled t-test, {m} (Holm-adjusted):")
        print(format_table(
            [[f"{r['a']} vs {r['b']}", f"{r['mean_diff']:+.4f}", f"{r['t']:.2f}",
              f"{r['p']:.3g}", f"{r['p_holm']:.3g}", "yes" if r["significant_holm"] else "no"]
             for r in rows],
            ["comparison", "mean diff", "t", "p", "Holm p", "significant"]))

    with open(REPEATED_SPLITS, "w") as fh:
        json.dump({"seeds": SEEDS[:args.splits], "quick": args.quick, "runs": runs,
                   "summary": summary, "tests": tests,
                   "n_train": n_train, "n_test": n_test}, fh, indent=2)
    print(f"\nSaved to {REPEATED_SPLITS}")


if __name__ == "__main__":
    main()
