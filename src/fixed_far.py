"""Compares the detectors at the same false-accusation rate instead of at the
default 0.5 threshold, so that a difference in false accusations cannot come
from where the threshold happens to sit.

For each candidate and each target rate (1% and 5%), the threshold is fitted
on the validation split's human texts: the smallest P(AI) cut-off that flags
no more than the target share of them. The threshold is then applied unchanged
to the test split, which reports the sensitivity and the false-accusation rate
actually reached. On the test split's AI texts, paired exact McNemar tests
(Holm-adjusted) compare the candidates' sensitivity at each target.

AUROC and the test-optimal sensitivity at each rate (threshold read off the
test ROC curve, as RAID and Tufts et al. report) are given for reference.

Finally TOPSIS and fuzzy TOPSIS are re-run with each candidate's sensitivity
and false-accusation rate at the fitted 5% threshold on the validation split,
and every other criterion taken from the main run's decision_matrix.json (run
benchmark.py first). Faithfulness is still measured relative to the 0.5
threshold, so it is carried over unchanged."""

import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import weights as weighting
from benchmark import load_models
from fuzzify import fuzzy_directions, measured_tfn
from metrics import bootstrap_ci, evaluate, format_table, mcnemar_holm
from paths import DECISION_MATRIX, RESULTS_DIR, TEST_CSV, VAL_CSV, ensure_dirs
from topsis import fuzzy_topsis, topsis

FIXED_FAR = RESULTS_DIR / "fixed_far.json"
TARGETS = (0.01, 0.05)
RANK_TARGET = 0.05
CANDIDATES = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]


def fit_threshold(human_scores, target):
    """Smallest cut-off t with mean(human_scores > t) <= target; texts with
    P(AI) > t are flagged as AI."""
    t = float(np.quantile(human_scores, 1.0 - target, method="higher"))
    assert np.mean(human_scores > t) <= target + 1e-12
    return t


def at_threshold(y, scores, t):
    """Predictions, point metrics and bootstrap intervals at cut-off t."""
    pred = (scores > t).astype(int)
    m = evaluate(y, pred)
    return pred, {
        "sensitivity": m["sensitivity"],
        "false_accusation_rate": m["false_accusation_rate"],
        "accuracy": m["accuracy"],
        "intervals": {k: list(bootstrap_ci(y, pred, k))
                      for k in ("sensitivity", "false_accusation_rate")},
    }


def oracle_tpr(y, scores, target):
    """Best sensitivity reachable on this split at FAR <= target."""
    fpr, tpr, _ = roc_curve(y, scores)
    return float(tpr[fpr <= target].max())


def rank(payload, records):
    """TOPSIS and fuzzy TOPSIS with the threshold-matched quality criteria."""
    criteria, directions = payload["criteria"], payload["directions"]
    names = list(records)
    crisp = np.array([[records[n][0][c] for c in criteria] for n in names])
    fuzzy = np.array([[measured_tfn(c, *records[n]) for c in criteria] for n in names])
    cr = topsis(crisp, weighting.crisp_weights(criteria), directions)
    fz = fuzzy_topsis(fuzzy, weighting.fuzzy_weights(criteria), fuzzy_directions(criteria))
    return ({names[i]: float(cr["closeness"][i]) for i in cr["ranking"]},
            {names[i]: float(fz["closeness"][i]) for i in fz["ranking"]})


def main():
    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    val = pd.read_csv(VAL_CSV, keep_default_na=False)
    test = pd.read_csv(TEST_CSV, keep_default_na=False)
    y_val, y_test = val["label"].values, test["label"].values

    probs = {}
    for name, pipeline, _ in load_models():
        print(f"scoring {name}")
        probs[name] = {
            "val": pipeline.predict_proba(val["text"].astype(str).tolist())[:, 1],
            "test": pipeline.predict_proba(test["text"].astype(str).tolist())[:, 1],
        }

    results = {"targets": list(TARGETS), "models": {}}
    test_preds = {t: {} for t in TARGETS}
    for name, p in probs.items():
        entry = {"auroc_test": float(roc_auc_score(y_test, p["test"])),
                 "default_0.5": at_threshold(y_test, p["test"], 0.5)[1]}
        for target in TARGETS:
            t = fit_threshold(p["val"][y_val == 0], target)
            _, on_val = at_threshold(y_val, p["val"], t)
            pred, on_test = at_threshold(y_test, p["test"], t)
            test_preds[target][name] = pred
            entry[f"far_{target}"] = {"threshold": t, "val": on_val, "test": on_test,
                                     "oracle_test_sensitivity": oracle_tpr(y_test, p["test"], target)}
        results["models"][name] = entry

    # Paired sensitivity comparison on the test AI texts, per target.
    ai = y_test == 1
    results["mcnemar_sensitivity"] = {
        str(target): mcnemar_holm(y_test[ai], {n: test_preds[target][n][ai]
                                               for n in CANDIDATES if n in test_preds[target]})
        for target in TARGETS}

    # Re-rank with the threshold-matched sensitivity and FAR on validation.
    records = {}
    for name in CANDIDATES:
        if name not in results["models"]:
            continue
        main_model = payload["models"][name]
        crisp, intervals = dict(main_model["crisp"]), dict(main_model["intervals"])
        on_val = results["models"][name][f"far_{RANK_TARGET}"]["val"]
        for k in ("sensitivity", "false_accusation_rate"):
            crisp[k], intervals[k] = on_val[k], on_val["intervals"][k]
        records[name] = (crisp, intervals)
    results["topsis_at_far"], results["fuzzy_at_far"] = rank(payload, records)
    results["rank_target"] = RANK_TARGET

    # Console summary.
    for target in TARGETS:
        print(f"\nThreshold fitted for FAR <= {target:.0%} on validation human texts; test split:")
        print(format_table(
            [[n, f"{e[f'far_{target}']['threshold']:.4f}",
              f"{e[f'far_{target}']['val']['false_accusation_rate']:.3f}",
              "{:.3f} [{:.3f}, {:.3f}]".format(*[e[f'far_{target}']['test']['intervals']['sensitivity'][i] for i in (1, 0, 2)]),
              "{:.3f} [{:.3f}, {:.3f}]".format(*[e[f'far_{target}']['test']['intervals']['false_accusation_rate'][i] for i in (1, 0, 2)]),
              f"{e[f'far_{target}']['oracle_test_sensitivity']:.3f}"]
             for n, e in results["models"].items()],
            ["model", "threshold", "val FAR", "test sensitivity", "test FAR", "oracle sens."]))
        print("  McNemar on test AI texts (sensitivity), Holm-adjusted:")
        for r in results["mcnemar_sensitivity"][str(target)]:
            print(f"    {r['a']} vs {r['b']}: {r['b_count']}/{r['c_count']}  p={r['p']:.3g}  "
                  f"Holm p={r['p_holm']:.3g}  {'sig.' if r['significant_holm'] else '--'}")
    print("\nAUROC (test): " + ", ".join(f"{n} {e['auroc_test']:.3f}" for n, e in results["models"].items()))
    print(f"TOPSIS at FAR {RANK_TARGET:.0%}: " + " > ".join(f"{n} ({c:.3f})" for n, c in results["topsis_at_far"].items()))
    print(f"Fuzzy  at FAR {RANK_TARGET:.0%}: " + " > ".join(f"{n} ({c:.3f})" for n, c in results["fuzzy_at_far"].items()))

    results["probabilities"] = {n: {s: [round(float(v), 6) for v in p[s]] for s in p}
                                for n, p in probs.items()}
    with open(FIXED_FAR, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nSaved to {FIXED_FAR}")


if __name__ == "__main__":
    main()
