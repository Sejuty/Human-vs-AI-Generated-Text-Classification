"""Is the false-accusation rate on an unseen domain a threshold problem or a
ranking problem, and can a handful of the new domain's human texts fix it?

For each held-out domain (the three of generalisation.py), every candidate is
trained on the other domains' source documents, with 20% of them (grouped by
source document) kept back to fit thresholds in-domain. On the held-out
domain it is then evaluated at:

  default    the 0.5 threshold;
  in-domain  the threshold that flags 5% of the in-domain held-back human texts;
  k-shot     the threshold that flags at most 5% of k human texts drawn from
             the held-out domain (k = 5, 10, 20, 50; the documents drawn, and
             their paired generations, are removed from the evaluation; 50
             random draws per k). Only human texts are needed: no labels for
             AI text and no annotation, as in MAGE's boundary refinement;
  oracle     the best sensitivity at a 5% false-accusation rate on the
             held-out domain itself, with its AUROC. This bounds what any
             threshold can reach: if AUROC is high, the failure is the
             threshold; if it is low, the model cannot separate the domain.

DistilBERT is fine-tuned on the abstracts and poetry folds (about ten
minutes each); --quick skips it."""

import argparse
import json
import shutil
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from data_prep import load_dataset
from fixed_far import at_threshold, fit_threshold, oracle_tpr
from generalisation import CLASSICAL, DOMAIN_FOLDS
from metrics import format_table
from paths import RESULTS_DIR, ROOT, ensure_dirs

RECALIBRATION = RESULTS_DIR / "recalibration.json"
TARGET = 0.05
SHOTS = (5, 10, 20, 50)
DRAWS = 50
DISTILBERT_DOMAINS = {"abstracts", "poetry"}


def k_shot(y, scores, groups, k, rng):
    """Mean and sd of FAR and sensitivity on the held-out domain over DRAWS
    thresholds, each fitted on k of its human texts."""
    human_idx = np.flatnonzero(y == 0)
    far, sens = [], []
    for _ in range(DRAWS):
        shots = rng.choice(human_idx, size=k, replace=False)
        t = fit_threshold(scores[shots], TARGET)
        keep = ~np.isin(groups, groups[shots])
        _, m = at_threshold(y[keep], scores[keep], t)
        far.append(m["false_accusation_rate"])
        sens.append(m["sensitivity"])
    return {"far_mean": float(np.mean(far)), "far_sd": float(np.std(far, ddof=1)),
            "sens_mean": float(np.mean(sens)), "sens_sd": float(np.std(sens, ddof=1))}


def evaluate_fold(name, pipeline, cal_df, test_df, rng):
    cal_scores = pipeline.predict_proba(cal_df["text"].astype(str).tolist())[:, 1]
    scores = pipeline.predict_proba(test_df["text"].astype(str).tolist())[:, 1]
    y, groups = test_df["label"].values, test_df["question_id"].values
    t_in = fit_threshold(cal_scores[cal_df["label"].values == 0], TARGET)
    _, default = at_threshold(y, scores, 0.5)
    _, in_domain = at_threshold(y, scores, t_in)
    row = {
        "auroc": float(roc_auc_score(y, scores)),
        "default": {k: default[k] for k in ("sensitivity", "false_accusation_rate")},
        "in_domain": {"threshold": t_in, **{k: in_domain[k] for k in ("sensitivity", "false_accusation_rate")}},
        "oracle_sensitivity": oracle_tpr(y, scores, TARGET),
        "k_shot": {str(k): k_shot(y, scores, groups, k, rng) for k in SHOTS},
    }
    print(f"  {name:20s} AUROC {row['auroc']:.3f}  FAR 0.5 {default['false_accusation_rate']:.3f}  "
          f"in-domain {in_domain['false_accusation_rate']:.3f}  "
          f"10-shot {row['k_shot']['10']['far_mean']:.3f}  "
          f"oracle sens {row['oracle_sensitivity']:.3f}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="skip DistilBERT")
    args = parser.parse_args()

    ensure_dirs()
    df = load_dataset()
    rng = np.random.default_rng(0)
    results = {"target": TARGET, "shots": list(SHOTS), "draws": DRAWS, "folds": {}}

    for domain in DOMAIN_FOLDS:
        mask = (df["domain"] == domain).values
        rest, test_df = df[~mask], df[mask]
        fit_idx, cal_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                                .split(rest, groups=rest["question_id"]))
        fit_df, cal_df = rest.iloc[fit_idx], rest.iloc[cal_idx]
        assert not set(fit_df["question_id"]) & set(test_df["question_id"])
        print(f"\nHeld-out domain: {domain}  (fit {len(fit_df)}, calibrate {len(cal_df)}, test {len(test_df)})")

        fold = {}
        for name, build in CLASSICAL:
            pipeline = build().fit(fit_df["text"], fit_df["label"])
            fold[name] = evaluate_fold(name, pipeline, cal_df, test_df, rng)
        if domain in DISTILBERT_DOMAINS and not args.quick:
            from advanced_model import TransformerPipeline
            from train_advanced import fine_tune
            out_dir = ROOT / ".cache" / f"distilbert_recal_{domain}"
            fine_tune(fit_df, out_dir)
            fold["DistilBERT"] = evaluate_fold("DistilBERT", TransformerPipeline(out_dir),
                                               cal_df, test_df, rng)
            shutil.rmtree(out_dir, ignore_errors=True)
        results["folds"][domain] = fold

    print(f"\n{'=' * 60}\nFalse-accusation rate on the held-out domain (target {TARGET:.0%})\n{'=' * 60}")
    rows = []
    for domain, fold in results["folds"].items():
        for name, r in fold.items():
            ks = r["k_shot"]
            rows.append([domain, name, f"{r['auroc']:.3f}",
                         f"{r['default']['false_accusation_rate']:.3f}",
                         f"{r['in_domain']['false_accusation_rate']:.3f}"]
                        + [f"{ks[str(k)]['far_mean']:.3f}/{ks[str(k)]['sens_mean']:.3f}" for k in SHOTS]
                        + [f"{r['oracle_sensitivity']:.3f}"])
    print(format_table(rows, ["domain", "model", "AUROC", "FAR @0.5", "FAR in-dom."]
                       + [f"{k}-shot FAR/sens" for k in SHOTS] + ["oracle sens"]))

    with open(RECALIBRATION, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nSaved to {RECALIBRATION}")


if __name__ == "__main__":
    main()
