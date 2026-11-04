"""Re-runs training and selection on several question-grouped splits, so the
reported accuracies and the selected model come with a spread rather than
resting on one split.

Per split, every candidate is retrained and its accuracy and false-accusation
rate are re-measured. Latency, size, LIME time and content share describe the
model type rather than the split, so they are taken from the main run's
decision_matrix.json (run benchmark.py first)."""

import argparse
import json
import shutil
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import weights as weighting
from data_prep import clean, grouped_split, strip_placeholders
from fuzzify import fuzzify
from metrics import evaluate, format_table
from paths import (DATASET_CSV, DECISION_MATRIX, REPEATED_SPLITS, ROOT,
                   ensure_dirs)
from topsis import fuzzy_topsis, topsis
from train import build_pipeline
from train_candidates import build_svm, build_xgboost

SEEDS = [1, 2, 3, 4, 5]   # the main run uses 42
SPLIT_METRICS = ("accuracy", "false_accusation_rate")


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


def rank(payload, val_scores):
    """TOPSIS and fuzzy TOPSIS with this split's quality measurements."""
    criteria, directions = payload["criteria"], payload["directions"]
    names = list(val_scores)
    values = [{**payload["models"][n]["crisp"], **val_scores[n]} for n in names]
    crisp = np.array([[v[c] for c in criteria] for v in values])
    fuzzy = np.array([[fuzzify(c, v[c]) for c in criteria] for v in values])
    cr = topsis(crisp, weighting.crisp_weights(criteria), directions)
    fz = fuzzy_topsis(fuzzy, weighting.fuzzy_weights(criteria), ["benefit"] * len(criteria))
    return [names[i] for i in cr["ranking"]], [names[i] for i in fz["ranking"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="skip DistilBERT (smoke test; it is then not ranked)")
    args = parser.parse_args()

    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    df = clean(pd.read_csv(DATASET_CSV))
    df = df.assign(text=df["text"].map(strip_placeholders))

    runs = []
    for seed in SEEDS:
        print(f"\n{'=' * 60}\nSplit seed {seed}\n{'=' * 60}")
        train_df, val_df, test_df = grouped_split(df, seed=seed)
        run = {"seed": seed, "val": {}, "test": {}}
        for name, pipeline in train_all(train_df, seed, not args.quick):
            for split, part in (("val", val_df), ("test", test_df)):
                m = evaluate(part["label"], pipeline.predict(part["text"].astype(str).tolist()))
                run[split][name] = {k: m[k] for k in SPLIT_METRICS}
            print(f"  {name:20s} test accuracy {run['test'][name]['accuracy']:.4f}  "
                  f"false accusations {run['test'][name]['false_accusation_rate']:.4f}")
        run["topsis_ranking"], run["fuzzy_ranking"] = rank(payload, run["val"])
        print(f"  TOPSIS: {' > '.join(run['topsis_ranking'])}")
        print(f"  Fuzzy:  {' > '.join(run['fuzzy_ranking'])}")
        runs.append(run)

    names = list(runs[0]["test"])
    summary = {}
    for n in names:
        acc = [r["test"][n]["accuracy"] for r in runs]
        far = [r["test"][n]["false_accusation_rate"] for r in runs]
        summary[n] = {
            "test_accuracy_mean": float(np.mean(acc)), "test_accuracy_sd": float(np.std(acc, ddof=1)),
            "test_far_mean": float(np.mean(far)), "test_far_sd": float(np.std(far, ddof=1)),
            "topsis_first": sum(r["topsis_ranking"][0] == n for r in runs),
            "fuzzy_first": sum(r["fuzzy_ranking"][0] == n for r in runs),
        }

    print(f"\n{'=' * 60}\nAcross {len(runs)} question-grouped splits\n{'=' * 60}")
    print(format_table(
        [[n, f"{s['test_accuracy_mean']:.4f} ± {s['test_accuracy_sd']:.4f}",
          f"{s['test_far_mean']:.4f} ± {s['test_far_sd']:.4f}",
          f"{s['topsis_first']}/{len(runs)}", f"{s['fuzzy_first']}/{len(runs)}"]
         for n, s in summary.items()],
        ["model", "test accuracy", "false accusation rate", "TOPSIS 1st", "fuzzy 1st"]))

    with open(REPEATED_SPLITS, "w") as fh:
        json.dump({"seeds": SEEDS, "quick": args.quick, "runs": runs,
                   "summary": summary}, fh, indent=2)
    print(f"\nSaved to {REPEATED_SPLITS}")


if __name__ == "__main__":
    main()
