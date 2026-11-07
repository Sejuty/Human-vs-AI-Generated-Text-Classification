"""Does the detector, and the choice between detectors, hold up on text the
models never saw during training?

Leave-one-generator-out: train on the source documents whose generation came
from five of the six chat models, test on the documents of the sixth (their
human text and that model's generation). Leave-one-domain-out does the same
with RAID's domains. Each source document belongs to one generator and one
domain, so training and test never share a document.

The classical candidates run on every fold. DistilBERT, at about ten minutes
per fine-tuning, runs on one generator fold and one domain fold
(DISTILBERT_FOLDS); on those folds the four candidates are also re-ranked with
TOPSIS, using the fold's sensitivity and false-accusation rate and the main
run's other criteria."""

import argparse
import json
import shutil
import warnings

warnings.filterwarnings("ignore")

import numpy as np

import weights as weighting
from data_prep import GENERATORS, load_dataset
from metrics import evaluate, format_table
from paths import DECISION_MATRIX, GENERALISATION, ROOT, ensure_dirs
from topsis import topsis
from train import build_pipeline
from train_candidates import build_svm, build_xgboost

DOMAIN_FOLDS = ["poetry", "abstracts", "reddit"]
DISTILBERT_FOLDS = {("generator", "gpt4"), ("domain", "poetry")}
CLASSICAL = (("LogisticRegression", build_pipeline), ("LinearSVM", build_svm),
             ("XGBoost", build_xgboost))


def folds(df):
    ai_generator = df[df["label"] == 1].set_index("question_id")["generator"]
    gen_of_row = df["question_id"].map(ai_generator)
    for g in GENERATORS:
        yield "generator", g, gen_of_row == g
    for d in DOMAIN_FOLDS:
        yield "domain", d, df["domain"] == d


def rank_fold(payload, scores):
    criteria, directions = payload["criteria"], payload["directions"]
    names = list(scores)
    crisp = np.array([[scores[n].get(c, payload["models"][n]["crisp"][c]) for c in criteria]
                      for n in names])
    result = topsis(crisp, weighting.crisp_weights(criteria), directions)
    return [names[i] for i in result["ranking"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="skip DistilBERT")
    args = parser.parse_args()

    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    df = load_dataset()

    results = []
    for kind, held_out, mask in folds(df):
        train_df, test_df = df[~mask], df[mask]
        assert not set(train_df["question_id"]) & set(test_df["question_id"])
        print(f"\n{'=' * 60}\nHeld-out {kind}: {held_out}  "
              f"(train {len(train_df)}, test {len(test_df)})\n{'=' * 60}")

        models = [(n, b().fit(train_df["text"], train_df["label"])) for n, b in CLASSICAL]
        with_bert = (kind, held_out) in DISTILBERT_FOLDS and not args.quick
        if with_bert:
            from advanced_model import TransformerPipeline
            from train_advanced import fine_tune
            out_dir = ROOT / ".cache" / f"distilbert_heldout_{held_out}"
            fine_tune(train_df, out_dir)
            models.append(("DistilBERT", TransformerPipeline(out_dir)))

        scores = {}
        for name, pipeline in models:
            m = evaluate(test_df["label"].values,
                         pipeline.predict(test_df["text"].astype(str).tolist()))
            scores[name] = {k: m[k] for k in ("accuracy", "sensitivity", "false_accusation_rate")}
            print(f"  {name:20s} acc {m['accuracy']:.4f}  sens {m['sensitivity']:.4f}  "
                  f"FAR {m['false_accusation_rate']:.4f}")

        fold = {"kind": kind, "held_out": held_out, "n_train": len(train_df),
                "n_test": len(test_df), "scores": scores}
        if with_bert:
            fold["topsis_ranking"] = rank_fold(payload, scores)
            print(f"  TOPSIS with held-out quality: {' > '.join(fold['topsis_ranking'])}")
            shutil.rmtree(out_dir, ignore_errors=True)
        results.append(fold)

    print(f"\n{'=' * 60}\nSummary (accuracy / false-accusation rate)\n{'=' * 60}")
    names = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]
    print(format_table(
        [[f"{r['kind']}: {r['held_out']}"] +
         [f"{r['scores'][n]['accuracy']:.3f} / {r['scores'][n]['false_accusation_rate']:.3f}"
          if n in r["scores"] else "--" for n in names] for r in results],
        ["held out"] + names))

    with open(GENERALISATION, "w") as fh:
        json.dump({"folds": results, "quick": args.quick}, fh, indent=2)
    print(f"\nSaved to {GENERALISATION}")


if __name__ == "__main__":
    main()
