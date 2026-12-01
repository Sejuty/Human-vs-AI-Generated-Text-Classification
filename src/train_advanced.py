"""Fine-tunes DistilBERT on the Human-vs-AI task (0 = human, 1 = AI)."""

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from advanced_model import MAX_LENGTH, TransformerPipeline, pick_device
from metrics import confusion, evaluate

import json
import shutil

from paths import (DISTILBERT_DIR, ROOT, SEED_SPREAD, TEST_CSV, TRAINER_CACHE,
                   TRAIN_CSV, VAL_CSV, ensure_dirs)

BASE_MODEL = "distilbert-base-uncased"
SEED = 42
# Extra fine-tuning seeds on the main split, to report how much of
# DistilBERT's result is seed noise. The SEED model is the one benchmarked.
EXTRA_SEEDS = (43, 44)


class TextDataset(torch.utils.data.Dataset):
    """Wraps pre-tokenised encodings plus labels in the item-dict format
    Trainer expects."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item


def fine_tune(train_df, out_dir, seed=SEED):
    """Fine-tune DistilBERT on train_df and save model + tokenizer to out_dir."""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2
    )

    def encode(texts):
        return tokenizer(
            [str(t) for t in texts],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )

    train_ds = TextDataset(encode(train_df["text"]), train_df["label"])

    args = TrainingArguments(
        output_dir=str(TRAINER_CACHE),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        seed=seed,
        logging_steps=50,
        save_strategy="no",     # only the final model is needed
        report_to="none",       # no wandb/tensorboard side effects
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds)

    print("\nFine-tuning DistilBERT...")
    trainer.train()

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\nModel saved to {out_dir}")


def main():
    print(f"Device: {pick_device()}")
    ensure_dirs()
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    print(f"Train: {len(train_df)} rows | Validation: {len(val_df)} rows")

    fine_tune(train_df, DISTILBERT_DIR)

    # Evaluate through the same wrapper the demo and LIME will use.
    print("\nEvaluating...")
    pipeline = TransformerPipeline(DISTILBERT_DIR)
    predictions = pipeline.predict(val_df["text"].tolist())
    y_true = val_df["label"].values

    scores = evaluate(y_true, predictions)
    print(f"\nAccuracy:    {scores['accuracy']:.4f}")
    print(f"F1:          {scores['f1']:.4f}")
    print(f"Sensitivity: {scores['sensitivity']:.4f}  (recall of AI class)")
    print(f"Specificity: {scores['specificity']:.4f}  (recall of human class)")

    print("\nConfusion matrix (rows=true, columns=predicted; order = [human, ai]):")
    cm = pd.DataFrame(
        confusion(y_true, predictions),
        index=["human", "ai"],
        columns=["human", "ai"],
    )
    print(cm)

    # ---- Seed spread ------------------------------------------------------
    test_df = pd.read_csv(TEST_CSV)
    spread = {SEED: seed_scores(pipeline, val_df, test_df)}
    for seed in EXTRA_SEEDS:
        out_dir = ROOT / ".cache" / f"distilbert_seed{seed}"
        fine_tune(train_df, out_dir, seed=seed)
        spread[seed] = seed_scores(TransformerPipeline(out_dir), val_df, test_df)
        shutil.rmtree(out_dir, ignore_errors=True)

    print("\nSeed spread (validation / test):")
    for seed, s in spread.items():
        print(f"  seed {seed}: val acc {s['val']['accuracy']:.4f}  test acc "
              f"{s['test']['accuracy']:.4f}  test FAR {s['test']['false_accusation_rate']:.4f}")
    with open(SEED_SPREAD, "w") as fh:
        json.dump({str(k): v for k, v in spread.items()}, fh, indent=2)
    print(f"Saved to {SEED_SPREAD}")


def seed_scores(pipeline, val_df, test_df):
    out = {}
    for split, part in (("val", val_df), ("test", test_df)):
        m = evaluate(part["label"].values, pipeline.predict(part["text"].tolist()))
        out[split] = {k: m[k] for k in ("accuracy", "sensitivity", "false_accusation_rate")}
    return out


if __name__ == "__main__":
    main()
