"""Builds the Human-vs-AI text dataset from HC3 (Hello-SimpleAI/HC3)."""

import argparse
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from paths import DATASET_CSV, TEST_CSV, TRAIN_CSV, VAL_CSV, ensure_dirs

SAMPLES_PER_CLASS = 1500

# HC3 replaced links in human answers with URL_n; AI answers have none, so
# the token leaks the label (12.9% of human rows vs 0.1% of AI).
PLACEHOLDER_RE = re.compile(r"\s*\bURL_\d+\b\s*")


def strip_placeholders(text):
    """Remove URL_n placeholders, leaving non-matching text byte-identical."""
    if not PLACEHOLDER_RE.search(text):
        return text
    return PLACEHOLDER_RE.sub(" ", text).strip()


def load_raw():
    """Load HC3's "all" subset (every source combined) from Hugging Face.

    Only that one file: loading the repo without a subset name concatenates
    "all" with each per-source subset, so every answer appears twice."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Hello-SimpleAI/HC3", "all/train/0000.parquet",
                           repo_type="dataset", revision="refs/convert/parquet")
    rows = pd.read_parquet(path).to_dict("records")
    for row in rows:  # parquet list columns arrive as numpy arrays
        row["human_answers"] = list(row["human_answers"])
        row["chatgpt_answers"] = list(row["chatgpt_answers"])
    return rows


def flatten_to_rows(hc3_train):
    """Each HC3 row bundles a question with a list of human answers and a list
    of chatgpt answers. The question is kept so the split can be grouped by it."""
    rows = []
    for row in hc3_train:
        for label, key in ((0, "human_answers"), (1, "chatgpt_answers")):
            rows.extend({"text": t, "label": label, "question": row["question"]}
                        for t in row[key])
    df = pd.DataFrame(rows)
    df["question_id"] = pd.factorize(df.pop("question"))[0]
    return df


def attach_question_ids(df):
    """Recover the source question of each row of an existing dataset.csv by
    matching its (stripped) text against HC3, so the archived sample is kept
    and only the split changes."""
    lookup = {}
    for row in load_raw():
        for t in row["human_answers"] + row["chatgpt_answers"]:
            lookup.setdefault(str(t).strip(), row["question"])
    questions = df["text"].map(lookup)
    missing = int(questions.isna().sum())
    if missing:
        raise SystemExit(f"{missing} rows of {DATASET_CSV} have no match in HC3")
    return df.assign(question_id=pd.factorize(questions)[0])


def grouped_split(df, seed=42):
    """Train/val/test of ~64/16/20%, stratified by label and grouped by
    question, so no question contributes answers to two splits."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(folds.split(df, df["label"], df["question_id"]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    train_idx, val_idx = next(folds.split(rest, rest["label"], rest["question_id"]))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(a["question_id"]) & set(b["question_id"]), "question leaked across splits"
    return train, val, test


def clean(df):
    """Strip whitespace and drop empty/null text rows."""
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.dropna(subset=["text", "label"])
    return df


def sample_balanced(df, n_per_class=SAMPLES_PER_CLASS):
    """Randomly sample n_per_class rows from each label, then shuffle."""
    parts = []
    for label, group in df.groupby("label"):
        n = min(n_per_class, len(group))
        parts.append(group.sample(n=n, random_state=42))
    balanced_df = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dataset", action="store_true",
                        help="rebuild the splits from the existing dataset.csv "
                             "instead of re-downloading HC3")
    args = parser.parse_args()

    ensure_dirs()

    if args.from_dataset:
        # Re-downloading risks a different Hub revision reshuffling the
        # sample, which would change which rows land in train vs test.
        df = clean(pd.read_csv(DATASET_CSV))
        print(f"Loaded {len(df)} rows from {DATASET_CSV}")
        if "question_id" not in df:
            print("No question_id column: matching rows against HC3 (one-time download)...")
            df = attach_question_ids(df)
            df.to_csv(DATASET_CSV, index=False, encoding="utf-8")
            print(f"Added question_id to {DATASET_CSV}")
    else:
        print("Loading HC3 dataset from Hugging Face...")
        df = clean(flatten_to_rows(load_raw()))

        print("Class counts before sampling:")
        print(df["label"].value_counts())

        df = sample_balanced(df)

        print("\nClass counts after sampling:")
        print(df["label"].value_counts())

        df.to_csv(DATASET_CSV, index=False, encoding="utf-8")
        print(f"\nSaved {len(df)} rows to {DATASET_CSV}")

    # Applied after dataset.csv is written so it stays the raw archive.
    scrubbed = df["text"].map(strip_placeholders)
    print(f"Stripped URL_n from {(scrubbed != df['text']).sum()} rows")
    df = df.assign(text=scrubbed)

    print(f"{df['question_id'].nunique()} distinct questions")
    for part, path in zip(grouped_split(df), (TRAIN_CSV, VAL_CSV, TEST_CSV)):
        part.to_csv(path, index=False, encoding="utf-8")
        print(f"{path.stem:5s}: {len(part)} rows, {part['label'].mean() * 100:.1f}% AI -> {path}")


if __name__ == "__main__":
    main()
