"""Builds the Human-vs-AI text dataset from RAID (Dugan et al., ACL 2024).

RAID pairs every human-written document with machine generations prompted by
that document's title, and records the link as `source_id`. The sample drawn
here keeps that pairing: each source document contributes exactly one human
text and exactly one generation, so topic is matched between the classes by
construction. Documents are stratified across RAID's eight domains and the
generations rotate across six chat models.

dataset.csv keeps the raw text. Every split is written after `prepare_texts`,
which normalises formatting and trims to a common length, so neither can
carry the label."""

import argparse
import re
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from paths import (DATASET_CSV, RAID_RAW_CSV, RAID_URL, TEST_CSV, TRAIN_CSV,
                   VAL_CSV, ensure_dirs)

N_PAIRS = 1500          # 3000 rows, the size the rest of the pipeline is costed for
MAX_WORDS = 200         # common length window; 98% then fit DistilBERT's 320 tokens
MIN_WORDS = 50          # shorter texts carry too little to classify or explain
MIN_DISTINCT = 30       # distinct words within the trimmed window
SEED = 42

# Chat-tuned generators: the kind of model a student or writer would use.
GENERATORS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat",
              "cohere-chat"]
DOMAINS = ["abstracts", "books", "news", "poetry", "recipes", "reddit",
           "reviews", "wiki"]

# ---------------------------------------------------------------------------
# Formatting normalisation

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "})
_WHITESPACE = re.compile(r"\s+")
# "do n't", "it 's": tokenised contractions, as in several human-text corpora.
_SPLIT_CONTRACTION = re.compile(r"(\w) (n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
_SPACE_BEFORE_PUNCT = re.compile(r" ([.,!?;:%)\]}])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[{]) ")


def normalise(text):
    """Remove formatting conventions that identify a source rather than an
    author: line wrapping and other whitespace, tokenised contractions,
    spaces before punctuation, and typographic quotes and dashes."""
    t = str(text).translate(_QUOTES).replace("…", "...")
    t = _WHITESPACE.sub(" ", t)
    t = _SPLIT_CONTRACTION.sub(r"\1\2", t)
    t = _SPACE_BEFORE_PUNCT.sub(r"\1", t)
    t = _SPACE_AFTER_OPEN.sub(r"\1", t)
    return t.strip()


def trim(text, max_words=MAX_WORDS):
    """The first max_words words, so length cannot separate the classes."""
    words = text.split(" ")
    return " ".join(words[:max_words])


def prepare_texts(df):
    """What every split sees: normalised, then trimmed."""
    return df.assign(text=df["text"].map(lambda t: trim(normalise(t))))


# ---------------------------------------------------------------------------
# Loading and sampling

def download_raid():
    """Fetch RAID's training split without adversarial attacks, once."""
    if RAID_RAW_CSV.exists():
        return
    RAID_RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {RAID_URL} (about 800 MB)...")
    subprocess.run(["curl", "-L", "--fail", "-o", str(RAID_RAW_CSV), RAID_URL],
                   check=True)


def load_raid():
    """Human documents and their chat-model generations, unattacked."""
    download_raid()
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty",
            "attack", "domain", "generation"]
    df = pd.read_csv(RAID_RAW_CSV, usecols=cols, dtype=str, keep_default_na=False)
    df = df[df["attack"] == "none"]
    if "human" not in set(df["model"]):
        raise SystemExit("RAID file has no rows with model == 'human'")
    return df.drop(columns="attack")


_WORD = re.compile(r"[A-Za-z]{2,}")


def eligible(df):
    """Rows usable in the sample: long enough, made of enough distinct words
    to explain (this drops e.g. a Reddit post written in Morse code and a
    poem repeating one phrase), and not duplicated anywhere."""
    norm = df["generation"].map(normalise)
    words = norm.map(lambda t: len(t.split(" ")))
    distinct = norm.map(lambda t: len({w.lower() for w in _WORD.findall(trim(t))}))
    df = df[(words >= MIN_WORDS) & (distinct >= MIN_DISTINCT)]
    norm = df["generation"].map(normalise)
    return df[~norm.duplicated(keep=False)]


def sample_pairs(raid, n_pairs=N_PAIRS, seed=SEED):
    """One human document and one generation for the same source, stratified
    by domain, generators assigned in rotation within each domain.

    Sampling decoding: random sampling without a repetition penalty, the
    setting a chat user gets by default. Greedy decoding degenerates into
    repetition that any detector catches trivially."""
    rng = np.random.default_rng(seed)
    raid = eligible(raid)
    humans = raid[raid["model"] == "human"]
    gens = raid[raid["model"].isin(GENERATORS) & (raid["decoding"] == "sampling")
                & (raid["repetition_penalty"] != "yes")]
    by_source = {k: g for k, g in gens.groupby("source_id")}

    per_domain = np.full(len(DOMAINS), n_pairs // len(DOMAINS))
    per_domain[: n_pairs % len(DOMAINS)] += 1

    rows = []
    for domain, quota in zip(DOMAINS, per_domain):
        pool = humans[humans["domain"] == domain]
        pool = pool.iloc[rng.permutation(len(pool))]
        taken = 0
        for _, human in pool.iterrows():
            if taken == quota:
                break
            candidates = by_source.get(human["id"])
            if candidates is None:
                continue
            # Rotate the preferred generator; fall back to the next available.
            order = GENERATORS[taken % len(GENERATORS):] + GENERATORS[:taken % len(GENERATORS)]
            for generator in order:
                options = candidates[candidates["model"] == generator]
                if len(options):
                    gen = options.iloc[int(rng.integers(len(options)))]
                    break
            else:
                continue
            for label, row in ((0, human), (1, gen)):
                rows.append({"text": row["generation"], "label": label,
                             "source_id": human["id"], "domain": domain,
                             "generator": "human" if label == 0 else row["model"],
                             "decoding": "" if label == 0 else row["decoding"]})
            taken += 1
        if taken < quota:
            raise SystemExit(f"domain {domain}: only {taken} of {quota} pairs available")

    df = pd.DataFrame(rows)
    df["question_id"] = pd.factorize(df["source_id"])[0]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def check_pairs(df):
    """Every source contributes one human and one generated text."""
    per_source = df.groupby("question_id")["label"].agg(["size", "sum"])
    assert (per_source["size"] == 2).all() and (per_source["sum"] == 1).all(), \
        "a source is not exactly one human + one AI text"
    balance = df.groupby("domain")["label"].mean()
    assert np.allclose(balance, 0.5), f"domain not balanced: {balance.to_dict()}"


# ---------------------------------------------------------------------------
# Splitting

def grouped_split(df, seed=SEED):
    """Train/val/test of ~64/16/20%, grouped by source document (so a human
    text and the generation from its title never fall on different sides) and
    stratified by domain."""
    strata = df["domain"] if "domain" in df else df["label"]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(folds.split(df, strata, df["question_id"]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    rest_strata = strata.iloc[rest_idx]
    train_idx, val_idx = next(folds.split(rest, rest_strata, rest["question_id"]))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(a["question_id"]) & set(b["question_id"]), "source leaked across splits"
    return train, val, test


def clean(df):
    """Strip whitespace and drop empty/null text rows."""
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.dropna(subset=["text", "label"])
    return df


def load_dataset():
    """dataset.csv, prepared exactly as the splits are."""
    return prepare_texts(clean(pd.read_csv(DATASET_CSV, keep_default_na=False)))


def describe(df):
    """Counts the paper reports about the sample."""
    print(f"{len(df)} rows, {df['question_id'].nunique()} source documents")
    print("\nPer domain (human / AI):")
    print(df.groupby(["domain", "label"]).size().unstack().to_string())
    print("\nAI texts per generator:")
    print(df[df["label"] == 1]["generator"].value_counts().to_string())
    words = df["text"].str.split(" ").str.len()
    print("\nWords after trimming (median, by class): "
          f"human {words[df['label'] == 0].median():.0f}, AI {words[df['label'] == 1].median():.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dataset", action="store_true",
                        help="rebuild the splits from the existing dataset.csv "
                             "instead of re-sampling RAID")
    args = parser.parse_args()
    ensure_dirs()

    if args.from_dataset:
        df = clean(pd.read_csv(DATASET_CSV, keep_default_na=False))
        print(f"Loaded {len(df)} rows from {DATASET_CSV}")
    else:
        print("Loading RAID (train split, no adversarial attacks)...")
        df = sample_pairs(load_raid())
        df.to_csv(DATASET_CSV, index=False, encoding="utf-8")
        print(f"Saved {len(df)} raw rows to {DATASET_CSV}")

    check_pairs(df)
    df = prepare_texts(df)
    describe(df)

    print()
    for part, path in zip(grouped_split(df), (TRAIN_CSV, VAL_CSV, TEST_CSV)):
        part.to_csv(path, index=False, encoding="utf-8")
        print(f"{path.stem:5s}: {len(part)} rows, {part['label'].mean() * 100:.1f}% AI -> {path}")


if __name__ == "__main__":
    main()
