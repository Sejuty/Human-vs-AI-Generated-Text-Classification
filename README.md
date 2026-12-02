# Human vs. AI-Generated Text: Classification, Model Selection, and Explanation

Classifies a passage of text as human-written or AI-generated, chooses which
model to deploy by multi-criteria decision analysis, and explains individual
predictions with LIME.

CSE710 — Advanced Artificial Intelligence.

**Result** (RAID, prompt-paired and formatting-normalised; Apple M4 run of
2026-11-07). Four detectors are trained on 1500 human/AI pairs from six chat
generators and eight domains, and ranked on seven criteria measured on a
validation split. DistilBERT catches 98% of AI texts but falsely accuses 18% of
human authors (classical models 5-7%), significantly worse over ten re-drawn
splits, while its accuracy is not significantly better. TOPSIS and fuzzy TOPSIS
select Logistic Regression and never DistilBERT; across splits crisp TOPSIS
divides first place between Logistic Regression and XGBoost, depending on how
explanation faithfulness and stability are weighted. LIME agrees with exact
occlusion attributions on the linear models but not on DistilBERT. Detectors
trained without a domain fail on it.

Full write-up: the paper, in IEEE format ([`conference_101719.tex`](conference_101719.tex)) and in ACM sigconf format ([`human_ai_acm.tex`](human_ai_acm.tex) with [`references.bib`](references.bib)).
[`docs/REPORT.md`](docs/REPORT.md) is the earlier course report on HC3; its
numbers are superseded. The previous HC3 runs are archived in `runs/`.
Per-file reference: [`docs/FILES.md`](docs/FILES.md).

## Layout

```
  RAID train split, no attacks (data/raw/, ~800 MB, downloaded once)
          |
          v
  data_prep.py      one human text + one generation per source document,
          |         6 chat generators x 8 domains, normalised, 200 words
          v
  data/dataset.csv (raw sample)  ->  train.csv (1920)  val.csv (480)  test.csv (600)
          |                          grouped by source document
          +---------------+------------------+------------------+
          v               v                  v                  v
      train.py     train_candidates.py                  train_advanced.py
      LogReg       LinearSVM, XGBoost,                   DistilBERT (3 seeds)
                   LogReg-Content (ablation)
          |               |                  |                  |
          +---------------+------------------+------------------+
                          v
                   benchmark.py        7 criteria x 5 models (validation split)
                          v
                results/decision_matrix.json
                          v
                  select_model.py      TOPSIS + fuzzy TOPSIS + robustness
                          v            (ablations excluded)
                 models/selected.json
                          |
          +---------------+------------------+------------------+
          v               v                  v                  v
   validate_lime.py  lime_ground_truth.py  repeated_splits.py  generalisation.py
   deletion tests,   LIME vs occlusion     10 splits,          held-out generator
   stability         and linear attrib.    corrected t-tests   and domain
```

```
.
├── src/            all Python modules — see docs/FILES.md
├── data/           dataset.csv, train/val/test.csv (raw/ holds the RAID download)
├── models/         trained models + selected.json
├── results/        decision_matrix.json, lime_validation.json
├── docs/           REPORT.md, FILES.md, figures/
├── explanations/   LIME highlighted-text HTML
└── requirements.txt
```

Scripts resolve their paths from the repository root rather than the working
directory, so `python src/explain.py` and `cd src && python explain.py` behave
identically.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

XGBoost needs the OpenMP runtime, which pip cannot install:

```bash
brew install libomp          # macOS; on most Linux distributions it is already present
```

## Running it

Each step depends on the ones before it.

```bash
python src/data_prep.py --from-dataset   # rebuild the splits from data/dataset.csv
# omit the flag to re-sample from RAID (downloads ~800 MB once into data/raw/)

python src/train.py             # baseline                   (seconds)
python src/train_candidates.py  # SVM, XGBoost, Content      (seconds)
python src/train_advanced.py    # DistilBERT, 3 seeds        (~20 min on Apple M4)

python src/benchmark.py         # 7 criteria on val, test scores, McNemar/Holm     (~45 min on M4)
python src/select_model.py      # rank and stress-test the ranking                 (seconds)
python src/validate_lime.py     # deletion tests, stability on test texts          (~40 min on M4)
python src/make_figures.py      # paper charts               (seconds)

python src/surface_baseline.py  # formatting/length-only baseline, raw vs normalised (seconds)
python src/vocab_split.py       # LR on content words only / function words only   (seconds)
python src/lime_ground_truth.py # LIME vs exact occlusion and linear attributions  (~3 min)
python src/repeated_splits.py   # 10 more grouped splits, corrected t-tests        (~70 min on M4)
python src/generalisation.py    # held-out generators and domains                  (~15 min on M4)
python src/fixed_far.py         # sensitivity at a fixed 1%/5% false-accusation rate (~2 min on M4)
python src/recalibration.py     # held-out-domain FAR: default vs in-domain vs k-shot thresholds (~25 min on M4)
python src/smaa.py              # SMAA-2: rank acceptability under uncertain measurements and weights (seconds)
python src/method_agreement.py  # VIKOR, PROMETHEE II, Borda x stated/entropy/CRITIC weights vs TOPSIS (seconds)
python src/paper_numbers.py     # prints every number the paper reports            (seconds)

QUICK=1 python src/benchmark.py # smoke-test mode: no DistilBERT, small samples
```

```bash
python src/explain.py "some text"        # explain one passage
python src/explain.py --html             # ...and write the HTML report
python src/explain.py data/sample_text.txt --model content
python src/explain.py --demo             # the built-in examples, + an HTML report
python src/compare.py                    # every model compared
```

`benchmark.py` and `validate_lime.py` are slow because they time LIME itself,
which means running hundreds of explanations.

`explain.py` uses whichever model `select_model.py` chose. Pass
`--model baseline|svm|xgboost|content|advanced` to override. Each explanation is
also checked the way `validate_lime.py` checks a whole model — faithfulness
(does deleting the highlighted words actually move the prediction?), stability
(does the explanation survive a different perturbation seed?) and sharpness;
`--no-validate` skips this, since stability alone re-explains the text three
more times.

## What each stage does

See [`docs/FILES.md`](docs/FILES.md) for a per-file reference.

**Training.** Four models share an identical TF-IDF front end — word 1–2 grams,
20000 features, sublinear term frequency — so differences between them come from
the learning algorithm rather than the features. A fifth fine-tunes
`distilbert-base-uncased` for three epochs. All expose the same `predict` /
`predict_proba` interface over raw strings, which is what lets one LIME
implementation serve all of them.

**Selection.** `benchmark.py` measures six criteria per model on the validation split: accuracy, false-accusation rate (human texts flagged as AI) and
explanation content share to be maximised, and inference latency, model size and
LIME explanation time to be minimised. `select_model.py` ranks the candidates
with TOPSIS and fuzzy TOPSIS and writes the winner to `models/selected.json`.
Ablations are measured but excluded from the ranking.

**Explanation.** `explain.py` wraps LIME. `validate_lime.py` checks the
explanations are faithful before they are trusted: it deletes the words LIME
credits and confirms the model's prediction actually moves.

## Self-tests

Three modules check themselves and exit non-zero on failure:

```bash
python src/topsis.py         # reproduces two published worked examples
python src/fuzzify.py        # scale construction and threshold boundaries
python src/weights.py        # weight derivation and internal consistency
python src/validate_lime.py  # fails if any model's explanations are unfaithful
```

`topsis.py` is the important one. It reproduces the closeness coefficients of
two published worked examples — a crisp car-selection problem and a fuzzy
hiring problem — so the ranking arithmetic is verified against known answers
rather than against itself.

## Reproducing the reported numbers

Every figure in the report is generated by the scripts above; none are drawn by
hand. Randomness is seeded throughout (`random_state=42` for the splits and the
classical models, `seed=42` for the transformer and for LIME's perturbation
sampling), so a clean run reproduces the report exactly, with two caveats:

- Timing criteria (latency, LIME time) depend on the machine. Their *ordering*
  holds anywhere; the ratios were measured on an Apple M4 using the MPS backend.
- `train_advanced.py` on a different accelerator may land a few hundredths from
  0.9817.

Reported test-set results:

| model | accuracy | F1 | content share |
|---|---|---|---|
| DistilBERT | 0.9817 | 0.9820 | 44.6% |
| **LinearSVM** (selected) | 0.9517 | 0.9521 | 32.5% |
| LogisticRegression | 0.9267 | 0.9254 | 28.4% |
| XGBoost | 0.9267 | 0.9236 | 17.1% |
| *LogReg-Content* (ablation) | *0.8867* | *0.8863* | *99.9%* |

## Submitting

`.venv/` (~880 MB) and `models/distilbert/` (~256 MB) should not be included in
an archive — both are reproducible. `.gitignore` already excludes them.

```bash
zip -r human_ai.zip . -x '.venv/*' 'models/distilbert/*' '.cache/*' '**/__pycache__/*'
```

Rebuild the transformer afterwards with `python src/train_advanced.py`.
