# Accused by Default: Choosing AI-Text Detectors When False Accusations, Cost and Explanations Matter

**Read the paper:** [ACM PDF](paper/accused_by_default_acm.pdf) ·
[IEEE PDF](paper/accused_by_default_ieee.pdf)

AI-text detectors are used to decide whether a student or author wrote their
own work, yet they are usually chosen on accuracy alone. This project shows why
that is not enough. Run out of the box, at its default threshold, the most
accurate detector here falsely accuses **18% of human authors**. On a kind of
writing it was never trained on, every detector accuses **up to 77%**. People
are, quite literally, *accused by default*.

The project compares four detectors on the RAID benchmark:
- Logistic Regression;
- Linear SVM;
- XGBoost;
- a fine-tuned DistilBERT.

It then chooses which one to deploy using multi-criteria decision making
(TOPSIS and fuzzy TOPSIS) over seven measured criteria:
- **false accusations** of human authors;
- **detection** of AI text;
- **cost**: speed, size and explanation time;
- whether each detector's **LIME explanations are faithful and stable**.

The choice is stress-tested across:
- weightings and data splits;
- measurement uncertainty (SMAA-2);
- other MCDM methods;
- unseen generators and domains.

Two simple fixes are tested as well: calibrating each detector's threshold on
human writing, and re-fitting it with 20 human texts from a new domain.

CSE710, Advanced Artificial Intelligence.

## Key findings

Measured on an Apple M4, from the runs in `results/`:

- **False accusations come from the threshold, not the model.** At the default
  0.5 threshold, DistilBERT catches 98.3% of AI texts but falsely accuses 18.0%
  of human authors, against 4.7–6.7% for the classical models. Fit every
  model's threshold to the same 5% false-accusation rate on validation human
  texts, and DistilBERT becomes the most sensitive detector: 92.7% against 61–85%,
  with AUROC 0.987.
- **The most sensitive detector is still the worst choice.** TOPSIS and fuzzy
  TOPSIS rank DistilBERT last at either threshold: it is 80× slower, 288× larger
  and 220× slower to explain, and its explanations are the least faithful and
  least stable. Logistic Regression is selected under the stated weights.
- **The choice is robust.** In SMAA-2 (10,000 draws from the measurement
  intervals), Logistic Regression ranks first in 85% of draws and DistilBERT is
  last in every draw. VIKOR, PROMETHEE II and Borda agree with TOPSIS in 10 of
  12 method/weighting combinations. Which *classical* model wins depends on how
  much explanation quality is valued.
- **LIME is trustworthy only on the linear models.** Its agreement with exact
  occlusion attributions is Spearman 0.83–0.85 for Logistic Regression and Linear
  SVM, and 0.33 for DistilBERT.
- **Unseen domains break every detector, but the fix is cheap.** Trained without
  arXiv abstracts, the detectors falsely accuse up to 77% of human abstracts.
  Re-fitting the threshold on just 20 human texts from the new domain, with no
  AI text needed, brings every detector to about 5%.

## The paper

| Version | Files |
|---|---|
| ACM sigconf | [`paper/accused_by_default_acm.tex`](paper/accused_by_default_acm.tex) + [`paper/references.bib`](paper/references.bib), PDF: [`paper/accused_by_default_acm.pdf`](paper/accused_by_default_acm.pdf) |
| IEEE conference | [`paper/accused_by_default_ieee.tex`](paper/accused_by_default_ieee.tex), PDF: [`paper/accused_by_default_ieee.pdf`](paper/accused_by_default_ieee.pdf) |

On Overleaf, upload the `.tex` (and `references.bib` for the ACM version) plus
`docs/figures/criteria_comparison.png` and `docs/figures/sensitivity.png`.

Supporting documents:

- [`docs/Literature_Tracker.xlsx`](docs/Literature_Tracker.xlsx): literature
  review of 49 screened papers, with Q1–Q9, a critical reading of each, a novelty
  check and research questions.
- [`docs/PAPER_REVISION_GUIDE.md`](docs/PAPER_REVISION_GUIDE.md): novelty
  verdict, the changes made to the paper, and remaining ideas.
- [`docs/FILES.md`](docs/FILES.md): what every source file does.

## Pipeline

```
  RAID train split, no attacks (data/raw/, ~800 MB, downloaded once)
          |
          v
  data_prep.py      one human text + one generation per source document,
          |         6 chat generators x 8 domains, normalised, 200 words
          v
  data/dataset.csv  ->  train.csv (1920)  val.csv (480)  test.csv (600)
          |             grouped by source document, stratified by domain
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
                          v
                 models/selected.json
                          |
     +-------------+------+-------+---------------+----------------+
     v             v              v               v                v
 validate_lime  lime_ground_   repeated_      generalisation   fixed_far
 lime checks    truth          splits         recalibration    smaa
                LIME vs exact  10 splits,     held-out         method_agreement
                attributions   corrected      generators and   threshold and
                               t-tests        domains          MCDM robustness
```

```
.
├── src/                 all Python modules (see docs/FILES.md)
├── data/                dataset.csv, train/val/test.csv (raw/ holds the RAID download)
├── models/              trained models + selected.json
├── results/             every measurement the paper reports, as JSON
├── docs/                literature tracker, revision guide, FILES.md, figures/
├── runs/                the reference RAID run (numbers.txt, results, figures)
├── explanations/        LIME highlighted-text HTML
└── paper/               the paper: ACM and IEEE .tex, references.bib and both PDFs
```

Scripts resolve their paths from the repository root, so `python src/explain.py`
and `cd src && python explain.py` behave identically.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp          # XGBoost needs OpenMP on macOS; usually present on Linux
```

## Running it

Each step depends on the ones before it. Times are for an Apple M4.

```bash
python src/data_prep.py --from-dataset   # rebuild the splits from data/dataset.csv
# omit the flag to re-sample from RAID (downloads ~800 MB once into data/raw/)

python src/train.py              # Logistic Regression                          (seconds)
python src/train_candidates.py   # Linear SVM, XGBoost, content-only ablation   (seconds)
python src/train_advanced.py     # DistilBERT, 3 seeds                          (~20 min)

python src/benchmark.py          # 7 criteria on validation, test scores, McNemar (~45 min)
python src/select_model.py       # TOPSIS, fuzzy TOPSIS and robustness checks      (seconds)
python src/validate_lime.py      # LIME deletion tests and stability               (~40 min)
python src/make_figures.py       # paper figures                                   (seconds)

python src/surface_baseline.py   # formatting/length-only baseline                 (seconds)
python src/vocab_split.py        # content words only vs function words only       (seconds)
python src/lime_ground_truth.py  # LIME vs exact occlusion and linear attribution  (~3 min)
python src/repeated_splits.py    # 10 re-drawn splits, corrected t-tests           (~70 min)
python src/generalisation.py     # held-out generators and domains                 (~15 min)
python src/fixed_far.py          # sensitivity at a matched 1%/5% false-accusation rate (~2 min)
python src/recalibration.py      # held-out-domain thresholds: default, in-domain, k-shot (~25 min)
python src/smaa.py               # SMAA-2 under uncertain measurements and weights (seconds)
python src/method_agreement.py   # VIKOR, PROMETHEE II, Borda; entropy/CRITIC weights (seconds)
python src/paper_numbers.py      # prints every number the paper reports           (seconds)

QUICK=1 python src/benchmark.py  # smoke-test mode: no DistilBERT, small samples
```

Explaining individual texts:

```bash
python src/explain.py "some text"        # explain one passage with the selected model
python src/explain.py --html             # ...and write the HTML report
python src/explain.py --demo             # built-in examples, plus an HTML report
python src/explain.py "text" --model advanced   # baseline | svm | xgboost | content | advanced
python src/compare.py                    # every model on the same examples
```

Each explanation is also checked for faithfulness (does deleting the
highlighted words move the prediction?) and stability (does it survive a
different perturbation seed?). `--no-validate` skips these checks.

## Method in brief

**Data.** RAID pairs each human document with machine generations prompted by
its title. One human text and one generation per source document are sampled,
1,500 pairs across 6 chat generators and 8 domains. Each text is normalised so
formatting cannot carry the label, and trimmed to 200 words. The split is
grouped by source document, so a document and its generation never cross splits.

**Candidates.** Logistic Regression, Linear SVM and XGBoost share one TF-IDF
front end (1–2 grams, 20,000 features), so differences come from the learner.
DistilBERT is fine-tuned for three epochs. A content-words-only Logistic
Regression is an ablation: it is measured but not ranked.

**Criteria (validation split).**

| Criterion | Direction | Importance |
|---|---|---|
| False-accusation rate (human texts flagged as AI) | lower | very high |
| Sensitivity (AI texts caught) | higher | high |
| Faithfulness: margin removed by deleting LIME's words, minus a token-matched random deletion | higher | high |
| Latency | lower | medium |
| LIME explanation time | lower | medium |
| Stability: top-5 Jaccard overlap of LIME words across seeds | higher | medium |
| Model size | lower | low |

**Selection.** Crisp TOPSIS and fuzzy TOPSIS. The fuzzy numbers are built from
each measurement's bootstrap interval or timing spread, with Chen's fixed ideals
reported alongside.

**Robustness.** The selection is tested against:
- weight sweeps, leave-one-criterion-out and normalisation variants;
- rank reversal and the Pareto front;
- 10,000 random weightings, and SMAA-2 with uncertain measurements;
- VIKOR, PROMETHEE II and Borda, with entropy and CRITIC weights;
- ten re-drawn splits with Nadeau–Bengio corrected t-tests (Holm-adjusted);
- held-out generators and domains.

**Explanations.** LIME is checked against random-deletion baselines, across
seeds, and against exactly computed occlusion and linear attributions.

## Self-tests

These modules check themselves and exit non-zero on failure:

```bash
python src/topsis.py    # reproduces two published worked examples (crisp and fuzzy)
python src/fuzzify.py   # fuzzy numbers built from measured intervals
python src/weights.py   # weight derivation and consistency
python src/stats.py     # Holm adjustment and the corrected resampled t-test
```

## Reproducibility

Randomness is seeded throughout: seed 42 for the main split, the models, the
transformer and LIME, and seeds 1–10 for the re-drawn splits. A clean run
reproduces the reported numbers, with two caveats:

- **Timing criteria depend on the machine.** Their ordering holds anywhere; the
  reported ratios come from an Apple M4 (DistilBERT on MPS).
- **DistilBERT on another accelerator** may differ in the last digit.

`.venv/` (~880 MB) and `models/distilbert/` (~256 MB) are reproducible and
excluded by `.gitignore`. Rebuild the transformer with
`python src/train_advanced.py`.
