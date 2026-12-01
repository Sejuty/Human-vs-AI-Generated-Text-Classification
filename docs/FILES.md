# What each file does

## Pipeline

```
  RAID train split, no attacks  (data/raw/, downloaded once)
          |
          v
  data_prep.py      one human text + one generation per source document,
          |         normalised formatting, trimmed to 200 words
          v
  data/dataset.csv (raw sample)  ->  train.csv (1920)  val.csv (480)  test.csv (600)
          |                          grouped by source document, stratified by domain
          +---------------+------------------+------------------+
          v               v                  v                  v
      train.py     train_candidates.py                  train_advanced.py
      LogReg       LinearSVM, XGBoost,                   DistilBERT (+2 seeds)
                   LogReg-Content (ablation)
          |               |                  |                  |
          +---------------+------------------+------------------+
                          v
                   benchmark.py        7 criteria x 5 models, on validation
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
```

## Stage scripts

Run these in the order above (README "Running it").

| file | what it does |
|---|---|
| `data_prep.py` | Samples 1500 RAID source documents stratified by domain, each with its human text and one generation (generators rotated), drops short, low-vocabulary and duplicate texts, normalises formatting and trims to 200 words, and writes a source-grouped train/val/test split. `--from-dataset` rebuilds the split from `dataset.csv`. |
| `train.py` | Trains the LogisticRegression baseline. Owns `build_vectorizer()`, the TF-IDF front end every classical model shares. |
| `train_candidates.py` | Trains LinearSVM, XGBoost, and the LogReg-Content ablation. |
| `train_advanced.py` | Fine-tunes DistilBERT (3 epochs, seed 42) and two extra seeds for the seed spread. |
| `benchmark.py` | Measures the seven criteria for every model on the validation split (and test scores, McNemar with Holm-adjusted p); writes `decision_matrix.json`, including the spreads the fuzzy numbers are built from. |
| `select_model.py` | Ranks candidates by TOPSIS and fuzzy TOPSIS (computed and Chen ideals); weight sweep, leave-one-criterion-out, content-share variant, rank reversal, Pareto front, random weightings; writes `selected.json`. |
| `validate_lime.py` | Deletion test against type-matched, token-matched and frequent-word baselines; seed stability (Jaccard, correlation); on 100 test texts. |
| `make_figures.py` | Regenerates the figures in `docs/figures/`. |
| `surface_baseline.py` | Logistic regression on length and formatting counts only, on raw and on normalised text. |
| `vocab_split.py` | Baseline LR on content words only and on function words only. |
| `lime_ground_truth.py` | LIME vs exact occlusion for every model and exact linear attribution for logistic regression. |
| `repeated_splits.py` | Retrains every candidate on ten more grouped splits; corrected resampled t-tests (Holm); how often each model is selected. |
| `generalisation.py` | Leave-one-generator-out and leave-one-domain-out tests. |
| `fixed_far.py` | Fits each model's threshold to a 1% or 5% false-accusation rate on validation human texts, reports test sensitivity and FAR at it (McNemar on AI texts, Holm), AUROC, and TOPSIS re-run at the 5% threshold; saves all probabilities. |
| `recalibration.py` | On each held-out domain, compares the FAR at the 0.5 threshold, at a threshold fitted in-domain, and at thresholds fitted on k = 5–50 human texts of the new domain, against the best reachable (AUROC, oracle sensitivity). |
| `smaa.py` | SMAA-2 with TOPSIS: draws every measurement from its interval and the weights fixed, from their TFNs, or from a flat Dirichlet; reports rank acceptabilities, central weights and confidence factors. |
| `method_agreement.py` | Ranks the candidates with TOPSIS, VIKOR, PROMETHEE II and a weighted Borda count under the stated, entropy and CRITIC weights; Kendall's tau against TOPSIS. |
| `paper_numbers.py` | Prints every number the paper reports, grouped by table, from the JSON outputs. |

## Entry points

| file | what it does |
|---|---|
| `explain.py` | Explains one text with LIME using the selected model. `--model` overrides; `--demo` runs the built-in examples (short sentences plus test-split texts) and writes an HTML report. Owns the per-text quality checks (`deletion_test`, `explanation_stability`) that `benchmark.py` and `validate_lime.py` aggregate. |
| `compare.py` | Runs every model over the same examples and reports where they disagree. |

## Supporting modules

| file | what it does |
|---|---|
| `paths.py` | Every filesystem location, resolved from the repo root; `QUICK=1` smoke-test switch. |
| `metrics.py` | Accuracy, sensitivity, specificity, false-accusation rate, confusion matrix, bootstrap CIs, exact McNemar with Holm adjustment, table formatting. |
| `stats.py` | Holm's procedure and Nadeau–Bengio's corrected resampled t-test, with self-tests. |
| `topsis.py` | TOPSIS and fuzzy TOPSIS in plain numpy (computed or Chen's fixed ideals), with self-tests against published worked examples. |
| `fuzzify.py` | Builds each criterion's triangular fuzzy number from its measurement spread. |
| `weights.py` | Criterion importance, recorded as a linguistic judgement by the decision maker. |
| `advanced_model.py` | `TransformerPipeline`, giving DistilBERT the same `predict_proba` interface as the sklearn models. |

## The seven criteria

Measured by `benchmark.py` on the validation split, ranked by `select_model.py`.

| criterion | direction | importance |
|---|---|---|
| `false_accusation_rate` | cost | very high |
| `sensitivity` | benefit | high |
| `faithfulness` | benefit | high |
| `latency_ms` | cost | medium |
| `lime_seconds` | cost | medium |
| `stability` | benefit | medium |
| `size_mb` | cost | low |

`faithfulness` is the share of each prediction's margin over 0.5 removed by
deleting LIME's top supporting words, minus that removed by deleting as many
random tokens. `stability` is the top-5 Jaccard overlap of LIME words across
three perturbation seeds. Accuracy, balanced accuracy and `content_share` (the
share of explanation weight on non-stop-words) are reported but not ranked.

## Ablation

`LogisticRegression-Content` is trained with `stop_words="english"` (scikit-learn's
318-word list), so it cannot attribute to function words. It is measured and
reported but **excluded from the ranking**; `select_model.py` also ranks it
alongside the candidates to show TOPSIS rank reversal.
