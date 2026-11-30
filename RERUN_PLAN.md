# Re-run and Handoff Plan

Everything needed to continue this project on another machine (the Apple M4 at home) without re-planning. Last updated 2026-11-12.

> **Status 2026-11-12 (branch `review-revision`):** the reviewer's report was addressed by switching to a prompt-paired RAID sample, new criteria (sensitivity, FAR, latency, size, LIME time, faithfulness, stability), measured fuzzy numbers, 10 re-drawn splits with corrected t-tests, held-out generator/domain tests and stronger LIME validation. Full M4 run in `runs/m4-2026-11-07-raid/` (`numbers.txt` has every paper number). Selected: Logistic Regression. Paper rewritten; new values are red `\todo{}` for review. Sections §3–§8 below describe the earlier HC3 workflow; the current run order is in README "Running it".

## 0. Start here

**Where things stand**

- Tier 1 of the improvement plan is fully implemented and was run end to end on Linux (GTX 1050 Ti).
- The paper (`conference_101719.tex`) is rewritten around those results. Every number from the Linux run is in red via `\todo{...}`: 70 of them.
- The final numbers must come from the M4, because the paper says the measurements were taken on the M4.

**What's left, in order**

1. Get this working tree onto the M4 (§2). Nothing from Tier 1 is committed yet.
2. Run the pipeline on the M4 (§3–§4), about 1–1.5 h.
3. Check the M4 results against the Linux ones (§5).
4. Run `python src/paper_numbers.py` and replace the red numbers (§6). If a *winner* changed, edit the text too (§7).
5. Compile on Overleaf and read it through (§8).
6. Optional: Tier 2 research (§9).

**Prompt to paste into Claude Code on the M4** (from the repo root):

> Read RERUN_PLAN.md. I'm on the M4. Run §3 and §4, check the results against §5, then run `python src/paper_numbers.py` and replace every red `\todo{}` number in conference_101719.tex with the M4 value, keeping the `\todo{}` wrapper until I've reviewed it. If any winner or significance verdict in §5 changed, tell me which sentences in the paper need rewriting (§7) before editing them.

## 1. Background in one screen

**The paper:** "Human vs AI-Generated Text Classification Using Multi-Criteria Model Selection and LIME-Based Explainability", by Nishat Tafannum (sole author; Dhaka, Bangladesh). It trains four detectors on HC3: Logistic Regression, Linear SVM, XGBoost and DistilBERT. TOPSIS and Fuzzy TOPSIS pick one over six criteria, and LIME explanations are validated.

**Research question** (stated in the abstract and intro): does the detector chosen on accuracy remain the right choice once false accusations, cost and explanation quality are measured? How far can the weights, normalisation and split move before the choice changes? And are the explanations faithful?

**What Tier 1 changed, and why**

| Change | Why |
|---|---|
| Question-grouped train/val/test split (1924/483/593) | The old random split put answers to the same question, and 40 duplicated answers, on both sides. |
| Criteria measured on validation; test used once for reporting | The old setup selected and reported on the same test set. |
| F1 replaced by false-accusation rate (human flagged as AI) | F1 duplicated accuracy; false accusation is the harmful error. |
| McNemar with Holm correction | Six comparisons. Without correction the significance claims were overstated. |
| Surface-feature baseline | 7 word-free features score 93.9%: HC3 has formatting artifacts (" ." spacing in human answers, `\r\n` in AI answers). |
| LIME on 100 texts, plus random and most-frequent deletion baselines | 8 texts was too few; a deletion drop means nothing without a baseline. |
| LIME against exact attributions (occlusion, coefficient × TF-IDF) | Measures LIME's error directly. |
| Pareto front, min-max normalisation, 10,000 random weightings, 5 re-drawn splits | Tests whether the selection is an artifact of one weighting or split. |

**Headline results (Linux)**
- DistilBERT is most accurate (0.963 test) but not significantly better than Linear SVM after Holm (p = 0.26), and makes the most false accusations (7.2%).
- Both TOPSIS methods select Linear SVM. It wins 59–90% of random weightings and 3 of 5 splits.
- But **removing content share flips the winner** (TOPSIS picks XGBoost, fuzzy picks Logistic Regression).
- LIME agrees with exact attributions (Spearman 0.84–0.96). Function-word weight is real model behaviour (stylometry), so content share measures readability, not correctness.

## 2. Getting the code onto the M4

Nothing from today is committed: 28 modified files plus new scripts, `data/val.csv`, the new `results/*.json` and `runs/`. Everything is small (data ~5 MB, runs ~1.3 MB). Model weights are gitignored and are retrained on the M4 anyway.

On the Linux machine:

```bash
git checkout -b tier1
git add -A
git commit -m "Tier 1: grouped split, false-accusation criterion, robustness and LIME checks"
git push -u origin tier1
```

On the M4:

```bash
git fetch && git checkout tier1
```

**Critical file:** `data/dataset.csv` now has a `question_id` column. Without it, `data_prep.py` tries to re-download HC3 to rebuild it. The texts are byte-identical to the old file; only the column was added.

## 3. Setup on the M4

```bash
brew install libomp                      # XGBoost needs it
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"   # expect True
python src/topsis.py && python src/fuzzify.py && python src/weights.py                  # self-tests must pass
```

`requirements.txt` pins `scipy==1.13.1`, the last version for Python 3.9. With newer scipy, sklearn 1.6.1 prints a harmless `Unknown solver options: iprint` warning.

## 4. Run order on the M4

Each step depends on the previous one. Times are estimates for the M4; Linux took ~2 h 15 min in total.

```bash
python src/data_prep.py --from-dataset   # MUST print train 1924, val 483, test 593, 2815 questions
python src/train.py && python src/train_candidates.py
python src/train_advanced.py             # DistilBERT, ~7 min
python src/benchmark.py                  # ~20 min: 100 LIME explanations per model
python src/select_model.py               # seconds
python src/validate_lime.py              # ~30-40 min, mostly DistilBERT; output appears only at the end
python src/make_figures.py
python src/surface_baseline.py && python src/vocab_split.py && python src/lime_ground_truth.py
python src/repeated_splits.py            # ~35-45 min: retrains DistilBERT on 5 splits
python src/fixed_far.py                 # ~2 min: sensitivity at a fixed 1%/5% FAR
python src/recalibration.py             # ~25 min: held-out-domain thresholds (2 DistilBERT fine-tunes)
python src/smaa.py && python src/method_agreement.py   # seconds
python src/paper_numbers.py > m4_numbers.txt   # every red number in paper order
```

Save the run before anything else overwrites it:

```bash
mkdir -p runs/m4-$(date +%F) && cp -r results docs/figures models/selected.json m4_numbers.txt runs/m4-$(date +%F)/
```

If the split sizes in step 1 differ, stop: every number will change. The likely cause is a different scikit-learn version, since `StratifiedGroupKFold` shuffling depends on it.

## 5. Linux reference values (what the M4 should roughly reproduce)

Full Linux outputs and logs are in `runs/linux-gtx1050ti-2026-11-04-tier1/`.

| Check | Linux | Expect on the M4 |
|---|---|---|
| Split sizes | 1924 / 483 / 593 | identical |
| Test accuracy LR / LSVM / XGB / LR-Content | 0.9359 / 0.9494 / 0.9207 / 0.9056 | within a few texts |
| DistilBERT test / val accuracy | 0.9629 / 0.9586 | within ~1 point (MPS ≠ CUDA) |
| Val accuracy, FAR (LSVM) | 0.9607, 0.052 (13/250) | close |
| Latency LR / LSVM / XGB / DistilBERT (ms) | 1.62 / 5.21 / 2.77 / 20.64 | different, ordering similar |
| LIME s per explanation, DistilBERT | 21.6 | much lower on M4 |
| **Selected (both methods)** | **LinearSVM** | same? |
| Crossover from LR (quality weight) | 0.505 TOPSIS / 0.395 fuzzy | moves with timings |
| Without content share | TOPSIS → XGBoost, fuzzy → LR | same? |
| Random weightings, LSVM first | 58.8% vector / 90.1% min-max | similar |
| Pareto front | all four | same? |
| Repeated splits, TOPSIS first | LSVM 3/5, LR 2/5 | same? |
| Holm-significant pairs | only LSVM vs XGB, XGB vs DistilBERT | same? |
| Surface baseline (all 7) | 0.9393 | identical (no randomness) |
| LIME beats random deletion on every model | yes (15–33×) | yes |
| URL_n effect | none (0.9359 both) | identical |

The rows marked "same?" are the ones that can change the paper's *text*, not just its numbers.

## 6. Updating the paper

1. `python src/paper_numbers.py` prints every red value, grouped by the table or paragraph it belongs to. It also recomputes the three values no other script saves: the closeness with the ablation ranked, the URL effect, and the vocabulary split.
2. In `conference_101719.tex`, replace each `\todo{...}` value with the M4 one. Search for `\todo{`; there are 70.
3. Derived numbers that also need recomputing by hand:
   - **Abstract and conclusion:** they repeat the test accuracy, false-accusation rate, random-weighting share, split count and surface-baseline accuracy.
   - **LIME vs random deletion:** the "15- to 33-fold" range is the min and max of the `LIME/random` column.
   - **Stated weight vs crossover:** the "0.13 above the TOPSIS crossover" gap is 0.632 minus the crossover.
   - **Frequent-word share for DistilBERT:** "three quarters" is its frequent drop ÷ LIME drop.
   - **Top-5 overlap:** "about four of its five words" is the top-5 overlap × 5.
4. When everything is checked, change `\newcommand{\todo}[1]{\textcolor{red}{#1}}` to `\newcommand{\todo}[1]{#1}`.

The hardware paragraph (Methodology → Decision Criteria, "All measurements were collected on an Apple M4...") already describes the M4. Update the library versions if `pip freeze` differs.

## 7. If the M4 changes a result: what to rewrite

| If this changes | Sentences to revisit (search the .tex for) |
|---|---|
| Selected model is no longer LinearSVM | abstract, Fig. 1 TikZ "Selects Linear SVM", Results → Multi-Criteria and Robustness subsections, conclusion. A bigger rewrite. |
| Without content share no longer flips the winner | "The content-share criterion is decisive", the abstract's "reverses if...", Explainability → Composition "Two consequences follow" |
| DistilBERT vs LSVM becomes significant | "not significantly better than Linear SVM" (abstract, Statistical Significance subsection, conclusion) |
| DistilBERT not the worst on false accusations | "makes the most false accusations" (abstract, Classification Performance subsection, conclusion) |
| Crossover moves above 0.632 | the selection would flip at the stated weights; Robustness → "Weight balance" |
| Pareto front loses a model | "All four candidates lie on the Pareto front" |
| Repeated-split counts change | "three of five", Table "repeated", robustness table |
| DistilBERT LIME stops failing the frequent-word comparison | "LIME adds comparatively little over a frequency heuristic" |

## 8. Other loose ends

- **Compiled locally 2026-11-07** (Tectonic, Times metrics): no errors or undefined refs; Table X narrowed to fit. Body runs to the top of page 10, so about 3 pages over a 6-page limit. Still to do on Overleaf: LaTeX wasn't installed on Linux. Braces, refs and citations were checked mechanically. Compile on Overleaf (project `6aeacce37c9a1898fd79dd2e`) and upload `docs/figures/criteria_comparison.png` and `docs/figures/sensitivity.png` with the `.tex`.
- ~~**`docs/REPORT.md`:** not updated for Tier 1.~~ Done 2026-11-07: marked superseded, README now points to the paper.
- **`validate_lime.py` register check:** it found no matching phrases in the 20 texts. The paper says no conclusion is drawn; the check could be removed from the code.
- **Before submission:** look at page count. The paper grew with five new tables; IEEE conference limits are usually 6 pages plus refs.

## 9. Next research steps (Tier 2 and 3, not started)

Revised question for Tier 2: *does the detector chosen by multi-criteria selection on familiar text still hold up on text from newer generators, and how much does the choice depend on deployment context?*

**Tier 2 (one to two weeks, the biggest gain):**
1. **Cross-generator test set.** Take ~300 held-out test questions, generate answers with Llama-3.2-3B (`~/Downloads/llama-3.2-3b-q4_k_m.gguf` on the Linux machine; needs `llama.cpp` or `llama-cpp-python`) and ideally a current API model, and pair them with the human answers. Add accuracy on the new generator as a criterion. Alternatively use the RAID or M4 benchmarks.
2. **Normalise formatting before training.** Collapse whitespace, remove the space before punctuation and convert `\r\n`, so the surface artifacts can't carry the label. Re-run the surface baseline to show it drops.
3. **Mid-cost candidates**, so the trade-off isn't "tiny vs huge": character n-gram LR, MiniLM sentence embeddings + LR, quantised/ONNX DistilBERT.
4. **Deployment profiles.** Rank separately for laptop CPU and GPU server. The Linux and M4 runs already give two profiles: DistilBERT was 13× slower than LR on Linux/CUDA and ~54× on the M4 in the old run.
5. **Fuzzy numbers from measured uncertainty.** Build the fuzzy numbers from the bootstrap CIs and timing min/median/max already in `decision_matrix.json`, instead of hand-set bands. This removes the band-edge problem (LSVM is 5 texts above the 95% edge and 1 text from the next false-accusation band).
6. **Several DistilBERT seeds per split.**

**Tier 3 (optional):** SHAP / Integrated Gradients vs LIME for DistilBERT, with ERASER comprehensiveness and sufficiency (DeYoung et al., 2020); a zero-shot detector candidate (Fast-DetectGPT or Binoculars); a small user study on whether explanations help readers predict the model.

**Rethink:** content share as a "quality" criterion. It now demonstrably measures readability. Either rename it in the paper, or replace it with faithfulness and stability as the explanation criteria.

## 10. History

### Run log

| Date | Machine | Split | DistilBERT acc | Selected | Outputs |
|---|---|---|---|---|---|
| (paper) | Apple M4 (MPS), Python 3.9.6 | old random 80/20 | 0.9817 | LinearSVM | original paper numbers |
| 2026-11-04 | Linux x86, GTX 1050 Ti (CUDA 12.6), Python 3.12 | old random 80/20 | 0.9850 | LinearSVM | `runs/linux-gtx1050ti-2026-11-04/` |
| 2026-11-04 | same Linux machine | **Tier 1 grouped** | 0.9629 test | LinearSVM | `runs/linux-gtx1050ti-2026-11-04-tier1/` |
| 2026-11-07 | Apple M4 (MPS), macOS 15.7.4, Python 3.9.6 | Tier 1 grouped (HC3) | 0.9629 test / 0.9627 val | LinearSVM | `runs/m4-2026-11-07/` |
| 2026-11-07 | Apple M4 (MPS) | **RAID, prompt-paired, normalised** | 0.9017 test (FAR 0.180) | LogisticRegression | `runs/m4-2026-11-07-raid/` |

### What the first (old-split) Linux re-run found

These findings led to the review and to Tier 1.

- **Exact reproduction:** classical accuracies reproduced within 1–4 test texts. XGBoost differs by platform, not thread count.
- **Sensitivity:** the paper's "no crossover" claim was wrong. LR won below quality weight ≈0.62 and DistilBERT above ≈0.93 on Linux. The paper was corrected before Tier 1.
- **`make_figures.py` bug:** it drew 5 panels for 6 criteria and had a hard-coded title. Fixed.
- **0.9050:** the paper's "content words alone = 0.9050" wasn't produced by any script. `src/vocab_split.py` now produces the vocabulary-split numbers.
- **Fuzzy band edge:** LSVM's fuzzy lead rested on being 1 test text above 95%.
- **URL_n leak:** only worth ~0.17 points on the old split, and 0 on the grouped split.

### Paper edits made before Tier 1 (still in the current .tex)

- Single-author block.
- Fig. 1 redrawn in TikZ ("Selects Linear SVM").
- Fuzzy band table added.
- Explicit research question; "framework" wording removed.
- During the rebuild from the PDF, the "fourth diagnostic / register check" sentence was dropped and "five-step" became "four-step".
