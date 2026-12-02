# Paper revision guide

This guide covers the paper (`paper/accused_by_default_ieee.tex`, first written as `conference_101719.tex`). It is based on a literature review done on 2026-12-01: 15 logged searches, 49 papers screened, 39 read to Pass 2 or 3, and 10 tool references logged at Pass 1. The evidence for every point is in [`Literature_Tracker.xlsx`](Literature_Tracker.xlsx):

- the *Novelty Check* sheet;
- the *Paper Tracker* (Q1–Q9);
- the *Critical Reading* sheet;
- the *Ideas & Gaps* sheet.

**Status (2026-12-01):** all **Must** items in §2 are now applied to the `.tex`, and 12 of the references in §4 are added as b32–b43 (see the key map in §4). Ideas #1 (matched false-accusation rate, `src/fixed_far.py`) and #2 (held-out-domain recalibration, `src/recalibration.py`) are done and in the paper; Tufts et al. is cited as b44. Idea #1 changed a headline claim: DistilBERT's 18% FAR is a property of the 0.5 threshold, and at a matched 5% FAR it is the most sensitive detector. Ideas #4 (method agreement, `src/method_agreement.py`) and #5 (SMAA-2, `src/smaa.py`) are also done and in the paper, with VIKOR, PROMETHEE, CRITIC and SMAA-2 cited as b45-b48; the line-356 uncertainty claim is now backed by SMAA. The other **Should** items and ideas are still open.

## 1. Has this research already been done? Is it novel?

**Short answer.** The study as a whole has not been done. No paper found chooses an AI-text detector by multi-criteria decision making with false accusations and *measured* explanation faithfulness as criteria, checks LIME against exact attributions, and stress-tests the choice across splits, generators and domains.

Each part of the study does have close precedent, though. The novelty is **moderate and integrative**, which is enough for a conference paper once two contributions (C2 and C4) are reworded and the closest work is cited.

| Contribution (Introduction bullets) | Closest prior work | Verdict |
|---|---|---|
| **C1**: four detectors on a prompt-paired, formatting-normalised RAID sample | Alikhanov et al. 2026 (TF-IDF + LR vs DistilBERT on HC3/DAIGT). Voznyuk & Grabovoy 2026 (same surface-probe + normalisation idea). RAID, MAGE and MGTBench | **Partly done (incremental).** New here: source-paired RAID sampling, and FAR as a headline result with corrected tests. |
| **C2**: MCDM selection with all criteria measured, including LIME faithfulness and stability | **Mohammed et al. 2026**, *Math. Comput. Appl.* 31(5):184. TOPSIS over FPR, timing and an explainability index; AHP + entropy weights; ablation; 10 seeds with Holm-adjusted Wilcoxon. Its domain is **malware detectors**. Also Anderková et al. 2025 and Peng et al. 2011 | **Novel in application; the method has been done elsewhere.** No MCDM selection of AI-text detectors was found in 10+ queries (WebSearch, OpenAlex, Semantic Scholar). New here: faithfulness is measured against a token-matched baseline, whereas a third of Mohammed's index is expert-rated; fuzzy numbers come from measurement uncertainty. |
| **C3**: robustness over weights, criteria, normalisation, rank reversal, 10 re-drawn splits, and held-out generators and domains | Mohammed et al. 2026 (weight scenarios, training seeds on one fixed split). SMAA (b17). Rank reversal (b29) | **Novel as far as the search found.** Re-running the selection on re-drawn data splits with Nadeau–Bengio tests, and re-ranking under held-out generators and domains, does not appear in any MCDM model-selection paper read. This is the paper's strongest contribution. |
| **C4**: LIME validated on all four candidates against token-matched deletion and exact occlusion | **Schoenegger, Xia & Roth**, arXiv 2408.14252 (v2 Jan 2026, still a preprint). It is the first systematic evaluation of SHAP, LIME and Anchor for machine-generated-text (MGT) detectors and finds LIME weakest: pointing game 0.546 vs random 0.565, consistency alpha 0.136 vs SHAP 0.695. Burger et al. 2023 (LIME instability) | **Partly done; the claim must be narrowed.** New here: classical and transformer candidates side by side, exact occlusion and linear ground truth, a token-matched baseline, and explanation quality used for *model selection*. |

**Evidence that supports your headline finding**, that the most sensitive detector falsely accuses the most humans out of domain:

| Paper | Result |
|---|---|
| MAGE (Li et al. 2024) | A transformer misclassifies about 62% of human texts from unseen domains. |
| Shen et al. 2026 | 60.4% of held-out-domain human texts get p(machine) ≥ 0.95. |
| Al Ali et al. 2026 | 66–80% FPR on human thesis abstracts. |
| Morloher et al. 2026 | The "Wikipedia paradox": formal human writing is flagged as AI. |

**Evidence that cuts against it.** Alikhanov et al. 2026 get FPR 0.169 for LR and 0.135 for DistilBERT on HC3/DAIGT. That is one run, at an uncalibrated threshold and on different data, but cite it and say why the results differ.

**Suggested novelty statement** for the end of the Introduction, replacing the current contributions wording:

> Prior work has evaluated explanation methods on fixed AI-text detectors [Schoenegger] and has used explainability-aware TOPSIS to choose detectors in other domains [Mohammed]; to our knowledge this is the first study to choose among AI-text detectors with false accusations and *measured* explanation faithfulness as decision criteria, to validate those explanations against exact attributions for every candidate, and to test whether the choice survives re-drawn splits and unseen generators and domains.

## 2. Changes to bring the paper to standard form

Ordered by section. **Must** means a reviewer is likely to object without it. **Should** means it strengthens the paper.

### Title, author block, abstract

1. **Should: author block.** The author block lists an e-mail and a city only. IEEE conference format expects department, institution, city and country (`\IEEEauthorblockA{\textit{Dept.} \\ \textit{Institution}\\ City, Country \\ email}`).
2. **Must: abstract.** Add one sentence positioning the work against prior studies. Keep the C4 claim narrow: "LIME agrees with exact attributions for linear models but not for DistilBERT, extending to classical models the finding that LIME is unreliable on transformer detectors."

### Introduction (Sec. I)

3. **Must: research questions.** State the research questions explicitly. The paper currently asks them only in prose (lines 41–42):
   - **RQ1:** Does the detector chosen on accuracy remain the best choice once false-accusation rate, inference cost, and the faithfulness and stability of LIME explanations are measured and combined with crisp and fuzzy TOPSIS?
   - **RQ2:** How robust is that choice to the weights, the set of criteria, normalisation, rank reversal and re-drawn data splits?
   - **RQ3:** Do the detectors, and the choice between them, hold up on unseen generators and domains, and how many human authors are falsely accused there?
   - **RQ4:** Do LIME explanations reflect what each detector computes, judged against token-matched deletion and exact occlusion and linear attributions?
4. **Must: contribution bullets.** Reword C2 and C4 as in §1, and cite Mohammed et al. 2026 and Schoenegger et al. in the bullets.
5. **Should: paper organisation.** Add a one-line "paper organisation" sentence at the end of the Introduction, which is standard in IEEE papers.

### Literature Survey (Sec. II)

6. **Must: Schaaff et al. (b2) sentence (line 51).** The sentence "Schaaff et al. likewise find that accuracy degrades outside the language, domain or generator a detector was trained on" is not supported by what could be read. The open preprint (arXiv 2312.04882) trains and tests within each language and runs no transfer experiment. The journal version is behind Springer's login and could not be checked.
   - Either confirm the claim in the journal full text, or reword it, e.g.: "Schaaff et al. report F1 of 95–99% per language for generated text, falling to 72–86% for AI-rephrased text."
   - Also add issue no. 4 to the b2 bibitem (vol. 27, no. 4, pp. 935–956).
7. **Must: add the closest prior work.**
   - **Corpora and detectors:** after RAID, add DetectRL and MAGE; cite the Wu et al. 2025 survey once.
   - **False accusations:** after Liang et al., add Al Ali et al. 2026 (the non-native bias depends on language and time) and Pratama 2025. Note that Pratama's "false accusation rate" means something else, so define FAR as the FPR on human text.
   - **Artifacts:** add Voznyuk & Grabovoy 2026 to the paragraph on formatting artifacts and normalisation (Sec. III-C also mentions it).
   - **Explanations:** after ERASER and ROAR, add Jacovi & Goldberg 2020 (faithfulness as a graded property, judged against the model's own prediction), Burger et al. 2023 (LIME instability), and **Schoenegger et al.** (LIME on MGT detectors).
   - **MCDM:** after Peng et al., add **Mohammed et al. 2026**, Anderková et al. 2025 and Chatterjee et al. 2025.
8. **Should: comparison table.** Add a comparison table of prior studies against this one; standard in related-work sections, it makes the gap visible at a glance. The draft below fits one IEEE column:

```latex
\begin{table}[t]
\caption{Comparison with the Closest Prior Work}
\label{tab:related}
\centering\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lcccccc}
\toprule
Study & AI-text & FAR & Cost & Expl.\ measured & MCDM & Shift \\
\midrule
RAID~\cite{b19}, MAGE~\cite{b34} & \checkmark & \checkmark & -- & -- & -- & \checkmark \\
Schoenegger~\cite{b38} & \checkmark & -- & -- & \checkmark & -- & -- \\
Alikhanov~\cite{b44} & \checkmark & \checkmark & \checkmark & -- & -- & -- \\
Mohammed~\cite{b41} & -- (malware) & \checkmark & \checkmark & partly & \checkmark & -- \\
Anderkov\'a~\cite{b42} & -- (clinical) & -- & \checkmark & partly & \checkmark & -- \\
This paper & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\
\bottomrule
\end{tabular}
\end{table}
```

   "Expl. measured" means explanation quality is computed rather than rated by experts or users. "Shift" means an evaluation on unseen generators or domains. `\checkmark` needs `\usepackage{amssymb}`, which the preamble already loads. The keys match the `.tex`, except Alikhanov (`b44`), which has to be added first.

9. **Must: research-gap paragraph (line 59).** Rewrite it so it no longer says MCDM has not been used to choose a *detector* at all. MCDM has been used to choose malware detectors. The gap is: no MCDM selection of **AI-text** detectors, no selection on **measured** explanation faithfulness, and no robustness test under **split resampling and distribution shift**.

### Methodology (Sec. IV)

10. **Must: fuzzy TOPSIS paragraph (line 160).**
    - It calls computed ideals "a common variant" without a citation. Either cite a source or say "this paper takes the ideals componentwise from the alternatives, because Chen's (1,1,1) cannot be reached once ratings are multiplied by weights below one."
    - Add one clause noting that computed ideals depend on the alternative set (the rank-reversal mechanism of b29). Chen's normalisation is also set-dependent.
11. **Should: TFN construction.** Acknowledge that the fuzzy numbers mix different statistics: bootstrap 95% intervals, min/median/max of five latency repeats, and quartiles of LIME time. Present them as uncertainty ranges rather than possibility distributions in Chen's sense.
12. **Should: Decision Criteria (Sec. IV-B).** Cite Tufts et al. 2025 and RAID for why a fixed-FAR operating point matters. Add the fixed-FAR analysis (Ideas #1) if time allows.
13. **Should: LIME sample count.** State that LIME used 1,000 perturbation samples, below the `LimeTextExplainer` default of 5,000 and the original paper's 15,000. Burger et al. 2023 show that explanation similarity falls 16–28.5% when only the sample count changes.

### Results (Sec. V)

14. **Must: line 356.** "fuzzy TOPSIS, which discounts differences inside the measurement uncertainty" is not supported. Widening a fuzzy number changes its vertex distance to the ideals in either direction; nothing is discounted. Reword it, e.g.: "fuzzy TOPSIS, which ranks on the measured intervals rather than the point values". For a principled uncertainty claim, add SMAA with stochastic criteria (Ideas #5).
15. **Should: Generalisation (Sec. V-F).** Cite MAGE, Shen et al., Al Ali et al. and Morloher et al. as independent evidence that held-out-domain human text is falsely flagged. MAGE shows that re-fitting the threshold on a handful of in-domain human texts recovers much of the loss; see Ideas #2.
16. **Should: Explainability (Sec. V-G).** State that the DistilBERT LIME results agree with Schoenegger et al. on different data and detectors. Your result adds that LIME is adequate on linear models (occlusion Spearman about 0.85).

### Limitations and Conclusion (Sec. VI–VII)

17. **Must: answer the RQs.** Answer RQ1–RQ4 explicitly in the Conclusion, one sentence each.
18. **Should: limitations.** Add three:
    - the decision threshold is fixed at 0.5 (unless Ideas #1 is done);
    - explanations come from LIME only (unless Ideas #6 is done);
    - closely related work (Voznyuk & Grabovoy, Shen et al., Morloher et al., Schoenegger et al.) is still a preprint.

## 3. Ideas and gaps you can add

No idea below needs annotation or scraping. Each uses released data, your saved models or your existing outputs. Note that probabilities are **not** stored in `results/`, so ideas 1–2 re-score with the saved models. Full details are in the *Ideas & Gaps* sheet.

| # | Idea | Source | Effort (M4) | RQ | Recommendation |
|---|---|---|---|---|---|
| 1 | **Sensitivity at fixed FAR (1%, 5%)**, thresholds fit on validation human texts; re-run TOPSIS | Tufts 2025, RAID, Binoculars | 1–2 h | RQ1 | **Add now.** This is the most likely reviewer question: is DistilBERT's 18% FAR just its 0.5 threshold? |
| 2 | Few-shot threshold re-calibration on the held-out domain | MAGE 2024, Shen 2026 | 1–2 h | RQ3 | Add now, together with #1 |
| 3 | **FAR on non-native writing** with released essays: Liang's TOEFL-91 vs Hewlett-88 (MIT), and Pratama's 72 abstracts; Fisher exact test + Holm | Liang 2023, Pratama 2025, Al Ali 2026 | 2–3 h | RQ1, RQ3 | **Add now.** It removes your own stated limitation. Report it as an out-of-domain stress test. |
| 4 | Method agreement: VIKOR, PROMETHEE II and Borda, plus entropy or CRITIC weights; Kendall's τ against TOPSIS | Peng 2011, Mohammed 2026, Anderková 2025 | 1–2 h | RQ2 | Add now |
| 5 | SMAA with stochastic criteria: first-rank acceptability, confidence factors | Lahdelma 1998 | 2–4 h | RQ2 | Add now; it replaces the line-356 claim |
| 6 | SHAP (Partition) as a second explainer, through the same tests | Schoenegger 2024/26 | about half a day of code, ~15 min compute | RQ4 | Add if time allows; it separates "DistilBERT is hard to explain" from "LIME is weak" |
| 7 | LIME sample-size sweep (500–5000) | Burger 2023 | ~2 h compute | RQ4 | Optional |
| 8 | ERASER sufficiency and an AOPC deletion curve | DeYoung 2020, Hooker 2019 | minutes to half a day | RQ4 | Optional |
| 9 | Format-counterfactual check on raw vs normalised RAID | Voznyuk & Grabovoy 2026 | 1 h quick check, about 1 day in full | RQ3 | Optional (the quick check is worth it) |
| 10 | FAR on RAID's attacked human texts | RAID | half a day + 11.8 GB download | RQ3 | Future work |
| 11 | Fast-DetectGPT (GPT-Neo-2.7B) as a fifth, zero-shot candidate. The default Binoculars Falcon-7B pair needs ~28 GB and does not fit the M4. | Bao 2024, Hans 2024 | 3–5 days | RQ1, RQ3 | Future work |

Recommended minimum: #1, #3, #4 and #5, about one working day in total.

**Gaps the paper can claim outright** (writing only):

- whether explanation quality, measured rather than rated, changes which AI-text detector should be deployed;
- how robust an MCDM model choice is to re-drawn data splits and to distribution shift;
- LIME's reliability on classical TF-IDF detectors versus transformers, checked against exact attributions.

**Gaps to leave as future work:**

- student and non-native corpora beyond the released essays;
- zero-shot detectors;
- adversarial attacks;
- gradient-based attributions for the transformer.

## 4. New references (ready to paste)

Every entry below was checked against its publisher, ACL Anthology, PMLR or arXiv page, and every DOI resolves.

**Key map.** The `.tex` now uses these keys: b32 Wu, b33 DetectRL, b34 MAGE, b35 Al Ali, b36 Pratama, b37 Voznyuk, b38 Schoenegger, b39 Burger, b40 Jacovi, b41 Mohammed, b42 Anderková, b43 Chatterjee. Tufts, Alikhanov, Shen and Morloher are not cited yet; they belong to the **Should** items. If you add them, give them b44 onwards, and copy the text from the entries below but change the key. Three are preprints (marked); say so in the text.

```latex
\bibitem{b32} J. Wu, S. Yang, R. Zhan, Y. Yuan, L. S. Chao, and D. F. Wong, ``A survey on LLM-generated text detection: Necessity, methods, and future directions,'' \textit{Computational Linguistics}, vol. 51, no. 1, pp. 275--338, 2025, doi: 10.1162/coli\_a\_00549.
\bibitem{b33} J. Wu, R. Zhan, D. F. Wong, S. Yang, X. Yang, Y. Yuan, and L. S. Chao, ``DetectRL: Benchmarking LLM-generated text detection in real-world scenarios,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track}, vol. 37, 2024.
\bibitem{b34} Y. Li, Q. Li, L. Cui, W. Bi, Z. Wang, L. Wang, L. Yang, S. Shi, and Y. Zhang, ``MAGE: Machine-generated text detection in the wild,'' in \textit{Proc. 62nd Annu. Meeting Assoc. Computational Linguistics (ACL)}, Bangkok, Thailand, 2024, pp. 36--53.
\bibitem{b35} A. Al Ali, J. Helcl, and J. Libovick\'y, ``Different time, different language: Revisiting the bias against non-native speakers in GPT detectors,'' in \textit{Proc. 19th Conf. European Chapter Assoc. Computational Linguistics (EACL): Student Research Workshop}, Rabat, Morocco, 2026, pp. 277--291.
\bibitem{b36} B. Tufts, X. Zhao, and L. Li, ``A practical examination of AI-generated text detectors for large language models,'' in \textit{Findings Assoc. Computational Linguistics: NAACL 2025}, Albuquerque, NM, USA, 2025, pp. 4839--4856.
\bibitem{b37} A. Voznyuk and A. Grabovoy, ``Measuring artifact reliance in machine-generated text detectors,'' arXiv preprint arXiv:2610.13583, 2026.
\bibitem{b38} A. Alikhanov, A. Amangeldi, D. Demeubay, D. Akhmetzhan, N. Moldakhmetov, O. Polat, and G. Zharas, ``AI generated text detection,'' arXiv preprint arXiv:2601.03812, 2026.
\bibitem{b39} Z. Shen, M. Wang, S. Zou, and Y. Bu, ``Rethinking AI-generated text detection: A strong baseline and the distribution-shift problem that remains,'' arXiv preprint arXiv:2607.03680, 2026.
\bibitem{b40} L. Schoenegger, Y. Xia, and B. Roth, ``An evaluation of explanation methods for black-box detectors of machine-generated text,'' arXiv preprint arXiv:2408.14252, 2024.
\bibitem{b41} C. Burger, L. Chen, and T. Le, ```Are your explanations reliable?' Investigating the stability of LIME in explaining text classifiers by marrying XAI and adversarial attack,'' in \textit{Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)}, Singapore, 2023, pp. 12831--12844.
\bibitem{b42} A. Jacovi and Y. Goldberg, ``Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness?'' in \textit{Proc. 58th Annu. Meeting Assoc. Computational Linguistics (ACL)}, 2020, pp. 4198--4205.
\bibitem{b43} N. Morloher, J. Reschke, and M. Mady, ``Specificity bias and the Wikipedia paradox: An xAI analysis of AI text detectors under domain shift,'' arXiv preprint arXiv:2611.03280, 2026.
\bibitem{b44} H. J. Mohammed, R. R. N. Alogaili, M. S. Jabbar, and S. Manickam, ``An explainable multi-criteria decision-making framework for evaluating malware detection models across heterogeneous datasets,'' \textit{Mathematical and Computational Applications}, vol. 31, no. 5, Art. no. 184, 2026.
\bibitem{b45} V. Anderkov\'a, F. Babi\v{c}, Z. Parali\v{c}ov\'a, and D. Javorsk\'a, ``Intelligent system using data to support decision-making,'' \textit{Applied Sciences}, vol. 15, no. 14, Art. no. 7724, 2025.
\bibitem{b46} S. Chatterjee, E. R. Colombo, and M. M. Raimundo, ``Multi-criteria rank-based aggregation for explainable AI,'' in \textit{Proc. Int. Joint Conf. Neural Networks (IJCNN)}, 2025, pp. 1--10.
\bibitem{b47} A. R. Pratama, ``The accuracy-bias trade-offs in AI text detection tools and their impact on fairness in scholarly publication,'' \textit{PeerJ Computer Science}, vol. 11, Art. no. e2953, 2025.
```

Preprints: b37, b38, b39, b40 and b43 are arXiv-only. Cite them as preprints. If the paper must cite only peer-reviewed work, keep b40 (the closest prior work, which has to be acknowledged) and drop the others.

## 5. Checklist

- [ ] §1: reword C2 and C4 and add the novelty statement.
- [ ] §2 items 3, 6, 7, 9, 10, 14, 17 (the **Must** items).
- [ ] §4: add the references and renumber the related-work table keys.
- [ ] §3: run ideas #1, #3, #4 and #5, if time allows, and add their numbers.
- [ ] Recompile and check the page count. The related-work table adds about 0.2 page; if the paper runs over, shorten the Literature Survey prose that the table now covers.
