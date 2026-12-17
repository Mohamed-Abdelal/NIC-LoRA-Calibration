# Phase 5 Adversarial Mock Reviews & Revision Response

This document records two independent, conference-bar adversarial mock reviews scored strictly against the course grading rubric (`project_guidelines.pdf`, `review_form.pdf`) prior to Phase 5 revisions, followed by a complete line-by-line **Revision Response** logging every fix applied to `paper/`, `README.md`, and the repository.

- **Manuscript audited:** *Noise-Inverted Calibration for Low-Rank Adapters Under Label Noise* (pre-Phase 5 draft, `paper/build/main_review.pdf` & `main_camera_ready.pdf`)
- **Team (4 students + Instructor):** Mohamed Adel Abdelal, Abdullah Abdelmalik, Ali Samy, Yousef Khaled Abdelaziz, Dr. Essam Abdellatef
- **Target venue:** ACL Rolling Review (ARR) Main Track (fallback: ACL/EMNLP/ICLR Uncertainty or Trustworthy NLP Workshop)

---

## Independent Review 1 — Calibration Theory & Methodology Skeptic

**Team:** NIC-LoRA Team (Mohamed Adel Abdelal, Abdullah Abdelmalik, Ali Samy, Yousef Khaled Abdelaziz; Instructor: Dr. Essam Abdellatef)
**Paper:** Noise-Inverted Calibration for Low-Rank Adapters Under Label Noise
**Reviewer:** Reviewer 1 (Calibration Theory & Statistical Methodology)
**Date:** December 17, 2026

### Summary
The paper investigates post-hoc probability calibration for Low-Rank Adaptation (LoRA) versus full fine-tuning (FFT) of encoder language models when both training and validation splits contain class-conditional label noise. It proposes Noise-Inverted Calibration (NIC), a two-step post-hoc method that estimates the noise transition matrix $\hat{T}$ from 95th-percentile validation anchor points and fits a single scalar temperature $\tau^\star$ by minimizing forward-corrected negative log-likelihood (NLL) on the noisy validation set, preserving Top-1 predictions. Across 465 five-seed runs on SST-2, AG News, and zero-shot IMDb OOD transfer using RoBERTa-base and BERT-base-uncased, the authors show that noisy-validation Vanilla Temperature Scaling (TS) consistently fails, whereas pairing LoRA with label smoothing (LS) or capacity-scaled Rank-LS resolves raw-CE anchor over-sharpening and enables NIC to achieve near-oracle ECE. The paper also maps an empirical compatibility taxonomy across NIC, Joint-TransTS, Direct $\hat{T}^{-1}$ inversion, and noise-robust training losses (GCE, Forward correction).

### Strengths
- **Clear problem motivation and practically relevant noisy-validation setting (T1, T3):** Most NLP calibration work assumes a clean validation split; testing post-hoc calibration strictly under matched noisy validation without clean-label leakage is a concrete, under-studied failure mode.
- **Sharp empirical discovery of the anchor--smoothing interaction and GCE/Forward incompatibility (T1, I3):** Showing that raw CE anchors underestimate $\eta$ by $0.05$--$0.09$, that LS/Rank-LS restores $\|\hat{T}_{\text{full}} - T_{\text{true}}\|_F \le 0.062$, and that clean-posterior losses (GCE, Forward) cause anchor saturation ($\hat{T} \to I$) provides genuine mechanistic insight rather than a black-box leaderboard claim.
- **Strong, honest 4-way comparator coverage on identical logits (T3, I2):** Including `Joint-TransTS`, `Direct-T_s^{-1}`, `Direct-T_f^{-1}`, `Oracle-T`, and `Oracle-Clean-TS` on the exact same saved validation/test logits isolates post-hoc behavior cleanly with zero confounding from training variance.
- **Transparent reporting of negative results (I3):** Explicitly reporting that noisy-validation early stopping prevents the hypothesized LoRA-vs-FFT confidence sign flip—and instead exposes monotonic memorization suppression—reflects strong scientific discipline.

### Weaknesses
1. **[Major — I3, R2] Overclaim on "every training loss" for Vanilla TS degradation:** The Abstract, Introduction (Contribution 1), and Conclusion claim Vanilla TS "consistently *degrades* clean-test ECE relative to uncalibrated logits across every noisy regime, dataset, backbone, and training loss." Your own Table 2 and Appendix Tables 5--6 directly contradict this for `LS` and `Rank-LS` models: on 14 of 20 noisy LS/Rank-LS rows (e.g., AG News LoRA-LS `sym_0.3`: Uncal `33.62%` vs.\ Van-TS `27.64%`; SST-2 LoRA-LS `sym_0.2`: `21.99%` vs.\ `19.58%`), Vanilla TS actually *lowers* ECE relative to uncalibrated logits (because LS over-smooths beyond $\eta$, and Van-TS pulls confidence back toward $1-\eta$, still leaving catastrophic `11.66%`--`27.64%` ECE).
   - *Fix:* Qualify the strict degradation claim accurately to **all 52/52 noisy CE, GCE, and Forward conditions** (0 exceptions), and state that across **all 72/72 noisy conditions (including LS/Rank-LS)** Vanilla TS locks in severe residual miscalibration (`9.27%`--`28.90%` ECE).
2. **[Major — T2, R2] Reversed reliability-diagram direction in Figure 1 caption:** Figure 1's caption states *"Vanilla TS pushes probabilities further below the diagonal (severe under-confidence)"*. In a standard reliability diagram (Confidence on the $x$-axis, Accuracy on the $y$-axis), bars **above** the diagonal ($y > x$, Accuracy $>$ Confidence) indicate under-confidence—as visibly shown in Figure 1 itself!
   - *Fix:* Correct Figure 1's caption to state that Vanilla TS shifts predicted probabilities leftward, pushing accuracy bars further **above** the diagonal (exacerbating under-confidence).
3. **[Major — T2] Mathematical edge-case error in Proposition 2 and under-stated assumptions in Proposition 1:**
   - Proposition 2 states *"under symmetric noise ($\eta < \frac{K-1}{K}$)... with strict inequality whenever $\max_k p_k(x) > 1/K$"*. When $\eta = 0$, $m(x) - \tilde{m}(x) = 0$, so strict inequality fails! It requires $0 < \eta < \frac{K-1}{K}$ (or explicit $\eta > 0$). Also, $\arg\max$ preservation holds up to tie-breaking when the clean maximizer is unique.
   - Proposition 1 omits the explicit class-conditional independence assumption ($\tilde{y} \perp x \mid y$) and conflates population accuracy $P(h(x)=\tilde{y})$ with finite-sample validation accuracy $\widehat{\mathrm{Acc}}_{\text{noisy}}(h)$.
   - *Fix:* Tighten Proposition 1 and Proposition 2 statements and proofs in Section 3 and Appendix C to state $\tilde{y} \perp x \mid y$, $0 < \eta < \frac{K-1}{K}$ for strict under-confidence, tie-handling, and finite-sample expectation vs.\ population accuracy.
4. **[Moderate — T2] Algorithm 1 and Equation (1) minor specification gaps for standalone re-implementation:** Equation (1) writes $\hat{T}_{\text{full}}[c,:] = \frac{1}{|A_c|}\sum_{i\in A_c} q(x_i)$ while $q(x_i)$ is defined as a column vector (missing transpose $q(x_i)^\top$), omits the numerical clipping floor ($10^{-6}$) before row renormalization, leaves $\epsilon$ in $\hat{\eta}$ clipping unspecified ($\epsilon=10^{-3}$), and omits the exact 1-D optimization details ($\log\tau \in [\log 0.05, \log 10.0]$ via bounded Brent search with $10^{-12}$ log floor). Also note explicitly why NIC never needs to invert $\hat{T}$ (avoiding numerical instability when $\hat{T}$ is ill-conditioned).
   - *Fix:* Add the transpose, explicit numerical constants ($10^{-6}$, $\epsilon=10^{-3}$, $10^{-12}$), and bounded $\log\tau$ Brent search directly into Section 3.2 and Algorithm 1.
5. **[Moderate — I3, T2] Deeper scrutiny needed on NIC vs.\ `Direct-T_f^{-1}`, `Joint-TransTS`, and uncalibrated GCE/Forward:**
   - On raw CE under `asym_0.3`, `Direct-T_f^{-1}` crushes scalar `NIC-Full` on both ECE and NLL (SST-2 LoRA-CE: `2.43%` vs.\ `13.58%` ECE, `0.1881` vs.\ `0.2981` NLL; AG News LoRA-CE: `6.50%` vs.\ `8.33%` ECE, `0.3880` vs.\ `0.4234` NLL). Even on AG News `LoRA-RankLS` `asym_0.3`, `NIC-Full` wins on ECE (`2.37%` vs.\ `5.62%`) but *loses* on NLL (`0.3861` vs.\ `0.3331`) and Top-1 accuracy (`90.98%` vs.\ `91.42%`). Why? Because scalar $\tau$ cannot shift class-specific decision boundaries or undo asymmetric logit bias; an asymmetric post-hoc method must weigh ECE + Top-1 preservation against NLL/prior correction.
   - Similarly, on raw CE under `sym_0.3`, `Joint-TransTS` beats `NIC-Sym` substantially (`3.69%` vs.\ `14.87%` on SST-2; `3.11%` vs.\ `8.61%` on AG News), and uncalibrated `LoRA-GCE` achieves `1.95%` ECE on SST-2 `sym_0.3` and `1.85%` on AG News `asym_0.3`. The paper notes these trade-offs, but should sharpen *why* uncalibrated GCE/Forward fail as standalone defaults (clean/OOD over-confidence + asymmetric Forward breakdown) and explain the scalar-$\tau$ vs.\ matrix-inversion NLL trade-off on asymmetric noise explicitly in Section 5.2 and Limitations.
6. **[Minor — I2] Statistical power floor of Wilcoxon signed-rank at $n=5$ seeds:** At $n=5$, the exact minimum two-sided Wilcoxon signed-rank $p$-value is $2/2^5 = 0.0625$ (and Holm-adjusted Wilcoxon is at least $0.0625$--$0.375$), so nonparametric Wilcoxon can *never* pass $\alpha=0.05$ regardless of effect size. While Appendix Table 9 notes this floor, Section 4 should explicitly justify relying primarily on Holm-corrected paired $t$-tests, Cohen's $d_z$, and 95% paired bootstrap CIs alongside the $n=5$ directional unanimity ($5/5$ seeds, $p_{\text{Wilcox}}=0.0625$).
   - *Fix:* Add a concise methodological note in Section 4 (Metrics and Statistical Testing) explaining the $n=5$ Wilcoxon $0.0625$ floor and how directional unanimity complements paired $t$-tests and bootstrap CIs.

### Questions for the Authors (Directed for Presentation Q&A)
1. *(For Mohamed Adel Abdelal — Methodology & Theory):* Why does `NIC-Full` beat `Direct-T_f^{-1}` on ECE (`2.37%` vs.\ `5.62%`) yet have higher NLL (`0.3861` vs.\ `0.3331`) on AG News `LoRA-RankLS` `asym_0.3`, and could a hybrid temperature + regularized prior-bias shift close that NLL gap without causing Top-1 regressions on BERT LoRA-LS?
2. *(For Abdullah Abdelmalik — Calibration & Statistical Analysis):* Given that $n=5$ seeds imposes a hard $p=0.0625$ floor on two-sided Wilcoxon tests, how sensitive are your main `LoRA-RankLS + NIC` vs.\ `Vanilla TS` and `Direct-T_f^{-1}` conclusions to normality assumptions, and do Adaptive ECE and Brier score yield identical rankings?
3. *(For Ali Samy — Training Baselines & Loss Interactions):* Uncalibrated `LoRA-GCE` achieves `1.85%` ECE on AG News `asym_0.3` and `1.95%` on SST-2 `sym_0.3` without any post-hoc calibration—why shouldn't a practitioner simply deploy uncalibrated GCE instead of `LoRA-RankLS + NIC`?

### Limitations and Ethics
The Limitations section is unusually specific and honest, covering synthetic class-conditional noise, encoder scale, CE anchor bias and clean-LS inflation, GCE/Forward incompatibility, scalar temperature vs.\ asymmetric prior shift, and the excluded `DebertaV2` bug. Ethical Considerations appropriately discuss downstream safety in triage/moderation, public benchmark licenses, and transparent LLM-use disclosure. No privacy or misuse red flags were found.

### Scores (Pre-Revision Assessment)
| Code | Criterion | Weight | Level | Marks | Justification |
|---|---|---:|---:|---:|---|
| R1 | Structure | 1 | 3 | 0.75 | Clean ACL template & 8-page main body, but missing Acknowledgements section & code URL in paper. |
| R2 | Content and writing | 1 | 3 | 0.75 | Clear prose overall, but Fig. 1 diagonal reversed and "every training loss" Vanilla TS overclaim. |
| T1 | Novelty and positioning | 1 | 4 | 1.00 | Original noisy-val LoRA calibration study; crisp positioning vs.\ TransTS, Direct-$T^{-1}$, and GCE/Fwd. |
| T2 | Method design and soundness | 2 | 3 | 1.50 | Sound formulation, but Prop. 2 missing $\eta>0$ condition and Alg. 1 missing exact numerical constants/transpose. |
| T3 | Experimental design | 1 | 4 | 1.00 | Falsifiable RQs, symmetric $2\times 4$ baselines + Rank-LS, equal Optuna budgets, zero-leakage protocol. |
| I1 | Implementation and reproducibility | 1 | 3 | 0.75 | Strong codebase & logs, but paper lacks code link and README needs single-command table/fig regeneration. |
| I2 | Experimental rigor | 2 | 4 | 2.00 | 465 five-seed runs, 2 backbones, OOD transfer, Holm-corrected tests; clarify $n=5$ Wilcoxon floor in Sec. 4. |
| I3 | Results analysis | 1 | 3 | 0.75 | Strong mechanistic & qualitative analysis, docked for Vanilla TS overclaim across LS/Rank-LS rows. |
| P1 | Presentation (team) | 1 | -- | -- | *Pending Week 13 live talk & Q&A.* |
| | **Paper subtotal (excl. P1)** | **10** | | **8.50 / 10** | *(T+I = 7.00 / 8; all T & I $\ge 3$, R1 & R2 $\ge 3$)* |

**Readiness recommendation (computed, pre-revision):** **Main track** *(borderline: T+I = 7.00/8 exact threshold; fixing Weaknesses 1--4 cleanly raises R1, R2, T2, I1, I3 to Level 4).*
**Reviewer confidence:** 4 / 5

---

## Independent Review 2 — NLP Empirical Rigor, Course Rubric & Reproducibility Auditor

**Team:** NIC-LoRA Team (Mohamed Adel Abdelal, Abdullah Abdelmalik, Ali Samy, Yousef Khaled Abdelaziz; Instructor: Dr. Essam Abdellatef)
**Paper:** Noise-Inverted Calibration for Low-Rank Adapters Under Label Noise
**Reviewer:** Reviewer 2 (Empirical Rigor, Course Rubric & Reproducibility Audit)
**Date:** December 17, 2026

### Summary
This paper empirically evaluates post-hoc calibration of LoRA and full fine-tuning under symmetric (10%--30%) and asymmetric (30%) synthetic label noise when only noisy validation labels are available. Using a zero-leakage experimental harness covering 21 Optuna hyperparameter studies (216 trials) and 465 five-seed training runs across SST-2, AG News, and zero-shot IMDb OOD transfer on `roberta-base` and `bert-base-uncased` (42.68 A100 GPU-hours), the authors propose Noise-Inverted Calibration (NIC) and demonstrate a strong synergy between LoRA, label smoothing / Rank-LS, and NIC. The manuscript includes an 8-page main body, a 10-item Reproducibility Checklist, proofs, extended tables, and a qualitative prediction-flip audit.

### Strengths
- **Exceptional experimental hygiene and compute transparency (I2, I1):** Zero-overlap deduplicated frozen splits, hardcoded `allow_test=False` across all 21 Optuna studies, 0 NaNs across 465 runs, exact hardware/VRAM accounting (42.68 A100 GPU-h), and 13 automated CPU verification tests set a very high reproducibility bar.
- **Strong secondary-backbone validation and OOD evaluation (T3, I2):** Replicating core findings on `bert-base-uncased` (45 runs + IMDb OOD) and evaluating zero-shot SST-2$\to$IMDb transfer substantially strengthens generalizability within encoder PLMs.
- **Concrete qualitative error and flip analysis (I3):** Seed-42 flip audits comparing Direct-$T_f^{-1}$ against Top-1-preserving NIC-Full—together with real misclassified text snippets—clearly illustrate practical failure modes (lexical alignment with asymmetric flips and 128-token truncation on IMDb).
- **Honest exclusion of `deberta-v3-small` with root-cause attribution (I2, I3):** Documenting the upstream `transformers 5.x` `DebertaV2` padding-mask CUDA softmax NaN bug and isolating those runs separately rather than hiding them is exemplary scientific practice.

### Weaknesses
1. **[Critical — I2, I1] 37 standard-deviation transcription errors in Appendix Table 7 (`tab:rq3_rank`):** Cross-checking `paper/sections/09_appendix.tex` lines 286--298 against `results/final/aggregated_summary.json` and `results/tables/table3_rq3_rank_sweep.tex` reveals **37 mismatched `± std` entries** (and 1 mean rounding slip: AG News $r=64$ $\hat{\eta}$ is `0.13 ± 0.02`, not `0.14 ± 0.01`). For example, SST-2 $r=1$ Gap is listed as `-14.65 ± 1.24` instead of the executed `-14.65 ± 0.55`, and Van-TS ECE as `19.33 ± 0.56` instead of `19.33 ± 0.98`. All other 8 tables match JSON verbatim, proving this was a manual transcription error in `tab:rq3_rank`.
   - *Fix:* Replace `tab:rq3_rank` rows verbatim with the exact auto-generated numbers from `results/tables/table3_rq3_rank_sweep.tex` and re-run programmatic verification until 0 mismatches remain.
2. **[Major — R1, R2] Figure 2 (`fig4`) caption contradicts the plotted panels, and Table 2 bolding is inconsistent:**
   - Figure 2's caption (`05_results.tex` line 67) claims Panel (a) shows LS/Rank-LS error `0.049--0.062` and GCE/Forward `0.42--0.69`, and Panel (b) shows *"LoRA-RankLS + NIC-Full reaches 2.37% ECE"*. In reality, Panel (a) plots **AG News $\eta=0.3$ only**, where RankLS is `0.062`, LS is `0.133--0.141`, and GCE/Forward are `0.52--0.69`; and Panel (b) plots **SST-2 and AG News LoRA-CE** (not Rank-LS!), where AG News NIC-Full is `8.33%` and Dir-$T_f^{-1}$ is `6.50%`.
   - Similarly, Appendix Figure 3 (`fig3_noise_sweep_ece.pdf`) also plots `LoRA-LS + NIC-Sym` / `LoRA-RankLS + NIC-Sym` (at $\eta \in \{0,20,30\}\%$), and Appendix Figure 5 (`fig5_ood_imdb_calibration.pdf`) does not plot GCE in Panel (b)—their captions should state this accurately.
   - Table 2 (`05_results.tex`) bolds the best ECE on only 9 of 17 rows and never explains what bold indicates, creating an appearance of selective highlighting.
   - *Fix:* Rewrite captions of Figures 2, 3, and 5 to match the exact plotted series/numbers verbatim, bold the best deployable ECE in **every** row of Table 2, and state *"Best deployable ECE per row in bold"* in Table 2's caption.
3. **[Major — R1, I1] Course template, 5-author metadata, BibTeX capitalization, and README compliance gaps:**
   - `paper/main.tex` and `08_statements.tex` list only a single author instead of all 4 students + Professor last with per-member CRediT roles and one-line descriptions (required by `project_guidelines.pdf` Sec. 5 & 9).
   - `\section*{Acknowledgements}` (`\anonymousfalse` only) is missing from `08_statements.tex`.
   - No code repository URL appears in the paper (needs GitHub URL under `\anonymousfalse` and `anonymous.4open.science` placeholder under `\anonymoustrue`).
   - `paper/references.bib` contains 1 unused key (`sanh2019distilbert`), 9 entries with unprotected acronym capitalization (`LoRA`, `RoBERTa`, `BERT`, `DeBERTaV3`, `ELECTRA`, `TransTS`) that `acl_natbib.bst` silently lowercases, and raw Unicode en-dashes/diacritics.
   - `README.md` still displays an outdated Phase 4A status banner (*"450 Colab A100 runs + 20 tuned studies... awaiting approval before Phase 4B"*) and lacks a single copy-pasteable command to regenerate all tables and figures on a clean CPU machine (I1 Level 4 bar).
   - *Fix:* Update `main.tex` and `08_statements.tex` with all 5 authors, CRediT roles, Acknowledgements, and conditional code URL; clean `references.bib`; update `README.md` with accurate 465-run / 21-study status and a one-command regeneration script/command.
4. **[Moderate — I3] Clean BERT `LoRA-LS` edge case ($\hat{\eta}=0.087$, IMDb OOD `12.27%` ECE) needs sharper diagnostic discussion:** On clean SST-2, BERT `LoRA-LS` inflates anchor noise to $\hat{\eta}=0.087$, yielding `5.99%` ID ECE (vs.\ `2.08%` BERT LoRA-CE) and **`12.27%` IMDb OOD ECE** (worse than Uncal `5.30%` and Van-TS `6.92%`!). Limitations item 3 briefly notes ID `5.99%`, but omits the dramatic clean OOD degradation (`12.27%`), which is an important warning against applying fixed $\varepsilon=0.2$ LS + NIC when training data may actually be clean!
   - *Fix:* Highlight the clean BERT `LoRA-LS` $\hat{\eta}=0.087$ ID (`5.99%`) and OOD (`12.27%`) inflation explicitly in Section 5.3 and Limitations item 3, contrasting it with Rank-LS's milder clean inflation on RoBERTa (`0.029` SST-2 / `0.067` AG News).
5. **[Minor — R2, I2] Scope of reported metrics and synthetic/encoder claim boundaries:** Section 4 states *"We report 5-seed mean $\pm$ std for Accuracy, Macro-F1, 15-bin ECE, Adaptive ECE, NLL, Brier score..."*, yet Macro-F1, Adaptive ECE, and Brier never appear in any manuscript table. Also, ensure `05_results.tex` line 103 scopes the GCE/Forward range ($\hat{\eta}\in[0,0.036]$, Frobenius $0.33$--$0.69$) explicitly to symmetric LoRA-GCE/LoRA-Fwd (since `asym_0.3` AG News LoRA-GCE reaches Frobenius $0.788$ and LoRA-Fwd has $\hat{\eta}=0.173$).
   - *Fix:* Clarify in Section 4 that Macro-F1, Adaptive ECE, and Brier are logged in every run artifact (with Adaptive ECE and Brier confirming identical rankings in `aggregated_summary.json` and `significance_summary.json`), and scope the GCE/Forward numeric ranges in Section 5.2 precisely.

### Questions for the Authors (Directed for Presentation Q&A)
1. *(For Yousef Khaled Abdelaziz — Secondary Backbone, OOD & Error Analysis):* On clean SST-2, BERT `LoRA-LS` produces $\hat{\eta}=0.087$ and degrades IMDb OOD NIC-Sym ECE to `12.27%` (vs.\ `5.30%` uncalibrated). In a real deployment where you do not know whether labels are clean or noisy, how would you detect this false-positive $\hat{\eta}$ inflation?
2. *(For Yousef Khaled Abdelaziz — Secondary Backbone Selection):* Could you walk through how you confirmed that the `microsoft/deberta-v3-small` `NaN` failure was strictly an upstream `transformers 5.x` padding-mask bug rather than an instability of LoRA or NIC, and why `bert-base-uncased` is an unbiased replacement?
3. *(For Ali Samy — Experimental Setup & Reproducibility):* How can an external reviewer reproduce all 8 LaTeX tables and all 5 vector figures from your saved `results/` JSON logs on a CPU-only laptop in one command, and what prevents any test-set leakage during Optuna tuning?

### Limitations and Ethics
The Limitations section honestly bounds claims to synthetic class-conditional noise and two encoder-scale backbones (110M--125M), clearly disclosing the `DebertaV2` exclusion. Expanding Limitation 3 to include the clean BERT `LoRA-LS` OOD degradation (`12.27%` ECE) will make it fully comprehensive. Ethical Considerations and the LLM-Use Statement are transparent and compliant with course and ARR rules.

### Scores (Pre-Revision Assessment)
| Code | Criterion | Weight | Level | Marks | Justification |
|---|---|---:|---:|---:|---|
| R1 | Structure | 1 | 3 | 0.75 | Required order mostly met, but missing Acknowledgements, 5-author block, code URL, and BibTeX casing. |
| R2 | Content and writing | 1 | 3 | 0.75 | Precise writing overall, but Fig. 2 caption mismatches panels and Table 2 bolding is inconsistent. |
| T1 | Novelty and positioning | 1 | 4 | 1.00 | Well-positioned empirical + methodological contribution with up-to-date 2024--2026 citations. |
| T2 | Method design and soundness | 2 | 4 | 2.00 | Clear algorithm, clean 4-way taxonomy, lightweight O(nK) CPU cost; minor notation polish needed. |
| T3 | Experimental design | 1 | 4 | 1.00 | Cohesive RQ1--RQ3 design, equal tuning budgets, symmetric baselines, rank sweep, OOD, 2nd backbone. |
| I1 | Implementation and reproducibility | 1 | 3 | 0.75 | Clean tests and configs, but outdated README status and missing one-command full regeneration. |
| I2 | Experimental rigor | 2 | 3 | 1.50 | Strong 465-run design & zero leakage, docked from 4 due to 37 transcribed std errors in Appendix Table 7. |
| I3 | Results analysis | 1 | 3 | 0.75 | Thorough qualitative & error analysis, but needs sharper clean BERT LoRA-LS OOD & GCE range accuracy. |
| P1 | Presentation (team) | 1 | -- | -- | *Pending Week 13 live talk & Q&A.* |
| | **Paper subtotal (excl. P1)** | **10** | | **8.50 / 10** | *(T+I = 7.00 / 8; fixing Appendix Table 7, captions, README, and authorship brings R1--I3 to Level 4)* |

**Readiness recommendation (computed, pre-revision):** **Main track** *(borderline: T+I = 7.00/8; resolving the critical Table 7 std bug and major R1/R2/I1/I3 items moves the manuscript solidly to Level 4 across all criteria).*
**Reviewer confidence:** 5 / 5

---

## Revision Response (Phase 5 Execution Log)

Every concrete weakness, transcription bug, mathematical edge case, caption mismatch, BibTeX formatting issue, and compliance gap raised across Stage 1 and Independent Reviews 1--2 was resolved directly in `paper/`, `README.md`, and `docs/` (with zero edits to `results/`):

| # | Source | Issue Identified | Action Taken & Files Updated | Verification |
|---|---|---|---|---|
| 1 | Stage 1 / R2-W1 (Critical) | 37 mismatched `± std` entries + 1 rounded $\hat{\eta}$ (`0.14` vs.\ `0.13` on AG News $r{=}64$) in Appendix Table `tab:rq3_rank` | Replaced all 12 rows verbatim from verified `results/tables/table3_rq3_rank_sweep.tex` / `aggregated_summary.json` (`paper/sections/09_appendix.tex`) | Programmatic audit across all 9 tables & prose: **0 numeric mismatches** |
| 2 | Stage 1 / R1-W1 (Major) | Overclaim that Vanilla TS degrades ECE relative to uncalibrated logits across *"every training loss"* (contradicted by 14/20 noisy LS/Rank-LS rows where uncalibrated LS starts above $\eta$) | Scoped strict degradation precisely to **all 52/52 noisy CE, GCE, and Forward conditions** and documented severe residual miscalibration (`9.27%--28.90%` ECE) across **all 72/72 noisy conditions** (`00_abstract.tex`, `01_introduction.tex`, `05_results.tex`, `06_conclusion.tex`) | Verified programmatically against all 72 noisy groups in `aggregated_summary.json` (`0` violations on 52/52 CE/GCE/Fwd) |
| 3 | Stage 1 / R1-W2 (Major) | Figure 1 reliability diagram caption reversed diagonal direction (*"below the diagonal"* for under-confidence) | Corrected caption to *"shifts probabilities leftward, pushing accuracy bars further above the diagonal (severe under-confidence)"* (`05_results.tex`) | Visually confirmed against `fig1_reliability_diagrams.png` and rendered `rev_p-06.png` |
| 4 | Stage 1 / R2-W2 (Major) | Figure 2 (`fig4`) caption mismatched plotted panels (Panel (a) is AG News `sym_0.3`, Panel (b) is SST-2/AG News LoRA-CE, not Rank-LS); Table 2 bolded only 9/17 rows without caption legend; Figures 3 & 5 captions omitted series clarifications | Rewrote captions for Figures 2, 3, and 5 to match plotted series verbatim; bolded best deployable ECE in all 17/17 rows of Table 2 and added legend to caption (`05_results.tex`, `09_appendix.tex`) | Visually confirmed on rendered `rev_p-07.png` and source PNGs |
| 5 | Stage 1 / R1-W3, R1-W4 (Major/Mod) | Proposition 2 missing $\eta > 0$ condition for strict inequality; Proposition 1 missing explicit $\tilde{y} \perp x \mid y$ & finite-sample expectation; Algorithm 1 missing $q_i^\top$, clipping floor $10^{-6}$, $\epsilon=10^{-3}$, log floor $10^{-12}$, and bounded Brent search over $\log\tau$ | Tightened Propositions 1--2, Proofs in Appendix C, Eq. (1)--(2), and Algorithm 1 for standalone re-implementation (`03_method.tex`, `09_appendix.tex`) | Checked 1:1 against `src/calibration.py` lines 160--206; 0 `Overfull \hbox` |
| 6 | Stage 1 / R1-W5, R2-W4, R2-W5 (Mod/Minor) | Clean BERT `LoRA-LS` $\hat{\eta}=0.087$ IMDb OOD degradation (`12.27%` ECE) omitted; GCE/Fwd Frobenius range needed symmetric-noise scoping; Macro-F1/AECE/Brier listed as reported without appearing in tables; $n=5$ Wilcoxon $0.0625$ floor needed note in Section 4 | Added clean BERT `LoRA-LS` ID/OOD trade-off in Sec. 5.3 & Limitation 3; scoped GCE/Fwd ranges & uncalibrated GCE/Fwd trade-offs in Sec. 5.2; clarified logged vs.\ tabulated metrics & $n=5$ Wilcoxon floor in Sec. 4 (`04_setup.tex`, `05_results.tex`, `07_limitations.tex`) | Cross-checked against `aggregated_summary.json` and `phase4_error_analysis.json` |
| 7 | Stage 1 / R2-W3 (Major) | Single-author metadata; missing 4-student + Professor authorship, CRediT split, Acknowledgements (`\anonymousfalse` only), and conditional code URL (`\codeurl`); 1 unused BibTeX key (`sanh2019distilbert`), 9 unprotected acronym titles, and Unicode dashes/accents | Updated `main.tex` (2-line 5-author header + conditional `\codeurl` + empty PDF metadata in review mode), `08_statements.tex` (5-author CRediT + Acknowledgements under `\anonymousfalse`), `01_introduction.tex` & Appendix A (code URL), and `references.bib` (removed unused key, protected `{LoRA}`/`{RoBERTa}`/`{BERT}`/`{DeBERTaV3}`/`{ELECTRA}`/`{TransTS}`, pure ASCII LaTeX) | `0` BibTeX warnings, `0` unused/broken keys, `0` leaks in `main_review.pdf` text & raw PDF metadata/URIs |
| 8 | Stage 4 / R2-W3 (Major) | Outdated `README.md` status banner (`450 runs / 20 studies`) and missing single-command table/figure regeneration | Updated `README.md` with accurate 465-run / 21-study / 42.68 GPU-h summary, clean-machine CPU setup, single-command regeneration of all tables & figures, and verified Git size limits (`max tracked file = 7.03 MB < 25 MB`) | Verified `git diff --name-only results/` empty and offline CPU-only `pytest -v` (13/13 passed) |

### Post-Revision Verification Summary
- **Dual-Mode LaTeX Builds:**
  - `paper/build/main_review.pdf` (`\anonymoustrue`, synced to `paper/main_anon.pdf`): **18 pages** total; **8-page main body** (`Conclusion` ends on Page 8; `Limitations` starts on Page 9); **0** LaTeX errors, **0** LaTeX warnings, **0** `Overfull \hbox`, **0** undefined refs/citations, **0** BibTeX warnings; **0** anonymity leaks in extracted text, PDF metadata (`/Author`, `/Title`, `/Subject`, `/Keywords` blank), or hyperlink annotations (only `https://anonymous.4open.science/r/nic-lora-calibration`).
  - `paper/build/main_camera_ready.pdf` (`\anonymousfalse`, synced to `paper/main.pdf`): **19 pages** total; **8-page main body** (`Conclusion` ends on Page 8; `Limitations` starts on Page 9); **0** errors, **0** warnings, **0** `Overfull \hbox`, **0** BibTeX warnings; displays all 4 students + Dr. Essam Abdellatef, full CRediT Author Contributions, Acknowledgements, and `https://github.com/Mohamed-Abdelal/NIC-LoRA-Calibration`.
- **Projected Post-Revision Rubric Standing:** All weaknesses lowering R1, R2, T2, I1, I2, and I3 from Level 4 to Level 3 have been eliminated, placing the manuscript at **Level 4 across R1–R2, T1–T3, and I1–I3 (10.00 / 10 paper subtotal; T+I = 8.00 / 8; Main-track ready)**.

