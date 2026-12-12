# Research Design (Phase 1–2 Locked Specification)

Status: **APPROVED & LOCKED (Phase 2).** No paper results exist yet; every metric will come exclusively from Phase 3 logs in `results/`.

## 1. Core Thesis
When a pretrained encoder is fine-tuned on noisily-labelled text classification data with **no clean validation set**, adapter capacity determines the **sign** of clean-label miscalibration:
- Low-rank LoRA ($r \ll d$) resists noise memorization and converges toward the noisy posterior $\tilde{p}(x)=T^\top p(x)$, making it provably **under-confident** on clean test data ($\overline{\mathrm{conf}} - \mathrm{Acc} < 0$) while preserving Bayes-optimal argmax accuracy.
- Full fine-tuning (FFT) memorizes noisy labels and becomes **over-confident** ($\overline{\mathrm{conf}} - \mathrm{Acc} > 0$).
- Standard temperature scaling (TS) fitted on the noisy validation set targets $\tilde{p}(x)$ and therefore cannot cure LoRA's under-confidence.
- **NIC-LoRA (Noise-Inverted Calibration for LoRA)** exploits LoRA's non-memorization to self-estimate the noise transition matrix $\hat{T}$ via anchor points on the noisy validation set (zero clean labels) and fits a single scalar temperature $\tau^\star$ by minimizing forward-corrected noisy-validation NLL, outputting $\hat{p}(x)=\mathrm{softmax}(z(x)/\tau^\star)$.

## 2. Formal Setting & Propositions (Proofs in Appendix C)
Let $y \in \{1,\dots,K\}$ be the clean label, $\tilde{y}$ the observed noisy label, and $T_{ij}=P(\tilde{y}=j\mid y=i)$ the class-conditional noise transition matrix. Under symmetric noise of rate $\eta < \frac{K-1}{K}$, $T=(1-\eta)I + \frac{\eta}{K-1}(\mathbf{1}\mathbf{1}^\top - I)$, so $\tilde{p}_k(x) = \alpha p_k(x) + \beta$ with $\alpha = 1 - \frac{\eta K}{K-1} > 0$ and $\beta = \frac{\eta}{K-1}$.

- **Proposition 1 (Noisy-validation model selection preserves clean accuracy ranking).** For any classifier $h$, $\mathbb{E}[\mathrm{Acc}_{\text{noisy}}(h)] = \alpha\,\mathrm{Acc}_{\text{clean}}(h) + \beta$. Since $\alpha > 0$, selecting hyperparameters and early-stopping checkpoints by noisy-validation accuracy maximizes clean accuracy in expectation without clean labels.
- **Proposition 2 (Non-memorizing models are pointwise under-confident on clean labels).** If $q(x)=\tilde{p}(x)$, then $\max_k q_k(x) = \alpha\max_k p_k(x) + \beta \le \max_k p_k(x)$ pointwise (strict whenever $\max_k p_k(x) > 1/K$), while $\arg\max_k q_k(x) = \arg\max_k p_k(x)$.
- **Proposition 3 (Anchor-point collapse under memorization).** Anchor-point estimation $\hat{T}_{ij} = \frac{1}{|A_i|}\sum_{x\in A_i} q_j(x)$ is consistent when $q(x)\approx\tilde{p}(x)$ and class-$i$ anchor points ($p_i(x)=1$) exist. When a high-capacity model memorizes noisy labels, its softmax saturates ($\max_k q_k(x)\to 1$ even on corrupted regions), driving $\hat{T}\to I$ and collapsing forward-corrected calibration to vanilla TS.

## 3. Method Positioning (T1 & T2)
- **vs. PEFT + label-noise accuracy studies (`kim2024clear`, `steele2026loranoise`, `ma2026seconddescent`):** Those works analyze test accuracy/risk, routing, or double descent across rank under label noise; none study clean-label probability calibration, the signed under-/over-confidence flip across rank, or noise-inverted post-hoc calibration.
- **vs. Clean-label LoRA calibration (`yang2024laplacelora`, `wang2023loraensembles`):** Assume clean labels and target over-confidence.
- **vs. Post-hoc calibration under label noise (`wu2026transts`, TransTS):** Wu et al. (2026) propose adaptive transitional temperature scaling for full-parameter vision classifiers; their paper is paywalled without a public code release. Crucially, they do not investigate PEFT/LoRA or the capacity-governed trade-off where non-memorizing LoRA preserves anchor-point identifiability of $\hat{T}$ while memorizing FFT suffers anchor collapse. We include both a **Joint Transitional TS (`joint_trans_ts`)** comparator (jointly optimizing $(\tau, \eta)$ on noisy validation NLL) and a **Direct $\hat{T}^{-1}$ Inversion (`direct_inv`)** baseline.
- **Why scalar $\tau^\star$ via forward-corrected NLL instead of direct $(\hat{T}^\top)^{-1}\tilde{p}(x)$ inversion?** Direct inversion computes $p_{\text{inv}}(x) = \Pi_{\Delta}((\hat{T}^\top)^{-1} q(x))$ (clipping negative entries and renormalizing onto the simplex). Under asymmetric or noisy $\hat{T}$, matrix inversion can distort class rankings (harming Top-1 accuracy / Macro-F1) and amplify $\hat{T}$ estimation error by $\kappa(\hat{T}) \approx (1-\frac{\eta K}{K-1})^{-1}$, whereas scalar temperature $\tau^\star$ strictly preserves Top-1 predictions ($\arg\max_k \mathrm{softmax}(z/\tau^\star) = \arg\max_k z$) and has a single well-conditioned degree of freedom. We test this directly as an explicit ablation/baseline!

## 4. Research Questions & Falsifiable Hypotheses
- **RQ1 (Main Performance):** Across `SetFit/sst2` ($K=2$) and `AG News` ($K=4$) under clean ($\eta=0$) and symmetric noise ($\eta\in\{0.1, 0.2, 0.3\}$), does NIC-LoRA achieve lower clean-test ECE, Adaptive ECE, NLL, and Brier score than equally tuned FFT and LoRA baselines (CE, LS, GCE, Forward Correction; raw, TS, Direct $\hat{T}^{-1}$, Joint-TransTS) without losing accuracy?
- **RQ2 (Component Ablations):** How much does each component—low rank $r$, anchor-estimated $\hat{T}$ (vs. identity = TS, vs. Direct $\hat{T}^{-1}$, vs. Oracle-$T$ upper bound), and rank-scaled label smoothing—contribute?
- **RQ3 (Capacity Sign Flip & Failure Modes):** Does the signed confidence gap ($\overline{\mathrm{conf}}-\mathrm{Acc}$) flip from negative to positive across $r\in\{1, 4, 16, 64, \text{full}\}$, and how does NIC-LoRA fail under memorization (anchor collapse), asymmetric noise ($\eta=0.3$), and domain shift (SST-2 $\to$ IMDb)?

## 5. Frozen Data Protocol (Zero Leakage)
- **`SetFit/sst2`** ($K=2$, sentence-level): official 6,920 train / 872 val / 1,821 test; zero exact/normalized text overlap verified by `tests/test_data.py`.
- **`fancyzhx/ag_news`** ($K=4$): fixed stratified 20,000 train / 2,000 val from official 120k train (deduplicated against official 7,600 test); zero text overlap verified.
- **`stanfordnlp/imdb`** ($K=2$, OOD shift test only for RQ3): fixed stratified 2,000 subset from official test split; never accessed during training or tuning.
- **Noise conditions (frozen in `data/splits/`):** clean ($\eta=0.0$), symmetric $\eta \in \{0.1, 0.2, 0.3\}$, asymmetric $\eta=0.3$ (SST-2: class $1\to 0$ with prob 0.3; AG News: cyclic pairwise flips World$\to$Business, Sports$\to$Sci/Tech, Business$\to$World, Sci/Tech$\to$Sports with prob 0.3). Injected into train **and** validation only; test is strictly clean.

## 6. Equal Validation Tuning Budget & Evaluation
- **Backbone:** `roberta-base` (primary); `microsoft/deberta-v3-small` (generality check on SST-2).
- **Equal budget:** Every training baseline (FFT-CE, FFT-LS, FFT-GCE, FFT-Fwd, LoRA-CE, LoRA-LS, LoRA-RankLS, LoRA-GCE, LoRA-Fwd) receives **12 Optuna TPE trials** maximizing noisy-validation accuracy at symmetric $\eta=0.2$ (zero test-set access). Best hyperparameters are frozen and logged to `results/tuning/` for Appendix B.
- **Final evaluation:** 5 fixed random seeds (`42, 43, 44, 45, 46`), reporting `mean ± std` + paired t-test & paired bootstrap $p$-values on clean test metrics: Accuracy, Macro-F1, ECE (15 equal-width bins), Adaptive ECE (15 equal-mass bins), NLL, Brier score, Signed Confidence Gap, Noise Memorization Rate, and $|\hat{\eta}-\eta|$.
