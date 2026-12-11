# Research Design (Phase 1)

Status: **DRAFT for approval.** No results exist yet; nothing below is a result.

## 1. One-sentence idea
When a pretrained encoder is fine-tuned on noisily-labelled data, **whether it memorises the noise decides the *sign* of its
clean-label miscalibration**: a low-rank (LoRA) adapter that cannot memorise learns the *noisy* posterior and is provably
**under**-confident on clean data, while full fine-tuning memorises and becomes **over**-confident. Standard temperature
scaling fitted on the (equally noisy) validation set cannot fix the former. We exploit the non-memorisation of LoRA to
estimate the noise transition matrix from the model itself and **invert** it at calibration time
(**NIC-LoRA: Noise-Inverted Calibration for LoRA**), using no clean labels at all.

## 2. Setting and formal claims
- $K$ classes; clean label $y$, observed noisy label $\tilde y$; class-conditional transition $T_{ij}=P(\tilde y=j\mid y=i)$,
  independent of $x$. Clean posterior $p(x)\in\Delta^{K-1}$; noisy posterior $\tilde p(x)=T^\top p(x)$.
- Symmetric noise of rate $\eta$: $T=(1-\eta)I+\frac{\eta}{K-1}(\mathbf 1\mathbf 1^\top-I)$, so
  $\tilde p_k=\alpha p_k+\beta$ with $\alpha=1-\frac{\eta K}{K-1}$, $\beta=\frac{\eta}{K-1}$ (we assume $\eta<\frac{K-1}{K}$, i.e. $\alpha>0$).
- Train, validation: noisy labels (realistic: no clean data is available). Test: clean labels, **used only for final evaluation**.

**Proposition 1 (noisy-validation model selection is order-preserving).** Under symmetric, instance-independent noise,
for any classifier $h$: $\mathrm{Acc}_{\text{noisy}}(h)=\alpha\,\mathrm{Acc}_{\text{clean}}(h)+\beta$.
Since $\alpha>0$, ranking models/hyperparameters by noisy-validation accuracy equals ranking by clean accuracy (in
expectation). *Proof:* $P(h=\tilde y)=\mathrm{Acc}(1-\eta)+(1-\mathrm{Acc})\frac{\eta}{K-1}$. ∎
→ Justifies tuning **all** methods on noisy validation with no clean labels (protocol fairness).

**Proposition 2 (non-memorising learners are pointwise under-confident on clean labels).** If a model outputs
$q(x)=\tilde p(x)$, then $\max_k q_k(x)=\alpha\max_k p_k(x)+\beta\le\max_k p_k(x)$ for every $x$, with equality iff
$\max_k p_k(x)=1/K$; moreover $\arg\max q=\arg\max p$. *Proof:* the inequality is $\beta\le(1-\alpha)\max_k p_k$, i.e.
$\frac{\eta}{K-1}\le\frac{\eta K}{K-1}\max_k p_k \iff \max_k p_k\ge 1/K$. ∎
→ Predicts a **negative** signed calibration gap (confidence − accuracy) for LoRA under noise, and that temperature
scaling fitted to noisy labels (which targets $\tilde p$) **preserves** this under-confidence.

## 3. Method: NIC-LoRA (Algorithm 1 in the paper)
1. **Low-rank fine-tuning.** LoRA (rank $r$) on query/value projections + classification head, cross-entropy on noisy
   labels, early stopping on noisy-validation accuracy (Prop. 1). Role: avoid memorisation so that $q\approx\tilde p$.
2. **Transition estimation from the model itself (anchor points, Patrini et al. 2017).** On the noisy validation set,
   for each class $i$ take the $\rho$-quantile most-confident examples for class $i$ and set $\hat T_{ij}=\overline{q_j}$.
   Symmetric variant: pool to a single $\hat\eta$.
3. **Forward-corrected temperature scaling.** Fit $\tau^\*=\arg\min_\tau-\frac1n\sum_i\log\big[\hat T^\top\mathrm{softmax}(z_i/\tau)\big]_{\tilde y_i}$
   on the noisy validation set; predict with $\hat p(x)=\mathrm{softmax}(z(x)/\tau^\*)$ (clean-label posterior estimate).
   Argmax (accuracy) is unchanged; cost is one 1-D optimisation per model (negligible).

**Predicted failure mode (RQ3):** for memorising models (full FT, very high rank, long training) anchors saturate,
$\hat T\to I$, and NIC collapses to ordinary temperature scaling. Asymmetric/instance-dependent noise breaks the
anchor assumptions.

## 4. Research questions and hypotheses (falsifiable)
| RQ | Question | Hypothesis | Falsified if |
|---|---|---|---|
| RQ1 | Does NIC-LoRA give better clean-test calibration (ECE, NLL, Brier) at equal accuracy than equally tuned baselines? | H1: lower ECE than every baseline+TS at η ∈ {0.2, 0.4} on both datasets | ECE not lower, or difference not significant (paired test over seeds + bootstrap) |
| RQ2 | Which component is responsible? | H2: removing either low rank (→ full FT) or $\hat T$ (→ identity = plain TS) removes most of the gain; oracle $T$ ≈ estimated $\hat T$ | gains persist without the component |
| RQ3 | When/why does it fail? | H3: signed gap flips from − (low rank) to + (full FT); NIC fails under memorisation, asymmetric noise and domain shift (SST-2 → IMDb) | no sign flip across rank sweep $r\in\{1,4,16,64\}$ ∪ {full} |

## 5. Data (fixed splits saved before any training; seeds fixed)
| Dataset | Use | Split (ours) | Notes |
|---|---|---|---|
| SST-2, sentence-level (Socher et al. 2013), HF `SetFit/sst2` | main, K=2 | official 6,920 / 872 / 1,821 | sentence-level avoids the phrase-overlap leakage of GLUE's 67k phrase train set; licence: confirm from dataset card in smoke test |
| AG News (Zhang et al. 2015), HF `fancyzhx/ag_news` | main, K=4 | stratified 20k train / 2k val from official train; official 7,600 test | subsample keeps 5 seeds within budget |
| IMDb (Maas et al. 2011) | shift test only (RQ3) | fixed stratified 2,000 from official test | never used for training/tuning |

Noise: symmetric η ∈ {0, 0.2, 0.4}; asymmetric 0.3 (SST-2: pos→neg; AG News: class-pair flips). Injected into train
**and** val with a fixed noise seed per run seed; test always clean.

## 6. Baselines (all tuned with the identical budget; all also receive TS on noisy val)
Training configurations: Full-FT {CE, label smoothing (Lukasik et al. 2020), GCE (Zhang & Sabuncu 2018), forward
correction with anchor $\hat T$ (Patrini et al. 2017)}; LoRA {CE, label smoothing, forward correction}.
Post-hoc calibrators applied to every trained model: none, TS (noisy val), NIC. Reference only (not a fair baseline,
uses clean labels): TS on a clean validation set ("oracle TS").
Stretch baseline: CleaR (Kim et al. 2024; official code available).

**Equal budget:** 12 random-search trials per training configuration per dataset, tuned at η = 0.2 (symmetric), selected
by noisy-validation accuracy; the same hyperparameters are then used for all noise conditions. Trial count, search
spaces and selected values are logged to `results/tuning/` and rendered into Appendix B.

## 7. Metrics
Clean-test accuracy; ECE (15 equal-width bins, top-label) and adaptive/equal-mass ECE (Nixon et al. 2019); NLL; Brier;
**signed gap** = mean confidence − accuracy (direction of miscalibration); memorisation rate = fraction of
noisily-labelled training examples predicted as their noisy label; $|\hat\eta-\eta|$.
Statistics: mean ± std over **5 seeds**; paired t-test and Wilcoxon over seeds (TS vs NIC are paired on the same trained
model), plus per-seed bootstrap 95% CIs over test examples.

## 8. Compute plan (projection from measured throughput in `results/system/throughput.json`)
Primary backbone RoBERTa-base (~125M); generality check DeBERTa-v3-small; DistilBERT for the smoke test only.
≈ 7 training configs × 2 datasets × 4 noise conditions × 5 seeds = 280 runs + 168 tuning runs + ~60 ablation/rank-sweep
runs, ≈ 1.5–5 min each on the RTX 5070 Laptop → **≈ 25–40 GPU-hours** (projection; replaced by measured times).
Post-hoc calibrators reuse the same trained models (no extra training).

## 9. Venues (verified in Phase 1; see `docs/venues.md`)
Main track: ACL 2027 via ARR (January 2027 cycle, short paper). Fallback: an official ICLR 2027 workshop.
