# Noise-Inverted Calibration for Low-Rank Adapters Under Label Noise (NIC-LoRA)

> **Status:** Complete & verified — **21 validation-only Optuna studies** (`216` trials), **465 five-seed A100 runs** (`42.68` GPU-hours, `0` NaN/Inf, `0` test leakage) across SST-2 ($K{=}2$), AG News ($K{=}4$), IMDb OOD transfer, and two encoders (`roberta-base`, `bert-base-uncased`). Both double-blind ARR (`paper/main_anon.pdf`) and named camera-ready (`paper/main.pdf`) PDFs compile cleanly with an 8-page main body and 0 warnings.

## Authors
- **Mohamed Adel Abdelal**, **Abdullah Abdelmalik**, **Ali Samy**, **Yousef Khaled Abdelaziz**, and **Dr. Essam Abdellatef** (Deep Learning Research Project)

---

## Key Findings

1. **Noisy-validation Vanilla TS consistently fails:** Fitting standard temperature scaling on a noisily labeled validation split strictly degrades clean-test ECE relative to uncalibrated logits on **52/52** noisy CE, GCE, and Forward-loss conditions (e.g., AG News RoBERTa LoRA-CE at $\eta=0.3$: `24.06% -> 28.06%`), and leaves `9.27%–28.90%` ECE across all **72/72** noisy conditions.
2. **LoRA + LS / Rank-LS + NIC unlocks near-oracle calibration:** Raw CE 95th-percentile anchors underestimate symmetric noise by `0.05–0.09`; pairing LoRA with label smoothing (LS) or capacity-scaled Rank-LS restores anchor accuracy ($\|\hat{T}_{\text{full}} - T_{\text{true}}\|_F \le 0.062$) and achieves near-oracle ECE with **0 Top-1 prediction flips**:
   - **RoBERTa-base:** `2.02%–2.94%` ECE (symmetric), `2.37%–4.50%` (30% asymmetric), `3.93%` IMDb OOD (`sym_0.2`).
   - **BERT-base-uncased:** `4.02%` ECE (`sym_0.2`), `6.63%` (`asym_0.3`), `4.32%` IMDb OOD (`LoRA-CE sym_0.2`).
3. **Explicit 4-way compatibility taxonomy:** `Joint-TransTS` collapses identically to Vanilla TS under asymmetric noise; `Direct T_f^{-1}` helps raw asymmetric CE (`+0.32–0.52 pp` Acc) but fails on clean over-confidence and lowers BERT LoRA-LS Top-1 accuracy (`-0.19` to `-0.33 pp`); clean-posterior losses (`GCE`, `Forward`) saturate anchors near `1.0` ($\hat{T}\to I$), breaking noisy-validation post-hoc scaling.
4. **Monotonic memorization suppression:** Under noisy-validation early stopping, adapter rank monotonically curbs corrupted-label memorization (`9.63% -> 31.48%` from $r{=}1$ to Full FT on SST-2 `sym_0.2`), preventing FFT's accuracy collapse at `sym_0.3` (`79.95%` vs. `91.25%`; IMDb OOD `73.61%` vs. `84.74%`).

---

## Repository Layout

```
.
├── configs/                # YAML configs: symmetric 2x4 baselines, Rank-LS, RQ3 rank sweep, BERT secondary backbone
├── src/
│   ├── data.py             # Deterministic zero-overlap splits & frozen noisy labels (allow_test guard)
│   ├── models.py           # Full FT & LoRA (r in {1,4,8,16,64}) for RoBERTa-base and BERT-base-uncased
│   ├── methods.py          # Training objectives: CE, LS, Rank-LS, GCE, Forward Loss Correction
│   ├── calibration.py      # 9 post-hoc comparators (Uncal, Van-TS, Joint-TransTS, Direct T^-1, NIC-Sym/Full, Oracles) + Holm-Bonferroni tests
│   ├── train.py            # Unified bf16 training, noisy-val checkpointing, atomic JSON/CSV/logits logging
│   ├── tune.py             # Validation-only Optuna TPE tuning (equal budget, test_set_accessed=False)
│   ├── eval.py             # Multi-seed aggregation (mean ± std), paired t-test, Wilcoxon, Cohen's d_z, bootstrap CI
│   └── utils.py            # Seeding, YAML/JSON/CSV helpers, GPU stats
├── scripts/
│   ├── audit_results.py          # Programmatic integrity, zero-leakage, NaN/Inf, and GPU-hour audit
│   ├── make_tables.py            # Auto-generates all 8 LaTeX tables + compute/significance JSON summaries
│   ├── make_figures.py           # Auto-generates all 5 vector PDF + 300-DPI PNG publication figures
│   ├── phase4_error_analysis.py  # Quantitative Direct-T^-1 vs NIC flip audits & qualitative failure cases
│   ├── write_phase4_summary.py   # Generates results/PHASE4_ANALYSIS_SUMMARY.md verbatim from JSON logs
│   ├── run_phase3.py             # Hardware-aware 1-tab Colab runner (pilot / full_run / rq3_bert_backbone)
│   ├── pack_colab_bundle.py      # Packs lightweight Colab upload bundle (< 1 MB)
│   ├── verify_citations.py       # Official-API citation verifier
│   └── generate_configs.py       # Emits all experiment YAML configs
├── tests/
│   ├── test_pipeline.py          # Zero text overlap, zero test leakage, metric math, NIC recovery, determinism
│   └── test_colab_runner.py      # Worker scheduling, atomic JSON writes, BERT padded-batch finite grads, bundle check
├── data/splits/            # Frozen zero-overlap split & noise indices + dataset_manifest.json
├── results/                # Executed JSON logs, aggregated_summary.json, auto-generated tables/ and figures/
├── paper/                  # Official unmodified ACL/ARR style (acl.sty, acl_natbib.bst), main.tex, modular sections/, verified references.bib
├── notebooks/              # Single-tab Google Colab execution notebook (run_colab.ipynb)
└── docs/                   # research_design.md, venues.md, citation_verification.md, self_review.md, COLAB_RUNBOOK.md, LLM_USE_LOG.md
```

---

## Clean-Machine Setup

### CPU-Only Setup (Verification, Tables, Figures & Paper Compilation)
Works on Linux, macOS, or Windows with Python 3.10+ (no GPU required):

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-colab.txt pytest
```

### Exact Pinned Windows + CUDA 12.8 Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## One-Command Reproducibility (Tables, Figures & Audit)

### Regenerate EVERY Table (Tables 1–8) and EVERY Figure (Figures 1–5) in One Command
From the repository root (CPU-only, takes ~15 seconds using the committed `results/` JSON logs):

**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe -m src.eval --results-root results/final --out results/final/aggregated_summary.json; .\.venv\Scripts\python.exe scripts/make_tables.py --results-root results/final --tuning-root results/tuning --out-dir results/tables; .\.venv\Scripts\python.exe scripts/make_figures.py --results-root results/final --out-dir results/figures
```

**Linux / macOS (bash):**
```bash
python -m src.eval --results-root results/final --out results/final/aggregated_summary.json \
  && python scripts/make_tables.py --results-root results/final --tuning-root results/tuning --out-dir results/tables \
  && python scripts/make_figures.py --results-root results/final --out-dir results/figures
```

### Exact Per-Artifact Command Reference

| Artefact / Stage | Exact Command |
|---|---|
| Run offline CPU-only verification suite (13 tests) | `$env:CUDA_VISIBLE_DEVICES=""; $env:HF_HUB_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -v` |
| Audit all 21 studies, 465 runs, NaN/Inf, leakage & GPU-h | `.\.venv\Scripts\python.exe scripts/audit_results.py --secondary-backbone bert` |
| Aggregate 5-seed metrics & 2,700 Holm-Bonferroni tests | `.\.venv\Scripts\python.exe -m src.eval --results-root results/final --out results/final/aggregated_summary.json` |
| Regenerate all 8 LaTeX tables (`results/tables/table*.tex`) | `.\.venv\Scripts\python.exe scripts/make_tables.py --results-root results/final --tuning-root results/tuning --out-dir results/tables` |
| Regenerate all 5 vector PDF + 300-DPI PNG figures (`Fig 1–5`) | `.\.venv\Scripts\python.exe scripts/make_figures.py --results-root results/final --out-dir results/figures` |
| Run quantitative flip audit & qualitative error analysis | `.\.venv\Scripts\python.exe scripts/phase4_error_analysis.py` |
| Regenerate `results/PHASE4_ANALYSIS_SUMMARY.md` | `.\.venv\Scripts\python.exe scripts/write_phase4_summary.py` |
| Freeze zero-overlap splits & noisy labels (`data/splits/`) | `.\.venv\Scripts\python.exe -m src.data` |
| Tune one method (validation-only Optuna TPE, `allow_test=False`) | `.\.venv\Scripts\python.exe -m src.tune --config configs/sst2_lora_ce.yaml --n-trials 12` |
| Train & evaluate one frozen-HP run (GPU) | `.\.venv\Scripts\python.exe -m src.train --config configs/sst2_lora_ce.yaml --noise sym_0.2 --seed 42` |
| Pack Colab upload bundle (`dist/colab_bundle.zip`, < 1 MB) | `.\.venv\Scripts\python.exe scripts/pack_colab_bundle.py` |
| Run full Colab A100 suite in 1 tab (`notebooks/run_colab.ipynb`) | `python scripts/run_phase3.py --stage full_run --local-workers auto --results-dir /content/drive/MyDrive/NIC_LoRA_Project/results` |
| Compile named camera-ready paper (`paper/build/main_camera_ready.pdf`) | `Push-Location paper; pdflatex -output-directory=build -jobname=main_camera_ready main.tex; bibtex build/main_camera_ready; pdflatex -output-directory=build -jobname=main_camera_ready main.tex; pdflatex -output-directory=build -jobname=main_camera_ready main.tex; Pop-Location` |
| Compile anonymous ARR paper (`paper/build/main_review.pdf`) | `Push-Location paper; pdflatex -output-directory=build -jobname=main_review "\def\BUILDANON{1}\input{main.tex}"; bibtex build/main_review; pdflatex -output-directory=build -jobname=main_review "\def\BUILDANON{1}\input{main.tex}"; pdflatex -output-directory=build -jobname=main_review "\def\BUILDANON{1}\input{main.tex}"; Pop-Location` |

---

## Citation & Licenses
- Datasets: SST-2 (`SetFit/sst2`, research), AG News (`fancyzhx/ag_news`, non-commercial research), IMDb (`stanfordnlp/imdb`, non-commercial research).
- Pre-trained backbones: `roberta-base` (MIT), `bert-base-uncased` (Apache-2.0).
- Note on `microsoft/deberta-v3-small`: excluded due to an upstream `transformers 5.x` `DebertaV2` CUDA masked-softmax `NaN` bug (even in pure `fp32`) and replaced by `bert-base-uncased` (`45/45` runs, `0` NaNs).
