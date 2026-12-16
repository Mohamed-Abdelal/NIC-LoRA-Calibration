# Under-Confident Adapters, Over-Confident Full Models: Noise-Inverted Calibration for LoRA (NIC-LoRA)

> Status: **Phase 3 (450 Colab A100 runs + 20 tuned studies) & Phase 4A (Audit, Tables, Significance Tests, Figures & Error Analysis) complete — awaiting approval before Phase 4B paper drafting.**

## Google Colab 1-Tab Execution (Phase 3)

All Phase 3 tuning, 5-seed runs, and RQ3 studies run in **one single Colab browser tab** using [`notebooks/run_colab.ipynb`](notebooks/run_colab.ipynb) and [`docs/COLAB_RUNBOOK.md`](docs/COLAB_RUNBOOK.md):
- Pack lightweight upload bundle (`dist/colab_bundle.zip`, < 1 MB): `.\.venv\Scripts\python.exe scripts/pack_colab_bundle.py`
- Colab dependencies (preserves pre-installed CUDA PyTorch): `requirements-colab.txt`
- Local laptop stays strictly CPU-only for verification, Phase 4 tables/figures, and LaTeX compilation.

## Repository Layout

```
.
├── configs/                # 28 YAML configs: main baselines, NIC-LoRA, ablations, RQ3 rank sweep, secondary backbone
├── src/
│   ├── data.py             # Deterministic zero-overlap splits & frozen noisy labels (allow_test guard)
│   ├── models.py           # Full FT & LoRA (r in {1,4,8,16,64}) for RoBERTa, DeBERTa-v3, DistilBERT
│   ├── methods.py          # Training objectives: CE, LS, Rank-LS, GCE, Forward Loss Correction
│   ├── calibration.py      # Post-hoc comparators (Raw, TS, Direct T^-1, Joint-TransTS, NIC-Sym/Full, Oracle-T) + metrics + significance tests
│   ├── train.py            # Unified bf16 training, noisy-val checkpointing, JSON/CSV/logits logging
│   ├── tune.py             # Validation-only Optuna TPE tuning (equal 12-trial budget, zero test access)
│   ├── eval.py             # Multi-seed aggregation (mean ± std) & paired t-test / bootstrap
│   └── utils.py            # Seeding, YAML/JSON/CSV helpers, GPU stats
├── scripts/
│   ├── system_diagnostic.py / benchmark_throughput.py / benchmark_phase2_timings.py
│   ├── verify_citations.py # Programmatic official-API citation verifier (36/36 verified)
│   ├── generate_configs.py # Emits all 28 YAML configs under configs/
│   ├── make_tables.py      # Auto-generates LaTeX tables directly from results/ JSON logs
│   ├── make_figures.py     # Auto-generates vector PDF figures directly from results/ JSON logs
│   └── error_analysis.py   # Extracts RQ3 qualitative failure cases & confusion matrices
├── tests/
│   └── test_pipeline.py    # Pytest suite: zero leakage, exact metric math, determinism, artifact dry run
├── data/splits/            # Frozen zero-overlap split & noise indices + dataset_manifest.json (committed)
├── results/                # Executed JSON/CSV logs, auto-generated tables/, and vector figures/
├── proposal/               # Tightened 1-page research proposal (proposal_preview.tex / .pdf)
├── paper/                  # Official unmodified ACL/ARR style (acl.sty, acl_natbib.bst), main.tex (\anonymousfalse/\anonymoustrue), modular sections/, verified references.bib
└── docs/                   # research_design.md, venues.md, citation_verification.md, LLM_USE_LOG.md
```

## Setup (Windows / Python 3.14 + CUDA 12.8)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## One-Command Reproducibility

| Artefact / Stage | Exact Command |
|---|---|
| Hardware diagnostic | `.\.venv\Scripts\python.exe scripts/system_diagnostic.py` |
| Phase 2 RoBERTa-base 1-epoch timings | `.\.venv\Scripts\python.exe scripts/benchmark_phase2_timings.py` |
| Verify all 36 citations & rebuild `paper/references.bib` | `.\.venv\Scripts\python.exe scripts/verify_citations.py` |
| Freeze zero-overlap splits & noisy labels (`data/splits/`) | `.\.venv\Scripts\python.exe -m src.data` |
| Run full automated verification suite (`pytest`, CPU-only) | `$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m pytest -v` |
| Pack Colab upload bundle (`dist/colab_bundle.zip`) | `.\.venv\Scripts\python.exe scripts/pack_colab_bundle.py` |
| Run Colab Phase 3 (pilot / full_run in 1 tab) | `python scripts/run_phase3.py --stage full_run --local-workers auto --results-dir /content/drive/MyDrive/NIC_LoRA_Project/results` |
| Tune one method (validation-only, 12 Optuna trials) | `.\.venv\Scripts\python.exe -m src.tune --config configs/sst2_lora_ce.yaml --n-trials 12` |
| Train & evaluate one frozen-HP run | `.\.venv\Scripts\python.exe -m src.train --config configs/sst2_lora_ce.yaml --noise sym_0.2 --seed 42` |
| Audit all Phase 3 JSON logs & GPU compute | `.\.venv\Scripts\python.exe scripts/audit_results.py` |
| Aggregate multi-seed results & Holm-Bonferroni significance tests | `.\.venv\Scripts\python.exe -m src.eval --results-root results/final --out results/final/aggregated_summary.json` |
| Regenerate all 8 LaTeX tables & compute/significance summaries | `.\.venv\Scripts\python.exe scripts/make_tables.py --results-root results/final --tuning-root results/tuning --out-dir results/tables` |
| Regenerate all 5 vector PDF + 300-DPI PNG figures (`Fig 1–5`) | `.\.venv\Scripts\python.exe scripts/make_figures.py --results-root results/final --out-dir results/figures` |
| Run deep Phase 4A quantitative & qualitative error analysis | `.\.venv\Scripts\python.exe scripts/phase4_error_analysis.py` |
| Regenerate `results/PHASE4_ANALYSIS_SUMMARY.md` | `.\.venv\Scripts\python.exe scripts/write_phase4_summary.py` |
| Compile named course paper (`paper/main.pdf`) | `Push-Location paper; pdflatex main; bibtex main; pdflatex main; pdflatex main; Pop-Location` |
| Compile anonymous ARR paper (`paper/main_anon.pdf`) | `Push-Location paper; pdflatex -jobname=main_anon "\def\BUILDANON{1}\input{main.tex}"; bibtex main_anon; pdflatex -jobname=main_anon "\def\BUILDANON{1}\input{main.tex}"; pdflatex -jobname=main_anon "\def\BUILDANON{1}\input{main.tex}"; Pop-Location` |
