# Calibration Under Label Noise in LoRA vs. Full Fine-Tuning (NIC-LoRA)

> Status: **Phase 1 (Research design, citation verification, 1-page proposal, and Baseline 1 smoke test) complete — awaiting approval for Phase 2.**

## Repository layout

```
.
├── configs/            # YAML configs: one per baseline, our method, each ablation, tuning spaces
├── src/                # data.py, models.py, methods.py, train.py, eval.py, tune.py (Phase 2)
├── scripts/            # diagnostics, citation verification, smoke_test.py, tables/figures
├── tests/              # leakage / determinism / metric-math unit tests (Phase 2)
├── data/splits/        # frozen train/val/test index files (committed); raw data is git-ignored
├── results/            # every number in the paper comes from JSON/CSV here
│   ├── system/         # hardware diagnostic + measured throughput
│   ├── smoke/          # Phase 1 minimal end-to-end smoke test (not a paper result)
│   ├── tuning/         # validation-only HP search logs (identical budget per method)
│   ├── final/          # frozen-HP multi-seed test runs
│   └── tables/, figures/  # auto-generated .tex tables and vector .pdf figures
├── proposal/           # 1-page proposal (LaTeX + compiled PDF)
├── paper/              # final paper (course LaTeX template, unmodified layout) + verified references.bib
├── slides/             # Beamer presentation (Phase 6)
└── docs/               # research_design.md, venues.md, citation_verification.md, LLM_USE_LOG.md
```

## Setup (Windows / Python 3.14 + CUDA 12.8)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Reproduce

| Artefact | Command |
|---|---|
| Hardware diagnostic | `.\.venv\Scripts\python.exe scripts/system_diagnostic.py` |
| GPU throughput benchmark | `.\.venv\Scripts\python.exe scripts/benchmark_throughput.py` |
| Citation verification + BibTeX | `.\.venv\Scripts\python.exe scripts/verify_citations.py` |
| Phase 1 smoke test (tiny subset) | `.\.venv\Scripts\python.exe scripts/smoke_test.py` |
| Main tables & figures | PENDING (Phase 2–3) |
