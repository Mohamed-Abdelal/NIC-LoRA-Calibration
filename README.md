# Deep Learning Course Project — [Title PENDING Phase 1]

> Status: **Phase 0 (workspace & hardware audit) complete — awaiting approval for Phase 1.**
> Topic, research questions and results are intentionally absent until they exist.

## Repository layout

```
.
├── configs/            # YAML configs: one per baseline, our method, each ablation, tuning spaces
├── src/                # data.py, models.py, methods.py, train.py, eval.py, tune.py, utils
├── scripts/            # entry points: diagnostics, run_all, make_tables.py, make_figures.py, error_analysis.py
├── tests/              # leakage / determinism / metric-math unit tests (pytest)
├── data/splits/        # frozen train/val/test index files (committed); raw data is git-ignored
├── results/            # every number in the paper comes from JSON/CSV here
│   ├── system/         # hardware diagnostic + measured throughput
│   ├── tuning/         # validation-only HP search logs (identical budget per method)
│   ├── final/          # frozen-HP multi-seed test runs
│   └── tables/, figures/  # auto-generated .tex tables and vector .pdf figures
├── proposal/           # 1-page proposal (course LaTeX template)
├── paper/              # final paper (course LaTeX template, unmodified layout)
├── slides/             # Beamer presentation
└── docs/               # LLM_USE_LOG.md, citation_verification.md, self_review.md, QA_PREP.md
```

## Setup

PENDING (pinned `requirements.txt` is created in Phase 1/2).

## Reproduce

| Artefact | Command |
|---|---|
| Hardware diagnostic | `python scripts/system_diagnostic.py` |
| GPU throughput benchmark | `python scripts/benchmark_throughput.py` |
| All tables / figures | PENDING (Phase 2–3) |
