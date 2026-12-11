# Phase 0 — Workspace, Hardware & Template Audit

Generated 2026-11-20. Raw evidence: [`results/system/diagnostic.json`](../results/system/diagnostic.json), [`results/system/throughput.json`](../results/system/throughput.json).

## 1. Workspace & specification files

| Item | Status |
|---|---|
| `Deep_Learning_Project_Student_Guide.pdf` (10 pp) | Read |
| `project_guidelines.pdf` (9 pp) | Read |
| `main.pdf` (5 pp, compiled course template) | Read |
| `review_form.pdf` (2 pp) | Read |
| `agent/rules/course-guardrails.md` | Read |
| **`report_template/` directory** | **MISSING** — only the compiled `main.pdf` is present. The `.tex`/`.sty`/`sections/`/`.bib` source is needed (course page: `report_template.zip`). |
| Git repository | Initialised (`main` branch). **No `user.name` / `user.email` configured** → no commits yet. |

### Key requirements extracted from the specs
- Team of **3–4** (Student Guide §2, Step 1); Author Contributions with CRediT roles; Git history is evidence for P2.
- Timeline (4-week version): Day 7 proposal → Day 19 full draft (mock review) → Day 26 final (PDF + LaTeX + tagged commit) → Days 28–30 talk (12 min + 5 min Q&A, every member presents).
- Section order: Abstract; Introduction (ends with contributions); Related Work; Method; Experimental Setup; Results and Analysis; Conclusion; Limitations; Author Contributions; LLM-Use Statement; References; Appendix A Reproducibility Checklist (10 items); further appendices.
- ≤ 8 pages main text (Intro→Conclusion); 4–6 strong pages acceptable.
- `\anonymousfalse` (graded, named) and `\anonymoustrue` (venue) from one source.
- Readiness: Workshop = every T and I ≥ 3 and R1, R2 ≥ 3; Main track additionally T+I ≥ 7/8 marks.
- Integrity: fabricated results → 0 on all T and I; invented references → 0 on R2 and T1.

## 2. LaTeX toolchain

| Tool | Found? |
|---|---|
| `pdflatex`, `bibtex`, `latexmk` | **No** |
| `tectonic` | **No** |

A TeX distribution must be installed (decision needed — see options in the chat summary).

## 3. System diagnostic (measured)

| Component | Value |
|---|---|
| OS | Windows 11 (10.0.26300) |
| Python | 3.14.3 (system install, no conda, no venv) |
| CPU | Intel64 Family 6 Model 183 (Raptor Lake), 32 logical cores |
| RAM | 34.1 GB |
| Free disk | 87.0 GB |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, 8.52 GB VRAM, CC 12.0, bf16 supported |
| CUDA | torch 2.11.0+cu128, cuDNN 9.19, matmul sanity check passed |
| Installed | torch, torchvision, transformers 5.3.0, numpy, pandas, scikit-learn, scipy, matplotlib, PyYAML |
| Missing | `datasets`, `peft`, `optuna` (need network install) |

## 4. Measured training throughput (bf16 AMP, AdamW, random-init models)

| Workload | s/step | items/s | Peak VRAM |
|---|---|---|---|
| ResNet-18, CIFAR 32×32, batch 256 | 0.048 | 5,333 | 0.88 GB |
| DistilBERT-base, seq 128, batch 32 | 0.055 | 585 | 2.16 GB |
| BERT-base, seq 128, batch 32 | 0.103 | 310 | 4.31 GB |

### Per-seed runtime projections (derived from the measured throughput above)
These are **projections for planning only**, not results; they cover GPU compute and exclude
evaluation/data-loading overhead (budget ×1.3–1.5 on Windows). They will be replaced with measured run times.

| Run | Train size | Projected time / seed |
|---|---|---|
| ResNet-18, CIFAR-10/100, 30 epochs | 45k (after val split) | ≈ 4–6 min |
| ResNet-18, CIFAR-10/100, 100 epochs | 45k | ≈ 14–20 min |
| DistilBERT, SST-2, 3 epochs (seq 128) | ≈ 67k | ≈ 6–8 min |
| DistilBERT, AG News, 3 epochs (seq 128) | ≈ 114k | ≈ 10–14 min |
| BERT-base, AG News, 3 epochs (seq 128) | ≈ 114k | ≈ 19–27 min |
| DistilBERT, MNLI, 3 epochs (seq 128) | ≈ 393k | ≈ 34–50 min |

**Implication:** 8 GB VRAM comfortably fits base-size encoders (≤ ~125M params) and ResNet-scale vision models.
A study with ~4 methods × 20 tuning trials + 5 seeds × (methods + ablations) on ≈ 6-min runs is ≈ 12–20 GPU-hours,
well within a 4-week schedule on this laptop. 7B-scale LLM fine-tuning is **not** realistic locally.

## 5. Proposed repository layout
See [`README.md`](../README.md). Skeleton directories created; `.gitignore` excludes raw data, caches, checkpoints and LaTeX build files, but keeps `data/splits/` (frozen split indices) and `results/` summaries under version control.
