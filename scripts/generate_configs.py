"""Generate clean, consistent YAML configs in configs/ for all baselines, ablations, and RQ3 studies.

Usage: python scripts/generate_configs.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def write_cfg(path: Path, cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def main() -> None:
    root = Path("configs")
    base = {
        "model_name": "roberta-base",
        "max_length": 128,
        "batch_size": 32,
        "eval_batch_size": 64,
        "epochs": 4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "bf16": True,
        "anchor_quantile": 0.95,
        "noise_name": "sym_0.2",
    }

    # 1. Main baselines + proposed NIC-LoRA + Rank-LS ablation on SST-2 (K=2) and AG News (K=4)
    methods = [
        ("fft_ce", "full_ft", "ce", {"lr": 2e-5}),
        ("fft_ls", "full_ft", "ls", {"lr": 2e-5, "label_smoothing": 0.1}),
        ("fft_gce", "full_ft", "gce", {"lr": 2e-5, "gce_q": 0.7}),
        ("fft_fwd", "full_ft", "forward", {"lr": 2e-5}),
        ("lora_ce", "lora", "ce", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05}),
        ("lora_ls", "lora", "ls", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "label_smoothing": 0.1}),
        ("lora_rank_ls", "lora", "rank_ls", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "label_smoothing": 0.1}),
        ("lora_gce", "lora", "gce", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "gce_q": 0.7}),
        ("lora_fwd", "lora", "forward", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05}),
    ]

    count = 0
    for ds in ("sst2", "ag_news"):
        ds_tag = "agnews" if ds == "ag_news" else ds
        for mtag, adapter, loss_name, extra in methods:
            exp_id = f"{ds_tag}_{mtag}"
            cfg = {
                "experiment_id": exp_id,
                "dataset": ds,
                **base,
                "adapter_mode": adapter,
                "loss_name": loss_name,
                "eval_ood_imdb": (ds == "sst2"),
                **extra,
            }
            write_cfg(root / f"{exp_id}.yaml", cfg)
            count += 1

    # 2. RQ3 Rank Sweep (r in {1, 4, 16, 64}; r=8 and full_ft already covered by main configs)
    for ds in ("sst2", "ag_news"):
        ds_tag = "agnews" if ds == "ag_news" else ds
        for r in (1, 4, 16, 64):
            exp_id = f"{ds_tag}_lora_r{r}_ce"
            cfg = {
                "experiment_id": exp_id,
                "dataset": ds,
                **base,
                "adapter_mode": "lora",
                "loss_name": "ce",
                "lr": 3e-4,
                "lora_r": r,
                "lora_alpha": 2 * r,
                "lora_dropout": 0.05,
                "eval_ood_imdb": (ds == "sst2"),
            }
            write_cfg(root / "rank_sweep" / f"{exp_id}.yaml", cfg)
            count += 1

    # 3. Secondary backbone generality check (DeBERTa-v3-small on SST-2, pure fp32 for disentangled attention stability)
    for mtag, adapter, loss_name, extra in [
        ("deberta_fft_ce", "full_ft", "ce", {"lr": 2e-5}),
        ("deberta_lora_ce", "lora", "ce", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05}),
        ("deberta_lora_ls", "lora", "ls", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "label_smoothing": 0.1}),
    ]:
        exp_id = f"sst2_{mtag}"
        cfg = {
            "experiment_id": exp_id,
            "dataset": "sst2",
            **base,
            "model_name": "microsoft/deberta-v3-small",
            "bf16": False,
            "adapter_mode": adapter,
            "loss_name": loss_name,
            "eval_ood_imdb": True,
            **extra,
        }
        write_cfg(root / "backbones" / f"{exp_id}.yaml", cfg)
        count += 1

    # 4. Clean secondary backbone generality check (BERT-base-uncased on SST-2 + IMDb OOD, standard bf16)
    for mtag, adapter, loss_name, extra in [
        ("bert_fft_ce", "full_ft", "ce", {"lr": 2e-5}),
        ("bert_lora_ce", "lora", "ce", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05}),
        ("bert_lora_ls", "lora", "ls", {"lr": 3e-4, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "label_smoothing": 0.1}),
    ]:
        exp_id = f"sst2_{mtag}"
        cfg = {
            "experiment_id": exp_id,
            "dataset": "sst2",
            **base,
            "model_name": "bert-base-uncased",
            "bf16": True,
            "adapter_mode": adapter,
            "loss_name": loss_name,
            "eval_ood_imdb": True,
            **extra,
        }
        write_cfg(root / "backbones" / f"{exp_id}.yaml", cfg)
        count += 1

    print(f"Wrote {count} YAML config files under {root}/")


if __name__ == "__main__":
    main()
