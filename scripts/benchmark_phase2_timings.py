r"""Measure real 1-epoch wall-clock timings on frozen SST-2 & AG News for RoBERTa-base (val only).

Used to compute accurate RTX 5070 GPU-hour projections for Phase 3 without touching the test set.
Saves measured timings to `results/system/phase2_timings.json`.

Usage: .\.venv\Scripts\python.exe scripts/benchmark_phase2_timings.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import run_training
from src.utils import save_json


def main() -> None:
    specs = [
        ("sst2_roberta_lora_1ep", "sst2", "roberta-base", "lora", 8, 3e-4),
        ("sst2_roberta_fft_1ep", "sst2", "roberta-base", "full_ft", None, 2e-5),
        ("agnews_roberta_lora_1ep", "ag_news", "roberta-base", "lora", 8, 3e-4),
        ("agnews_roberta_fft_1ep", "ag_news", "roberta-base", "full_ft", None, 2e-5),
    ]
    rows = []
    for tag, ds, model_name, mode, r, lr in specs:
        cfg = {
            "experiment_id": tag,
            "dataset": ds,
            "model_name": model_name,
            "adapter_mode": mode,
            "lora_r": r if r is not None else 8,
            "loss_name": "ce",
            "lr": lr,
            "batch_size": 32,
            "eval_batch_size": 64,
            "epochs": 1,
            "max_length": 128,
            "bf16": True,
        }
        res = run_training(cfg, noise_name="sym_0.2", seed=100, allow_test=False, out_dir=None, save_logits=False)
        row = {
            "tag": tag,
            "dataset": ds,
            "adapter_mode": mode,
            "epochs_measured": 1,
            "sec_for_1_epoch": res["runtime_sec"],
            "projected_4_epochs_sec": round(res["runtime_sec"] * 3.8, 1),  # excludes one-time tokenization
            "peak_vram_gb": res["peak_vram_gb"],
            "trainable_params": res["model_stats"]["trainable_params"],
        }
        rows.append(row)
        print(json.dumps(row))

    save_json({"device": res["device_info"]["gpu_name"], "timings": rows}, "results/system/phase2_timings.json")


if __name__ == "__main__":
    main()
