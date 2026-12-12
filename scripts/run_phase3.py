"""Orchestrator for Phase 3 experiments (DO NOT run until Phase 2 is approved).

Supports resumable execution (skips existing `best_hparams.json` / `metrics.json`):
  1. Stage `tune`   : Validation-only Optuna search (12 trials per method, allow_test=False)
  2. Stage `main`   : 5-seed frozen-HP evaluation across clean + sym_0.1/0.2/0.3 + asym_0.3
  3. Stage `ranks`  : RQ3 rank sweep (r in {1, 4, 16, 64}) across 5 seeds at sym_0.2
  4. Stage `deberta`: Secondary backbone generality check (DeBERTa-v3-small on SST-2)

Usage:
  python scripts/run_phase3.py --stage tune
  python scripts/run_phase3.py --stage main --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEFAULT_SEEDS
from src.train import run_training
from src.tune import tune_method
from src.utils import load_yaml

MAIN_CONFIGS = [
    "configs/sst2_fft_ce.yaml",
    "configs/sst2_fft_ls.yaml",
    "configs/sst2_fft_gce.yaml",
    "configs/sst2_fft_fwd.yaml",
    "configs/sst2_lora_ce.yaml",
    "configs/sst2_lora_ls.yaml",
    "configs/sst2_lora_rank_ls.yaml",
    "configs/sst2_lora_gce.yaml",
    "configs/sst2_lora_fwd.yaml",
    "configs/agnews_fft_ce.yaml",
    "configs/agnews_fft_ls.yaml",
    "configs/agnews_fft_gce.yaml",
    "configs/agnews_fft_fwd.yaml",
    "configs/agnews_lora_ce.yaml",
    "configs/agnews_lora_ls.yaml",
    "configs/agnews_lora_rank_ls.yaml",
    "configs/agnews_lora_gce.yaml",
    "configs/agnews_lora_fwd.yaml",
]

RANK_SWEEP_CONFIGS = [
    "configs/rank_sweep/sst2_lora_r1_ce.yaml",
    "configs/rank_sweep/sst2_lora_r4_ce.yaml",
    "configs/rank_sweep/sst2_lora_r16_ce.yaml",
    "configs/rank_sweep/sst2_lora_r64_ce.yaml",
    "configs/rank_sweep/agnews_lora_r1_ce.yaml",
    "configs/rank_sweep/agnews_lora_r4_ce.yaml",
    "configs/rank_sweep/agnews_lora_r16_ce.yaml",
    "configs/rank_sweep/agnews_lora_r64_ce.yaml",
]

DEBERTA_CONFIGS = [
    "configs/backbones/sst2_deberta_fft_ce.yaml",
    "configs/backbones/sst2_deberta_lora_ce.yaml",
]

MAIN_NOISES = ["clean", "sym_0.1", "sym_0.2", "sym_0.3", "asym_0.3"]


def load_tuned_cfg(cfg_path: str, tuning_root: Path) -> dict:
    cfg = load_yaml(cfg_path)
    exp_id = cfg["experiment_id"]
    hp_file = tuning_root / cfg["dataset"] / exp_id / "best_hparams.json"
    if hp_file.exists():
        best = json.loads(hp_file.read_text(encoding="utf-8"))["best_params"]
        cfg = deepcopy(cfg)
        cfg.update(best)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Phase 3 experiment runner.")
    ap.add_argument("--stage", required=True, choices=["tune", "main", "ranks", "deberta"])
    ap.add_argument("--n-trials", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--tuning-root", default="results/tuning")
    ap.add_argument("--results-root", default="results/final")
    args = ap.parse_args()

    tuning_root = Path(args.tuning_root)
    results_root = Path(args.results_root)

    if args.stage == "tune":
        for cp in MAIN_CONFIGS + DEBERTA_CONFIGS:
            cfg = load_yaml(cp)
            out_hp = tuning_root / cfg["dataset"] / cfg["experiment_id"] / "best_hparams.json"
            if out_hp.exists():
                print(f"[SKIP tuned] {cfg['experiment_id']}")
                continue
            tune_method(cfg, n_trials=args.n_trials, out_root=tuning_root)
        return

    if args.stage == "main":
        jobs = [(cp, MAIN_NOISES) for cp in MAIN_CONFIGS]
    elif args.stage == "ranks":
        jobs = [(cp, ["sym_0.2"]) for cp in RANK_SWEEP_CONFIGS]
    else:
        jobs = [(cp, ["clean", "sym_0.2", "asym_0.3"]) for cp in DEBERTA_CONFIGS]

    for cp, noises in jobs:
        cfg = load_tuned_cfg(cp, tuning_root)
        # Rank-sweep configs inherit tuned LoRA-CE lr/wd/epochs/bs for the same dataset
        if args.stage == "ranks":
            ds_tag = "agnews" if cfg["dataset"] == "ag_news" else cfg["dataset"]
            ref_hp = tuning_root / cfg["dataset"] / f"{ds_tag}_lora_ce" / "best_hparams.json"
            if ref_hp.exists():
                cfg.update(json.loads(ref_hp.read_text(encoding="utf-8"))["best_params"])

        exp_id = cfg["experiment_id"]
        for noise in noises:
            for seed in args.seeds:
                out_dir = results_root / exp_id / noise / f"seed_{seed}"
                if (out_dir / "metrics.json").exists():
                    print(f"[SKIP] {exp_id} {noise} seed={seed}")
                    continue
                run_training(cfg, noise_name=noise, seed=seed, allow_test=True, out_dir=out_dir)


if __name__ == "__main__":
    main()
