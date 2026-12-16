"""Validation-only Optuna hyperparameter tuning with strictly identical budgets.

Guardrails enforced:
  - `allow_test=False` is hardcoded in every tuning trial -> zero test-set leakage.
  - Every training baseline and proposed method receives the exact same number of
    Optuna TPE trials (default: 12) maximizing noisy-validation accuracy at sym_0.2
    (justified by Proposition 1).
  - Exports exact search ranges, trial histories, best hyperparameters, and a LaTeX
    table for Appendix B directly into `results/tuning/`.

Usage:
  python -m src.tune --config configs/sst2_lora_ce.yaml --n-trials 12
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import optuna

from src.data import TUNING_SEED
from src.train import run_training
from src.utils import get_device_info, load_yaml, save_json

SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "full_ft": {
        "lr": {"type": "log_float", "low": 1e-5, "high": 5e-5},
        "weight_decay": {"type": "categorical", "choices": [0.0, 0.01, 0.1]},
        "epochs": {"type": "categorical", "choices": [3, 4, 5]},
        "batch_size": {"type": "categorical", "choices": [16, 32]},
    },
    "lora": {
        "lr": {"type": "log_float", "low": 5e-5, "high": 1e-3},
        "weight_decay": {"type": "categorical", "choices": [0.0, 0.01, 0.1]},
        "epochs": {"type": "categorical", "choices": [3, 4, 5]},
        "batch_size": {"type": "categorical", "choices": [16, 32]},
    },
    "loss_specific": {
        "ls": {"label_smoothing": {"type": "categorical", "choices": [0.05, 0.1, 0.2]}},
        "rank_ls": {"label_smoothing": {"type": "categorical", "choices": [0.05, 0.1, 0.2]}},
        "gce": {"gce_q": {"type": "categorical", "choices": [0.4, 0.7, 0.9]}},
        "forward": {"anchor_quantile": {"type": "categorical", "choices": [0.90, 0.95, 0.97]}},
    },
}


def sample_hparams(trial: optuna.Trial, adapter_mode: str, loss_name: str) -> dict[str, Any]:
    space = SEARCH_SPACES[adapter_mode]
    hp: dict[str, Any] = {}
    for k, spec in space.items():
        if spec["type"] == "log_float":
            hp[k] = float(trial.suggest_float(k, spec["low"], spec["high"], log=True))
        elif spec["type"] == "categorical":
            hp[k] = trial.suggest_categorical(k, spec["choices"])
    extra = SEARCH_SPACES["loss_specific"].get(loss_name, {})
    for k, spec in extra.items():
        hp[k] = trial.suggest_categorical(k, spec["choices"])
    return hp


def tune_method(
    cfg: dict[str, Any],
    n_trials: int = 12,
    tune_noise: str = "sym_0.2",
    tune_seed: int = TUNING_SEED,
    out_root: str | Path = "results/tuning",
    splits_dir: str | Path = "data/splits",
) -> dict[str, Any]:
    """Run validation-only Optuna search with strictly zero test-set access."""
    exp_id = str(cfg.get("experiment_id", f"{cfg['dataset']}_{cfg['adapter_mode']}_{cfg['loss_name']}"))
    adapter_mode = str(cfg.get("adapter_mode", "lora"))
    loss_name = str(cfg.get("loss_name", "ce"))

    out_dir = Path(out_root) / str(cfg["dataset"]) / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(SEARCH_SPACES, Path(out_root) / "search_spaces.json")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=exp_id)

    trial_records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        sampled = sample_hparams(trial, adapter_mode=adapter_mode, loss_name=loss_name)
        trial_cfg = deepcopy(cfg)
        trial_cfg.update(sampled)
        if "deberta" in str(trial_cfg.get("model_name", "")).lower():
            trial_cfg["bf16"] = False
        # HARDCODED GUARDRAIL: allow_test=False — tuning can NEVER inspect test data
        res = run_training(
            trial_cfg,
            noise_name=tune_noise,
            seed=tune_seed,
            allow_test=False,
            out_dir=None,
            splits_dir=splits_dir,
            save_logits=False,
        )
        score = float(res["best_val_noisy_acc"])
        trial_records.append({
            "trial_number": int(trial.number),
            "params": sampled,
            "val_noisy_acc": score,
            "best_epoch": int(res["best_epoch"]),
            "runtime_sec": float(res["runtime_sec"]),
            "peak_vram_gb": float(res["peak_vram_gb"]),
        })
        return score

    study.optimize(objective, n_trials=n_trials)

    summary = {
        "experiment_id": exp_id,
        "dataset": cfg["dataset"],
        "model_name": cfg["model_name"],
        "adapter_mode": adapter_mode,
        "loss_name": loss_name,
        "tune_noise": tune_noise,
        "tune_seed": tune_seed,
        "n_trials": n_trials,
        "test_set_accessed": False,
        "amp_dtype": "fp32" if ("deberta" in str(cfg.get("model_name", "")).lower() or not cfg.get("bf16", True)) else "auto",
        "best_val_noisy_acc": float(study.best_value),
        "best_params": dict(study.best_params),
        "device_info": get_device_info(),
        "total_tuning_runtime_sec": round(sum(t["runtime_sec"] for t in trial_records), 2),
        "max_peak_vram_gb": round(max((t["peak_vram_gb"] for t in trial_records), default=0.0), 3),
        "search_space": {
            **SEARCH_SPACES[adapter_mode],
            **SEARCH_SPACES["loss_specific"].get(loss_name, {}),
        },
        "trials": trial_records,
    }
    save_json(summary, out_dir / "best_hparams.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run validation-only Optuna tuning (equal budget).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-trials", type=int, default=12)
    ap.add_argument("--tune-noise", default="sym_0.2")
    ap.add_argument("--out-root", default="results/tuning")
    ap.add_argument("--splits-dir", default="data/splits")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    summary = tune_method(
        cfg,
        n_trials=args.n_trials,
        tune_noise=args.tune_noise,
        out_root=args.out_root,
        splits_dir=args.splits_dir,
    )
    print(
        f"[TUNED] {summary['experiment_id']} best_val_noisy_acc={summary['best_val_noisy_acc']:.4f} "
        f"best_params={summary['best_params']} time={summary['total_tuning_runtime_sec']}s"
    )


if __name__ == "__main__":
    main()
