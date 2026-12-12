"""Aggregate multi-seed experiment JSON logs and run paired statistical significance tests.

Reads exclusively from executed run logs (`results/final/**/metrics.json`); zero hardcoded values.

Usage:
  python -m src.eval --results-root results/final --out results/final/aggregated_summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration import paired_significance_test
from src.utils import save_json

METRIC_KEYS = [
    "accuracy",
    "macro_f1",
    "ece_15",
    "adaptive_ece_15",
    "nll",
    "brier",
    "mean_conf",
    "signed_gap",
]


def load_all_runs(results_root: str | Path) -> list[dict[str, Any]]:
    root = Path(results_root)
    if not root.exists():
        return []
    runs: list[dict[str, Any]] = []
    for p in sorted(root.rglob("metrics.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["_source_path"] = str(p)
            runs.append(data)
        except Exception:
            continue
    return runs


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group runs by (experiment_id, dataset, noise_name) and compute mean ± std over seeds."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    gpu_seconds: dict[str, float] = defaultdict(float)

    for r in runs:
        gpu = str((r.get("device_info") or {}).get("gpu_name") or "cpu")
        gpu_seconds[gpu] += float(r.get("runtime_sec", 0.0))
        if "test_calibration" not in r:
            continue
        key = (str(r["experiment_id"]), str(r["dataset"]), str(r["noise_name"]))
        grouped[key].append(r)

    groups_out: list[dict[str, Any]] = []
    total_runtime_sec = sum(gpu_seconds.values())

    for (exp_id, dataset, noise), items in sorted(grouped.items()):
        items = sorted(items, key=lambda x: int(x["seed"]))
        seeds = [int(x["seed"]) for x in items]

        cal_methods = sorted(items[0]["test_calibration"]["methods"].keys())
        cal_agg: dict[str, dict[str, dict[str, float]]] = {}
        for cm in cal_methods:
            cal_agg[cm] = {}
            for mk in METRIC_KEYS:
                vals = np.array([float(x["test_calibration"]["methods"][cm][mk]) for x in items], dtype=np.float64)
                cal_agg[cm][mk] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n": int(len(vals)),
                }

        sig_tests: dict[str, Any] = {}
        if len(items) >= 2 and "nic_sym" in cal_methods:
            for comp in ("uncal", "vanilla_ts", "direct_inv_sym", "joint_trans_ts"):
                if comp not in cal_methods:
                    continue
                sig_tests[f"nic_sym_vs_{comp}"] = {}
                for mk in ("ece_15", "adaptive_ece_15", "nll", "brier", "accuracy"):
                    va = [float(x["test_calibration"]["methods"]["nic_sym"][mk]) for x in items]
                    vb = [float(x["test_calibration"]["methods"][comp][mk]) for x in items]
                    sig_tests[f"nic_sym_vs_{comp}"][mk] = paired_significance_test(va, vb)

        mem_vals = np.array([float(x["memorization"]["noise_memorization_rate"]) for x in items], dtype=np.float64)
        eta_err_vals = np.array(
            [float(x["test_calibration"]["diagnostics"].get("abs_eta_error_anchor", 0.0)) for x in items],
            dtype=np.float64,
        )

        ood_agg: dict[str, Any] | None = None
        if all("ood_imdb_calibration" in x for x in items):
            ood_agg = {}
            for cm in cal_methods:
                ood_agg[cm] = {}
                for mk in METRIC_KEYS:
                    vals = np.array(
                        [float(x["ood_imdb_calibration"]["methods"][cm][mk]) for x in items], dtype=np.float64
                    )
                    ood_agg[cm][mk] = {
                        "mean": float(vals.mean()),
                        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        "n": int(len(vals)),
                    }

        groups_out.append({
            "experiment_id": exp_id,
            "dataset": dataset,
            "noise_name": noise,
            "adapter_mode": items[0]["model_stats"]["adapter_mode"],
            "lora_r": items[0]["model_stats"]["lora_r"],
            "loss_name": items[0]["config"].get("loss_name", "ce"),
            "model_name": items[0]["model_stats"]["model_name"],
            "seeds": seeds,
            "n_seeds": len(seeds),
            "memorization_rate": {
                "mean": float(mem_vals.mean()),
                "std": float(mem_vals.std(ddof=1)) if len(mem_vals) > 1 else 0.0,
            },
            "abs_eta_error_anchor": {
                "mean": float(eta_err_vals.mean()),
                "std": float(eta_err_vals.std(ddof=1)) if len(eta_err_vals) > 1 else 0.0,
            },
            "mean_runtime_sec": float(np.mean([float(x.get("runtime_sec", 0.0)) for x in items])),
            "max_peak_vram_gb": float(np.max([float(x.get("peak_vram_gb", 0.0)) for x in items])),
            "test_metrics": cal_agg,
            "ood_imdb_metrics": ood_agg,
            "paired_significance": sig_tests,
        })

    return {
        "n_runs": len(runs),
        "n_groups": len(groups_out),
        "total_gpu_hours": round(total_runtime_sec / 3600.0, 4),
        "gpu_hours_by_device": {k: round(v / 3600.0, 4) for k, v in sorted(gpu_seconds.items())},
        "groups": groups_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate multi-seed results and compute significance.")
    ap.add_argument("--results-root", default="results/final")
    ap.add_argument("--out", default="results/final/aggregated_summary.json")
    args = ap.parse_args()

    runs = load_all_runs(args.results_root)
    agg = aggregate_runs(runs)
    save_json(agg, args.out)
    print(f"Aggregated {agg['n_runs']} runs across {agg['n_groups']} groups ({agg['total_gpu_hours']} GPU-h) -> {args.out}")


if __name__ == "__main__":
    main()
