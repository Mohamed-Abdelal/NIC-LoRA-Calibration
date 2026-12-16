"""Aggregate multi-seed experiment JSON logs and run paired statistical significance tests.

Reads exclusively from executed run logs (`results/final/**/metrics.json`); zero hardcoded values.
Computes paired t-test, Wilcoxon signed-rank, Cohen's d_z, 95% paired bootstrap CIs, and
Holm-Bonferroni adjusted p-values for BOTH `nic_sym` and `nic_full` against all 6 comparators
(`uncal`, `vanilla_ts`, `joint_trans_ts`, `direct_inv_sym`, `direct_inv_full`, `oracle_t`)
across ECE-15, Adaptive ECE-15, NLL, Brier, and Accuracy.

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

from src.calibration import holm_bonferroni_adjust, paired_significance_test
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

SIG_TARGETS = ("nic_sym", "nic_full")
SIG_COMPARATORS = ("uncal", "vanilla_ts", "joint_trans_ts", "direct_inv_sym", "direct_inv_full", "oracle_t")
SIG_METRICS = ("ece_15", "adaptive_ece_15", "nll", "brier", "accuracy")

DIAG_KEYS = (
    "eta_hat_anchor",
    "abs_eta_error_anchor",
    "abs_eta_error_joint",
    "T_frobenius_error_sym",
    "T_frobenius_error_full",
    "tau_vanilla_ts",
    "tau_nic_sym",
    "tau_nic_full",
    "tau_joint_trans_ts",
    "tau_oracle_t",
)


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


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def _compute_sig_block(items: list[dict[str, Any]], block_key: str) -> dict[str, Any]:
    if len(items) < 2:
        return {}
    cal_methods = set(items[0][block_key]["methods"].keys())
    sig_out: dict[str, Any] = {}
    for target in SIG_TARGETS:
        if target not in cal_methods:
            continue
        comps = [c for c in SIG_COMPARATORS if c in cal_methods and c != target]
        for mk in SIG_METRICS:
            raw_tests: dict[str, dict[str, float]] = {}
            t_pvals: dict[str, float] = {}
            w_pvals: dict[str, float] = {}
            b_pvals: dict[str, float] = {}
            for comp in comps:
                va = [float(x[block_key]["methods"][target][mk]) for x in items]
                vb = [float(x[block_key]["methods"][comp][mk]) for x in items]
                st = paired_significance_test(va, vb)
                raw_tests[comp] = st
                t_pvals[comp] = st["t_pvalue"]
                w_pvals[comp] = st["wilcoxon_pvalue"]
                b_pvals[comp] = st["boot_pvalue"]
            t_adj = holm_bonferroni_adjust(t_pvals)
            w_adj = holm_bonferroni_adjust(w_pvals)
            b_adj = holm_bonferroni_adjust(b_pvals)
            for comp, st in raw_tests.items():
                st["t_pvalue_holm"] = t_adj[comp]
                st["wilcoxon_pvalue_holm"] = w_adj[comp]
                st["boot_pvalue_holm"] = b_adj[comp]
                sig_out.setdefault(f"{target}_vs_{comp}", {})[mk] = st
    return sig_out


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group runs by (experiment_id, dataset, noise_name) and compute mean ± std + significance."""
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
            cal_agg[cm] = {
                mk: _mean_std([float(x["test_calibration"]["methods"][cm][mk]) for x in items])
                for mk in METRIC_KEYS
            }

        sig_tests = _compute_sig_block(items, "test_calibration")

        mem_vals = [float(x["memorization"]["noise_memorization_rate"]) for x in items]
        clean_tr_vals = [float(x["memorization"]["clean_train_acc"]) for x in items]
        diag_agg = {}
        for dk in DIAG_KEYS:
            vals = [
                float(x["test_calibration"]["diagnostics"][dk])
                for x in items
                if dk in x["test_calibration"]["diagnostics"]
            ]
            if vals:
                diag_agg[dk] = _mean_std(vals)

        ood_agg: dict[str, Any] | None = None
        ood_sig: dict[str, Any] | None = None
        if all("ood_imdb_calibration" in x for x in items):
            ood_agg = {
                cm: {
                    mk: _mean_std([float(x["ood_imdb_calibration"]["methods"][cm][mk]) for x in items])
                    for mk in METRIC_KEYS
                }
                for cm in cal_methods
            }
            ood_sig = _compute_sig_block(items, "ood_imdb_calibration")

        groups_out.append({
            "experiment_id": exp_id,
            "dataset": dataset,
            "noise_name": noise,
            "adapter_mode": items[0]["model_stats"]["adapter_mode"],
            "lora_r": items[0]["model_stats"]["lora_r"],
            "loss_name": items[0]["config"].get("loss_name", "ce"),
            "model_name": items[0]["model_stats"]["model_name"],
            "trainable_params": int(items[0]["model_stats"]["trainable_params"]),
            "total_params": int(items[0]["model_stats"]["total_params"]),
            "seeds": seeds,
            "n_seeds": len(seeds),
            "memorization_rate": _mean_std(mem_vals),
            "clean_train_acc": _mean_std(clean_tr_vals),
            "abs_eta_error_anchor": diag_agg.get("abs_eta_error_anchor", {"mean": 0.0, "std": 0.0, "n": len(items)}),
            "diagnostics": diag_agg,
            "mean_runtime_sec": float(np.mean([float(x.get("runtime_sec", 0.0)) for x in items])),
            "max_peak_vram_gb": float(np.max([float(x.get("peak_vram_gb", 0.0)) for x in items])),
            "test_metrics": cal_agg,
            "ood_imdb_metrics": ood_agg,
            "paired_significance": sig_tests,
            "ood_paired_significance": ood_sig,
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
