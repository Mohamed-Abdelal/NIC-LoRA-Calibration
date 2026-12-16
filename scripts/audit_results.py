r"""Phase 4A strict integrity, contamination, NaN/Inf, leakage, and compute audit for `results/`.

Verifies:
  1. Exactly 20/20 tuned Optuna studies (18 main + 2 DeBERTa) with `test_set_accessed == False`.
  2. Exactly 450/450 final runs (380 main/ablation + 70 RQ3), zero corrupt JSONs, zero stale Phase 2 dry-runs.
  3. Zero NaN/Inf values anywhere across all numeric fields of all 470 JSON files.
  4. Exact hardware attribution & GPU-hour breakdowns across tuning, main, rank-sweep, and DeBERTa stages.

Usage: .\.venv\Scripts\python.exe scripts/audit_results.py --results-dir results --out results/audit_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils import load_yaml, save_json

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
MAIN_CONFIGS = [
    "configs/sst2_fft_ce.yaml", "configs/sst2_fft_ls.yaml", "configs/sst2_fft_gce.yaml", "configs/sst2_fft_fwd.yaml",
    "configs/sst2_lora_ce.yaml", "configs/sst2_lora_ls.yaml", "configs/sst2_lora_gce.yaml", "configs/sst2_lora_fwd.yaml",
    "configs/sst2_lora_rank_ls.yaml",
    "configs/agnews_fft_ce.yaml", "configs/agnews_fft_ls.yaml", "configs/agnews_fft_gce.yaml", "configs/agnews_fft_fwd.yaml",
    "configs/agnews_lora_ce.yaml", "configs/agnews_lora_ls.yaml", "configs/agnews_lora_gce.yaml", "configs/agnews_lora_fwd.yaml",
    "configs/agnews_lora_rank_ls.yaml",
]
RANK_SWEEP_CONFIGS = [
    "configs/rank_sweep/sst2_lora_r1_ce.yaml", "configs/rank_sweep/sst2_lora_r4_ce.yaml",
    "configs/rank_sweep/sst2_lora_r16_ce.yaml", "configs/rank_sweep/sst2_lora_r64_ce.yaml",
    "configs/rank_sweep/agnews_lora_r1_ce.yaml", "configs/rank_sweep/agnews_lora_r4_ce.yaml",
    "configs/rank_sweep/agnews_lora_r16_ce.yaml", "configs/rank_sweep/agnews_lora_r64_ce.yaml",
]
DEBERTA_CONFIGS = [
    "configs/backbones/sst2_deberta_fft_ce.yaml",
    "configs/backbones/sst2_deberta_lora_ce.yaml",
    "configs/backbones/sst2_deberta_lora_ls.yaml",
]
BERT_CONFIGS = [
    "configs/backbones/sst2_bert_fft_ce.yaml",
    "configs/backbones/sst2_bert_lora_ce.yaml",
    "configs/backbones/sst2_bert_lora_ls.yaml",
]
CORE_NOISES = ["clean", "sym_0.2", "sym_0.3", "asym_0.3"]
EXTRA_SYM01 = {"sst2_fft_ce", "sst2_lora_ce", "agnews_fft_ce", "agnews_lora_ce"}
SECONDARY_NOISES = ["clean", "sym_0.2", "asym_0.3"]


def _expected_paths(tuning_root: Path, final_root: Path, secondary_backbone: str = "bert"):
    if secondary_backbone == "bert":
        sec_configs = BERT_CONFIGS
    elif secondary_backbone == "deberta":
        sec_configs = DEBERTA_CONFIGS
    else:
        sec_configs = BERT_CONFIGS + DEBERTA_CONFIGS

    exp_tune, exp_train, exp_rq3 = set(), set(), set()
    for cp in MAIN_CONFIGS + sec_configs:
        cfg = load_yaml(cp)
        exp_tune.add((tuning_root / cfg["dataset"] / cfg["experiment_id"] / "best_hparams.json").resolve())
    for cp in MAIN_CONFIGS:
        cfg = load_yaml(cp)
        eid = cfg["experiment_id"]
        noises = list(CORE_NOISES) + (["sym_0.1"] if eid in EXTRA_SYM01 else [])
        for n in noises:
            for s in DEFAULT_SEEDS:
                exp_train.add((final_root / eid / n / f"seed_{s}" / "metrics.json").resolve())
    for cp in RANK_SWEEP_CONFIGS:
        cfg = load_yaml(cp)
        for s in DEFAULT_SEEDS:
            exp_rq3.add((final_root / cfg["experiment_id"] / "sym_0.2" / f"seed_{s}" / "metrics.json").resolve())
    for cp in sec_configs:
        cfg = load_yaml(cp)
        for n in SECONDARY_NOISES:
            for s in DEFAULT_SEEDS:
                exp_rq3.add((final_root / cfg["experiment_id"] / n / f"seed_{s}" / "metrics.json").resolve())
    return exp_tune, exp_train, exp_rq3


def _find_non_finite(obj: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{prefix}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{prefix}[{i}]"))
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/audit_report.json")
    ap.add_argument("--secondary-backbone", default="bert", choices=["bert", "deberta", "both"])
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    tuning_root = rdir / "tuning"
    final_root = rdir / "final"

    exp_tune_paths, exp_train_paths, exp_rq3_paths = _expected_paths(
        tuning_root, final_root, secondary_backbone=args.secondary_backbone
    )
    exp_final_paths = exp_train_paths | exp_rq3_paths

    actual_tune_paths = {p.resolve() for p in tuning_root.rglob("best_hparams.json")} if tuning_root.exists() else set()
    actual_final_paths = {p.resolve() for p in final_root.rglob("metrics.json")} if final_root.exists() else set()

    missing_tune = sorted(str(p.relative_to(REPO_ROOT)) for p in exp_tune_paths - actual_tune_paths)
    extra_tune = sorted(str(p.relative_to(REPO_ROOT)) for p in actual_tune_paths - exp_tune_paths)
    missing_final = sorted(str(p.relative_to(REPO_ROOT)) for p in exp_final_paths - actual_final_paths)
    extra_final = sorted(str(p.relative_to(REPO_ROOT)) for p in actual_final_paths - exp_final_paths)

    corrupt_files: list[str] = []
    non_finite_hits: list[str] = []
    tuning_leakage_hits: list[str] = []
    missing_calibrators: list[str] = []
    missing_logits_npz: list[str] = []

    req_cals = {
        "uncal", "vanilla_ts", "joint_trans_ts", "direct_inv_sym", "direct_inv_full",
        "nic_sym", "nic_full", "oracle_t", "oracle_clean_ts",
    }

    gpu_counts_tune: Counter[str] = Counter()
    gpu_counts_final: Counter[str] = Counter()
    gpu_sec_by_stage: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    max_vram_by_gpu: dict[str, float] = defaultdict(float)
    total_tune_trials = 0
    ood_count = 0

    for p in sorted(actual_tune_paths):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            corrupt_files.append(f"{p}: {exc}")
            continue
        bad = _find_non_finite(d)
        if bad:
            non_finite_hits.append(f"{p.name}: {bad[:5]}")
        if d.get("test_set_accessed") is not False:
            tuning_leakage_hits.append(str(p))
        gpu = str((d.get("device_info") or {}).get("gpu_name") or "unknown")
        sec = float(d.get("total_tuning_runtime_sec", 0.0))
        vram = float(d.get("max_peak_vram_gb", 0.0))
        eid_str = str(d.get("experiment_id", ""))
        if "bert" in eid_str and "deberta" not in eid_str:
            stage_tag = "tune_bert"
        elif "deberta" in eid_str:
            stage_tag = "tune_deberta"
        else:
            stage_tag = "tune_main"
        gpu_counts_tune[gpu] += 1
        gpu_sec_by_stage[stage_tag][gpu] += sec
        max_vram_by_gpu[gpu] = max(max_vram_by_gpu[gpu], vram)
        total_tune_trials += int(d.get("n_trials", 0))

    for p in sorted(actual_final_paths):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            corrupt_files.append(f"{p}: {exc}")
            continue
        bad = _find_non_finite(d)
        if bad:
            non_finite_hits.append(f"{p}: {bad[:5]}")
        cals = set((d.get("test_calibration") or {}).get("methods", {}).keys())
        miss_c = req_cals - cals
        if miss_c:
            missing_calibrators.append(f"{p}: missing {sorted(miss_c)}")
        if not (p.parent / "logits.npz").exists():
            missing_logits_npz.append(str(p.parent))
        if "ood_imdb_calibration" in d:
            ood_count += 1

        gpu = str((d.get("device_info") or {}).get("gpu_name") or "unknown")
        sec = float(d.get("runtime_sec", 0.0))
        vram = float(d.get("peak_vram_gb", 0.0))
        eid_str = str(d.get("experiment_id", ""))
        if p in exp_train_paths:
            stage_tag = "train_main"
        elif "bert" in eid_str and "deberta" not in eid_str:
            stage_tag = "rq3_bert"
        elif "deberta" in eid_str:
            stage_tag = "rq3_deberta"
        else:
            stage_tag = "rq3_rank_sweep"
        gpu_counts_final[gpu] += 1
        gpu_sec_by_stage[stage_tag][gpu] += sec
        max_vram_by_gpu[gpu] = max(max_vram_by_gpu[gpu], vram)

    # Check disk footprint inside results/
    size_by_ext: Counter[str] = Counter()
    count_by_ext: Counter[str] = Counter()
    for f in rdir.rglob("*"):
        if f.is_file():
            ext = f.suffix.lower() or "<none>"
            size_by_ext[ext] += f.stat().st_size
            count_by_ext[ext] += 1

    stage_gpu_hours = {
        st: {g: round(s / 3600.0, 4) for g, s in sorted(gmap.items())}
        for st, gmap in sorted(gpu_sec_by_stage.items())
    }
    stage_totals_h = {st: round(sum(gmap.values()) / 3600.0, 4) for st, gmap in sorted(gpu_sec_by_stage.items())}
    device_totals_sec: Counter[str] = Counter()
    for gmap in gpu_sec_by_stage.values():
        for g, s in gmap.items():
            device_totals_sec[g] += s
    device_totals_h = {g: round(s / 3600.0, 4) for g, s in sorted(device_totals_sec.items())}
    grand_total_h = round(sum(device_totals_sec.values()) / 3600.0, 4)

    report = {
        "counts": {
            "expected_tune": len(exp_tune_paths),
            "actual_tune": len(actual_tune_paths),
            "total_tune_trials": total_tune_trials,
            "expected_train_main": len(exp_train_paths),
            "expected_rq3": len(exp_rq3_paths),
            "expected_final_total": len(exp_final_paths),
            "actual_final_total": len(actual_final_paths),
            "ood_imdb_runs": ood_count,
        },
        "integrity": {
            "missing_tune": missing_tune,
            "extra_tune": extra_tune,
            "missing_final": missing_final,
            "extra_final": extra_final,
            "corrupt_files": corrupt_files,
            "non_finite_hits": non_finite_hits,
            "tuning_leakage_hits": tuning_leakage_hits,
            "missing_calibrators": missing_calibrators,
            "missing_logits_npz_count": len(missing_logits_npz),
            "all_passed": (
                len(missing_tune) == 0
                and len(extra_tune) == 0
                and len(missing_final) == 0
                and len(extra_final) == 0
                and len(corrupt_files) == 0
                and len(non_finite_hits) == 0
                and len(tuning_leakage_hits) == 0
                and len(missing_calibrators) == 0
            ),
        },
        "hardware": {
            "tune_studies_by_gpu": dict(gpu_counts_tune),
            "final_runs_by_gpu": dict(gpu_counts_final),
            "gpu_hours_by_stage_and_device": stage_gpu_hours,
            "gpu_hours_by_stage": stage_totals_h,
            "gpu_hours_by_device": device_totals_h,
            "grand_total_gpu_hours": grand_total_h,
            "max_peak_vram_gb_by_gpu": {g: round(v, 3) for g, v in sorted(max_vram_by_gpu.items())},
        },
        "disk_footprint_mb_by_ext": {k: round(v / 1e6, 2) for k, v in sorted(size_by_ext.items())},
        "file_count_by_ext": dict(sorted(count_by_ext.items())),
    }
    save_json(report, args.out)
    print(json.dumps(report, indent=2))
    if not report["integrity"]["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
