"""G4-optimized single-tab parallel orchestrator for Phase 3 (Colab G4 / A100 / L4 / T4).

Features:
  - Hardware-aware auto-concurrency (`--local-workers auto`):
      * G4 / RTX PRO 6000 (>=90 GB VRAM & >=24 vCPUs): 6 workers
      * A100 80 GB (>=75 GB VRAM):                     4 workers
      * A100 40 GB (>=36 GB VRAM):                     3 workers
      * L4 24 GB   (>=20 GB VRAM):                     2 workers
      * T4 / <20 GB VRAM:                              1 worker
  - Single-threaded HF model & dataset pre-cache step before spawning workers.
  - Longest-Processing-Time (LPT) job scheduling so slow AG News Full FT runs start first.
  - OOM-safe execution: catches CUDA OOM per job and retries failed jobs serially at the end.
  - Disconnect-proof atomic JSON writes (`src/utils.save_json`) + 100% resume-safe skip check.
  - Stages: `pilot` (validation-only diagnostic + live ETA), `tune`, `train`, `rq3`, `full_run`.

Usage:
  python scripts/run_phase3.py --stage pilot --results-dir /content/drive/MyDrive/NIC_LoRA_Project/results
  python scripts/run_phase3.py --stage full_run --local-workers auto --results-dir /content/drive/MyDrive/NIC_LoRA_Project/results
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import DEFAULT_SEEDS
from src.train import run_training
from src.utils import get_device_info, is_valid_json_file, load_yaml, save_json

SST2_MAIN_CONFIGS = [
    "configs/sst2_fft_ce.yaml",
    "configs/sst2_fft_ls.yaml",
    "configs/sst2_fft_gce.yaml",
    "configs/sst2_fft_fwd.yaml",
    "configs/sst2_lora_ce.yaml",
    "configs/sst2_lora_ls.yaml",
    "configs/sst2_lora_gce.yaml",
    "configs/sst2_lora_fwd.yaml",
    "configs/sst2_lora_rank_ls.yaml",
]

AGNEWS_MAIN_CONFIGS = [
    "configs/agnews_fft_ce.yaml",
    "configs/agnews_fft_ls.yaml",
    "configs/agnews_fft_gce.yaml",
    "configs/agnews_fft_fwd.yaml",
    "configs/agnews_lora_ce.yaml",
    "configs/agnews_lora_ls.yaml",
    "configs/agnews_lora_gce.yaml",
    "configs/agnews_lora_fwd.yaml",
    "configs/agnews_lora_rank_ls.yaml",
]

MAIN_CONFIGS = SST2_MAIN_CONFIGS + AGNEWS_MAIN_CONFIGS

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
    "configs/backbones/sst2_deberta_lora_ls.yaml",
]

BERT_CONFIGS = [
    "configs/backbones/sst2_bert_fft_ce.yaml",
    "configs/backbones/sst2_bert_lora_ce.yaml",
    "configs/backbones/sst2_bert_lora_ls.yaml",
]

CORE_NOISES = ["clean", "sym_0.2", "sym_0.3", "asym_0.3"]
EXTRA_SYM01_METHODS = {"sst2_fft_ce", "sst2_lora_ce", "agnews_fft_ce", "agnews_lora_ce"}
DEBERTA_NOISES = ["clean", "sym_0.2", "asym_0.3"]
BERT_NOISES = ["clean", "sym_0.2", "asym_0.3"]
TUNE_TRIALS_BY_DATASET = {"sst2": 12, "ag_news": 8}


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    kind: str  # "tune" | "train"
    config_path: str
    dataset: str
    adapter_mode: str
    estimated_cost: float
    expected_output: str
    noise: str | None = None
    seed: int = 42
    n_trials: int = 12
    tuned_ref_exp: str | None = None


def select_local_workers(vram_gb: float, cpu_count: int) -> int:
    """Hardware-aware concurrency policy for 1 single Colab browser tab."""
    if vram_gb >= 90.0 and cpu_count >= 24:
        return 6  # G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, 48 vCPUs)
    if vram_gb >= 75.0:
        return 4  # A100 80 GB
    if vram_gb >= 36.0:
        return 3  # A100 40 GB
    if vram_gb >= 20.0:
        return 2  # L4 24 GB
    return 1      # T4 / <20 GB VRAM / CPU


def resolve_workers(arg: str) -> tuple[int, dict[str, Any]]:
    dev = get_device_info()
    if arg.strip().lower() == "auto":
        n = select_local_workers(float(dev["total_vram_gb"]), int(dev["cpu_count"]))
        return n, dev
    n = max(1, int(arg))
    return n, dev


def estimate_job_cost(dataset: str, adapter_mode: str, kind: str, n_trials: int = 1) -> float:
    """Relative wall-clock weight for Longest-Processing-Time (LPT) scheduling."""
    base = 1.0
    if dataset == "ag_news":
        base = 3.0 if adapter_mode == "full_ft" else 2.2
    elif dataset == "sst2":
        base = 1.2 if adapter_mode == "full_ft" else 1.0
    if kind == "tune":
        return base * float(n_trials)
    return base


def sort_jobs_lpt(jobs: list[JobSpec]) -> list[JobSpec]:
    """Longest-Processing-Time first (deterministic tie-break by job_id)."""
    return sorted(jobs, key=lambda j: (-j.estimated_cost, j.job_id))


def precache_huggingface_assets(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
) -> None:
    """Single-threaded pre-cache of models & datasets onto local SSD before spawning workers."""
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_list = models or ["roberta-base", "bert-base-uncased"]
    ds_list = datasets or ["SetFit/sst2", "fancyzhx/ag_news", "stanfordnlp/imdb"]
    print(f"[PRE-CACHE] Downloading/verifying {len(ds_list)} datasets and {len(model_list)} backbones...", flush=True)
    t0 = time.perf_counter()
    for ds_id in ds_list:
        load_dataset(ds_id)
    for m_id in model_list:
        AutoTokenizer.from_pretrained(m_id)
        AutoModelForSequenceClassification.from_pretrained(m_id, num_labels=2)
    print(f"[PRE-CACHE] Ready in {time.perf_counter() - t0:.1f}s (HF_HOME={os.environ.get('HF_HOME', 'default')}).", flush=True)


def build_tune_jobs(tuning_root: Path, configs: list[str] | None = None) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    for cp in (configs or MAIN_CONFIGS):
        cfg = load_yaml(cp)
        ds = str(cfg["dataset"])
        exp_id = str(cfg["experiment_id"])
        adapter = str(cfg["adapter_mode"])
        n_trials = TUNE_TRIALS_BY_DATASET.get(ds, 12)
        out_file = tuning_root / ds / exp_id / "best_hparams.json"
        jobs.append(JobSpec(
            job_id=f"tune:{exp_id}",
            kind="tune",
            config_path=cp,
            dataset=ds,
            adapter_mode=adapter,
            estimated_cost=estimate_job_cost(ds, adapter, "tune", n_trials=n_trials),
            expected_output=str(out_file),
            n_trials=n_trials,
        ))
    return sort_jobs_lpt(jobs)


def build_train_jobs(results_root: Path, seeds: list[int]) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    for cp in MAIN_CONFIGS:
        cfg = load_yaml(cp)
        ds = str(cfg["dataset"])
        exp_id = str(cfg["experiment_id"])
        adapter = str(cfg["adapter_mode"])
        noises = list(CORE_NOISES)
        if exp_id in EXTRA_SYM01_METHODS:
            noises.insert(1, "sym_0.1")
        for noise in noises:
            for seed in seeds:
                out_file = results_root / exp_id / noise / f"seed_{seed}" / "metrics.json"
                jobs.append(JobSpec(
                    job_id=f"train:{exp_id}:{noise}:s{seed}",
                    kind="train",
                    config_path=cp,
                    dataset=ds,
                    adapter_mode=adapter,
                    estimated_cost=estimate_job_cost(ds, adapter, "train"),
                    expected_output=str(out_file),
                    noise=noise,
                    seed=seed,
                    tuned_ref_exp=exp_id,
                ))
    return sort_jobs_lpt(jobs)


def build_deberta_jobs(results_root: Path, seeds: list[int]) -> list[JobSpec]:
    """Build only the DeBERTa-v3-small RQ3 train jobs (fft_ce, lora_ce, lora_ls)."""
    jobs: list[JobSpec] = []
    for cp in DEBERTA_CONFIGS:
        cfg = load_yaml(cp)
        ds = str(cfg["dataset"])
        exp_id = str(cfg["experiment_id"])
        adapter = str(cfg["adapter_mode"])
        for noise in DEBERTA_NOISES:
            for seed in seeds:
                out_file = results_root / exp_id / noise / f"seed_{seed}" / "metrics.json"
                jobs.append(JobSpec(
                    job_id=f"rq3:{exp_id}:{noise}:s{seed}",
                    kind="train",
                    config_path=cp,
                    dataset=ds,
                    adapter_mode=adapter,
                    estimated_cost=estimate_job_cost(ds, adapter, "train") * 0.9,
                    expected_output=str(out_file),
                    noise=noise,
                    seed=seed,
                    tuned_ref_exp=exp_id,
                ))
    return sort_jobs_lpt(jobs)


def build_bert_jobs(results_root: Path, seeds: list[int]) -> list[JobSpec]:
    """Build only the BERT-base-uncased RQ3 train jobs (fft_ce, lora_ce, lora_ls)."""
    jobs: list[JobSpec] = []
    for cp in BERT_CONFIGS:
        cfg = load_yaml(cp)
        ds = str(cfg["dataset"])
        exp_id = str(cfg["experiment_id"])
        adapter = str(cfg["adapter_mode"])
        for noise in BERT_NOISES:
            for seed in seeds:
                out_file = results_root / exp_id / noise / f"seed_{seed}" / "metrics.json"
                jobs.append(JobSpec(
                    job_id=f"rq3:{exp_id}:{noise}:s{seed}",
                    kind="train",
                    config_path=cp,
                    dataset=ds,
                    adapter_mode=adapter,
                    estimated_cost=estimate_job_cost(ds, adapter, "train"),
                    expected_output=str(out_file),
                    noise=noise,
                    seed=seed,
                    tuned_ref_exp=exp_id,
                ))
    return sort_jobs_lpt(jobs)


def purge_stale_deberta_bf16_outputs(tuning_root: Path, final_root: Path) -> dict[str, int]:
    """Remove ONLY previous bf16/NaN DeBERTa files; NEVER touches RoBERTa or valid fp32 DeBERTa runs."""
    import math

    def _has_non_finite(obj: Any) -> bool:
        if isinstance(obj, float):
            return math.isnan(obj) or math.isinf(obj)
        if isinstance(obj, dict):
            return any(_has_non_finite(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_has_non_finite(v) for v in obj)
        return False

    purged_tune = 0
    purged_final = 0

    sst2_tune = tuning_root / "sst2"
    if sst2_tune.exists():
        for d in sorted(sst2_tune.glob("sst2_deberta_*")):
            hp = d / "best_hparams.json"
            if not hp.exists():
                continue
            try:
                data = json.loads(hp.read_text(encoding="utf-8"))
                is_stale = (data.get("amp_dtype") != "fp32") or _has_non_finite(data)
            except Exception:
                is_stale = True
            if is_stale:
                hp.unlink(missing_ok=True)
                purged_tune += 1

    if final_root.exists():
        for d in sorted(final_root.glob("sst2_deberta_*")):
            for mf in sorted(d.rglob("metrics.json")):
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    is_stale = (data.get("amp_dtype") != "fp32") or _has_non_finite(data)
                except Exception:
                    is_stale = True
                if is_stale:
                    mf.unlink(missing_ok=True)
                    (mf.parent / "logits.npz").unlink(missing_ok=True)
                    purged_final += 1

    return {"purged_tune": purged_tune, "purged_final": purged_final}


def build_rq3_jobs(results_root: Path, seeds: list[int]) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    # Rank sweep r in {1, 4, 16, 64} at sym_0.2 (r=8 & full_ft already in train stage)
    for cp in RANK_SWEEP_CONFIGS:
        cfg = load_yaml(cp)
        ds = str(cfg["dataset"])
        exp_id = str(cfg["experiment_id"])
        ds_tag = "agnews" if ds == "ag_news" else ds
        for seed in seeds:
            out_file = results_root / exp_id / "sym_0.2" / f"seed_{seed}" / "metrics.json"
            jobs.append(JobSpec(
                job_id=f"rq3:{exp_id}:sym_0.2:s{seed}",
                kind="train",
                config_path=cp,
                dataset=ds,
                adapter_mode="lora",
                estimated_cost=estimate_job_cost(ds, "lora", "train"),
                expected_output=str(out_file),
                noise="sym_0.2",
                seed=seed,
                tuned_ref_exp=f"{ds_tag}_lora_ce",
            ))

    jobs.extend(build_bert_jobs(results_root, seeds))
    return sort_jobs_lpt(jobs)


def filter_pending_jobs(jobs: list[JobSpec]) -> tuple[list[JobSpec], int]:
    """Resume-safe filter: skip only jobs whose output JSON exists and parses cleanly."""
    pending = [j for j in jobs if not is_valid_json_file(j.expected_output)]
    skipped = len(jobs) - len(pending)
    return pending, skipped


def _run_single_worker_job(
    job: JobSpec,
    tuning_root: Path,
    results_root: Path,
    splits_dir: Path,
) -> tuple[JobSpec, int, float, str]:
    """Execute one job in an isolated subprocess (clean CUDA memory release per job)."""
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    if job.kind == "tune":
        cmd = [
            sys.executable,
            "-m",
            "src.tune",
            "--config",
            job.config_path,
            "--n-trials",
            str(job.n_trials),
            "--out-root",
            str(tuning_root),
            "--splits-dir",
            str(splits_dir),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        return job, proc.returncode, time.perf_counter() - t0, (proc.stderr or proc.stdout)[-800:]

    # Train job: materialize merged tuned config into local temp file (no Drive clutter)
    cfg = load_yaml(job.config_path)
    if job.tuned_ref_exp:
        hp_path = tuning_root / job.dataset / job.tuned_ref_exp / "best_hparams.json"
        if is_valid_json_file(hp_path):
            best = json.loads(hp_path.read_text(encoding="utf-8"))["best_params"]
            cfg = deepcopy(cfg)
            cfg.update(best)

    tmp_cfg_dir = REPO_ROOT / ".cache" / "merged_configs"
    tmp_cfg_dir.mkdir(parents=True, exist_ok=True)
    safe_name = job.job_id.replace(":", "_") + f".{os.getpid()}.{threading.get_ident()}.yaml"
    tmp_cfg = tmp_cfg_dir / safe_name
    import yaml

    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out_dir = Path(job.expected_output).parent
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--config",
        str(tmp_cfg),
        "--noise",
        str(job.noise),
        "--seed",
        str(job.seed),
        "--out-dir",
        str(out_dir),
        "--splits-dir",
        str(splits_dir),
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        return job, proc.returncode, time.perf_counter() - t0, (proc.stderr or proc.stdout)[-800:]
    finally:
        tmp_cfg.unlink(missing_ok=True)


def execute_job_pool(
    stage_name: str,
    jobs: list[JobSpec],
    n_workers: int,
    gpu_name: str,
    tuning_root: Path,
    results_root: Path,
    splits_dir: Path,
) -> dict[str, Any]:
    """Run LPT-ordered jobs across worker pool with live ETA and automatic serial OOM retry."""
    pending, skipped = filter_pending_jobs(jobs)
    total = len(jobs)
    print(
        f"\n=== STAGE [{stage_name}] total={total} skipped={skipped} pending={len(pending)} "
        f"workers={n_workers} GPU={gpu_name} ===",
        flush=True,
    )
    if not pending:
        print(f"[{stage_name}] All {total} jobs already completed and validated.", flush=True)
        return {"stage": stage_name, "total": total, "skipped": skipped, "ran": 0, "failed": []}

    t_stage = time.perf_counter()
    done = skipped
    ran_count = 0
    oom_jobs: list[JobSpec] = []
    failed_jobs: list[tuple[str, str]] = []

    def report_progress(job: JobSpec, dt: float, status: str) -> None:
        nonlocal done, ran_count
        elapsed = time.perf_counter() - t_stage
        eta_str = "calc..."
        if ran_count > 0:
            rem = total - done
            rate = elapsed / ran_count
            eta_min = (rem * rate) / 60.0
            eta_str = f"{eta_min:.1f}m"
        print(
            f"[{stage_name}] [{done}/{total}] {status:6s} {job.job_id} "
            f"({dt:.1f}s) | elapsed={elapsed/60:.1f}m ETA={eta_str} | GPU={gpu_name}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {
            pool.submit(_run_single_worker_job, job, tuning_root, results_root, splits_dir): job
            for job in pending
        }
        for fut in as_completed(futs):
            job, rc, dt, tail = fut.result()
            if rc == 0 and is_valid_json_file(job.expected_output):
                done += 1
                ran_count += 1
                report_progress(job, dt, "OK")
            elif "out of memory" in tail.lower() or "cuda error" in tail.lower():
                oom_jobs.append(job)
                print(f"[{stage_name}] [OOM -> queued serial retry] {job.job_id}", flush=True)
            else:
                failed_jobs.append((job.job_id, tail))
                print(f"[{stage_name}] [ERROR rc={rc}] {job.job_id}\n{tail}", flush=True)

    # Serial OOM retry queue (1 worker at a time, clean GPU memory)
    if oom_jobs:
        print(f"\n[{stage_name}] Retrying {len(oom_jobs)} OOM job(s) serially...", flush=True)
        for job in oom_jobs:
            _, rc, dt, tail = _run_single_worker_job(job, tuning_root, results_root, splits_dir)
            if rc == 0 and is_valid_json_file(job.expected_output):
                done += 1
                ran_count += 1
                report_progress(job, dt, "RETRY")
            else:
                failed_jobs.append((job.job_id, tail))
                print(f"[{stage_name}] [RETRY FAILED rc={rc}] {job.job_id}\n{tail}", flush=True)

    summary = {
        "stage": stage_name,
        "total": total,
        "skipped": skipped,
        "ran": ran_count,
        "oom_retried": len(oom_jobs),
        "failed": [j for j, _ in failed_jobs],
        "wall_sec": round(time.perf_counter() - t_stage, 2),
    }
    if failed_jobs:
        raise RuntimeError(f"Stage '{stage_name}' had {len(failed_jobs)} failed job(s): {summary['failed']}")
    return summary


def run_pilot_stage(
    results_dir: Path,
    splits_dir: Path,
    n_workers: int,
    dev_info: dict[str, Any],
) -> None:
    """Validation-only converged pilot on SST-2 (sym_0.2, seed=42, fft_ce vs lora_ce) + live ETA."""
    precache_huggingface_assets(["roberta-base"])
    pilot_dir = results_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    pilot_results: dict[str, dict[str, Any]] = {}
    for cp in ("configs/sst2_fft_ce.yaml", "configs/sst2_lora_ce.yaml"):
        cfg = load_yaml(cp)
        exp_id = cfg["experiment_id"]
        print(f"\n[PILOT] Running {exp_id} (SST-2, sym_0.2, seed=42, allow_test=False)...", flush=True)
        res = run_training(
            cfg,
            noise_name="sym_0.2",
            seed=42,
            allow_test=False,  # STRICT ZERO TEST LEAKAGE
            out_dir=pilot_dir / exp_id,
            splits_dir=splits_dir,
            save_logits=False,
            include_val_pilot_eval=True,
        )
        pilot_results[exp_id] = res

    # Print crisp diagnostic table
    print("\n" + "=" * 96)
    print(f"PHASE 3 PILOT DIAGNOSTIC (SST-2, sym_0.2, seed=42, VALIDATION-ONLY — ZERO TEST ACCESS)")
    print(f"GPU: {dev_info['gpu_name']} ({dev_info['total_vram_gb']} GB VRAM) | Auto workers: {n_workers}")
    print("=" * 96)
    for exp_id, res in pilot_results.items():
        mem = res["memorization"]
        vc = res["val_pilot_calibration"]
        diag = vc["diagnostics"]
        print(
            f"\n>>> {exp_id} | runtime={res['runtime_sec']}s | peak_vram={res['peak_vram_gb']} GB | "
            f"train_clean_acc={mem['train_clean_acc']*100:.2f}% | val_noisy_acc={res['best_val_noisy_acc']*100:.2f}% | "
            f"mem_rate={mem['noise_memorization_rate']*100:.2f}% | "
            f"eta_hat={diag['eta_hat_anchor']:.3f} (true=0.200, |err|={diag['abs_eta_error_anchor']:.3f})"
        )
        print(f"  {'Calibrator':18s} {'Acc%':>7s} {'ECE%':>7s} {'AECE%':>7s} {'NLL':>7s} {'Brier':>7s} {'SignedGap%':>11s}")
        for cname in ("uncal", "vanilla_ts", "joint_trans_ts", "direct_inv_sym", "direct_inv_full", "nic_sym", "nic_full", "oracle_t"):
            m = vc["methods"][cname]
            print(
                f"  {cname:18s} {m['accuracy']*100:7.2f} {m['ece_15']*100:7.2f} "
                f"{m['adaptive_ece_15']*100:7.2f} {m['nll']:7.4f} {m['brier']:7.4f} "
                f"{m['signed_gap']*100:+11.2f}"
            )

    # Measured ETA projection for full_run on this exact GPU + worker count
    sst_sec = 0.5 * (pilot_results["sst2_fft_ce"]["runtime_sec"] + pilot_results["sst2_lora_ce"]["runtime_sec"])
    ag_sec = sst_sec * 2.55  # ratio from measured 20k/6.9k throughput
    # Total run equivalents in full_run:
    #   tune: 108 sst2 + 72 agnews; train: 190 sst2 + 190 agnews; rq3: 20 sst2 + 20 agnews + 54 deberta (~0.8*sst2)
    total_serial_sec = (108 + 190 + 20 + 54 * 0.8) * sst_sec + (72 + 190 + 20) * ag_sec
    eff_parallel = max(1.0, n_workers * 0.82)  # account for ~18% multi-process GPU/CPU scheduling overhead
    proj_wall_min = (total_serial_sec / eff_parallel) / 60.0
    proj_gpu_hours = total_serial_sec / 3600.0
    eta_report = {
        "gpu_name": dev_info["gpu_name"],
        "vram_gb": dev_info["total_vram_gb"],
        "workers": n_workers,
        "measured_sst2_4ep_sec": round(sst_sec, 2),
        "projected_agnews_4ep_sec": round(ag_sec, 2),
        "projected_full_run_serial_gpu_hours": round(proj_gpu_hours, 2),
        "projected_full_run_wall_minutes": round(proj_wall_min, 1),
        "projected_full_run_wall_hours": round(proj_wall_min / 60.0, 2),
    }
    save_json(eta_report, pilot_dir / "pilot_eta_projection.json")
    print("\n" + "-" * 96)
    print(
        f"MEASURED FULL_RUN PROJECTION ON THIS GPU ({n_workers} workers): "
        f"~{eta_report['projected_full_run_wall_minutes']:.0f} min "
        f"(~{eta_report['projected_full_run_wall_hours']:.2f} h wall-clock; "
        f"~{eta_report['projected_full_run_serial_gpu_hours']:.1f} serial GPU-h)"
    )
    print("-" * 96 + "\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="G4-optimized single-tab Phase 3 runner.")
    ap.add_argument(
        "--stage",
        required=True,
        choices=["pilot", "tune", "train", "rq3", "rq3_deberta_fp32", "rq3_bert_backbone", "full_run"],
    )
    ap.add_argument("--local-workers", default="auto", help="'auto' or integer concurrency")
    ap.add_argument("--results-dir", default="results", help="Persistent results root (e.g. Google Drive)")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--skip-precache", action="store_true")
    args = ap.parse_args()

    n_workers, dev_info = resolve_workers(args.local_workers)
    gpu_name = str(dev_info.get("gpu_name") or "CPU")
    results_dir = Path(args.results_dir)
    tuning_root = results_dir / "tuning"
    final_root = results_dir / "final"
    splits_dir = Path(args.splits_dir)
    tuning_root.mkdir(parents=True, exist_ok=True)
    final_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[INIT] stage={args.stage} | GPU={gpu_name} ({dev_info['total_vram_gb']} GB VRAM) | "
        f"CPUs={dev_info['cpu_count']} | workers={n_workers} | results_dir={results_dir}",
        flush=True,
    )

    if args.stage == "pilot":
        run_pilot_stage(results_dir, splits_dir, n_workers, dev_info)
        return

    if not args.skip_precache:
        datasets_to_cache: list[str] | None = None
        if args.stage == "rq3_bert_backbone":
            models = ["bert-base-uncased"]
            datasets_to_cache = ["SetFit/sst2", "stanfordnlp/imdb"]
        elif args.stage == "rq3_deberta_fp32":
            models = ["microsoft/deberta-v3-small"]
            datasets_to_cache = ["SetFit/sst2", "stanfordnlp/imdb"]
        elif args.stage in ("rq3", "full_run"):
            models = ["roberta-base", "bert-base-uncased"]
        else:
            models = ["roberta-base"]
        precache_huggingface_assets(models, datasets=datasets_to_cache)

    summaries = []
    if args.stage == "rq3_bert_backbone":
        summaries.append(
            execute_job_pool(
                "rq3_tune_bert",
                build_tune_jobs(tuning_root, BERT_CONFIGS),
                min(n_workers, len(BERT_CONFIGS)),
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )
        summaries.append(
            execute_job_pool(
                "rq3_bert_backbone",
                build_bert_jobs(final_root, args.seeds),
                n_workers,
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )
        save_json(
            {"stage": args.stage, "device_info": dev_info, "workers": n_workers, "summaries": summaries},
            results_dir / f"phase3_{args.stage}_manifest.json",
        )
        print(f"\n[COMPLETE] Stage '{args.stage}' finished cleanly.", flush=True)
        return
    if args.stage == "rq3_deberta_fp32":
        purged = purge_stale_deberta_bf16_outputs(tuning_root, final_root)
        print(
            f"[DEBERTA FP32 CLEANUP] Purged stale bf16/NaN DeBERTa files "
            f"(tune={purged['purged_tune']}, final={purged['purged_final']}); all RoBERTa runs untouched.",
            flush=True,
        )
        summaries.append(
            execute_job_pool(
                "rq3_tune_deberta_fp32",
                build_tune_jobs(tuning_root, DEBERTA_CONFIGS),
                min(n_workers, len(DEBERTA_CONFIGS)),
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )
        summaries.append(
            execute_job_pool(
                "rq3_deberta_fp32",
                build_deberta_jobs(final_root, args.seeds),
                n_workers,
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )
        save_json(
            {"stage": args.stage, "device_info": dev_info, "workers": n_workers, "purged": purged, "summaries": summaries},
            results_dir / f"phase3_{args.stage}_manifest.json",
        )
        print(f"\n[COMPLETE] Stage '{args.stage}' finished cleanly.", flush=True)
        return

    if args.stage in ("tune", "full_run"):
        summaries.append(
            execute_job_pool(
                "tune",
                build_tune_jobs(tuning_root, MAIN_CONFIGS),
                n_workers,
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )

    if args.stage in ("train", "full_run"):
        summaries.append(
            execute_job_pool(
                "train",
                build_train_jobs(final_root, args.seeds),
                n_workers,
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )

    if args.stage in ("rq3", "full_run"):
        # Tune the 3 secondary-backbone (BERT-base-uncased) configs first (validation-only, 12 trials each)
        summaries.append(
            execute_job_pool(
                "rq3_tune_bert",
                build_tune_jobs(tuning_root, BERT_CONFIGS),
                min(n_workers, len(BERT_CONFIGS)),
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )
        summaries.append(
            execute_job_pool(
                "rq3",
                build_rq3_jobs(final_root, args.seeds),
                n_workers,
                gpu_name,
                tuning_root,
                final_root,
                splits_dir,
            )
        )

    save_json(
        {"stage": args.stage, "device_info": dev_info, "workers": n_workers, "summaries": summaries},
        results_dir / f"phase3_{args.stage}_manifest.json",
    )
    print(f"\n[COMPLETE] Stage '{args.stage}' finished cleanly.", flush=True)


if __name__ == "__main__":
    main()
