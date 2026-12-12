r"""CPU-only verification tests for the G4 Colab parallel runner, LPT scheduler, atomic I/O, notebook & bundle.

Run with: $env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m pytest -v
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.pack_colab_bundle import pack_bundle
from scripts.run_phase3 import (
    JobSpec,
    build_rq3_jobs,
    build_train_jobs,
    build_tune_jobs,
    filter_pending_jobs,
    select_local_workers,
    sort_jobs_lpt,
)
from src.data import DEFAULT_SEEDS
from src.utils import is_valid_json_file, save_json


def test_select_local_workers_tiers():
    # G4 (RTX PRO 6000 Blackwell, 96 GB VRAM, 48 vCPUs) -> 6 workers
    assert select_local_workers(96.0, 48) == 6
    assert select_local_workers(90.0, 24) == 6
    # >=90 GB VRAM but fewer than 24 vCPUs -> falls back to 4
    assert select_local_workers(96.0, 16) == 4
    # A100 80 GB -> 4 workers
    assert select_local_workers(80.0, 12) == 4
    # A100 40 GB -> 3 workers
    assert select_local_workers(40.0, 12) == 3
    # L4 24 GB -> 2 workers
    assert select_local_workers(24.0, 8) == 2
    # T4 / <20 GB VRAM / CPU -> 1 worker
    assert select_local_workers(15.0, 2) == 1
    assert select_local_workers(0.0, 16) == 1


def test_lpt_job_ordering_and_symmetric_matrix_counts(tmp_path):
    tune_jobs = build_tune_jobs(tmp_path / "tuning")
    train_jobs = build_train_jobs(tmp_path / "final", DEFAULT_SEEDS)
    rq3_jobs = build_rq3_jobs(tmp_path / "final", DEFAULT_SEEDS)

    # Exact symmetric matrix counts
    assert len(tune_jobs) == 18  # 9 SST-2 + 9 AG News
    assert sum(j.n_trials for j in tune_jobs if j.dataset == "sst2") == 9 * 12
    assert sum(j.n_trials for j in tune_jobs if j.dataset == "ag_news") == 9 * 8
    # (9 methods * 4 core noises + 2 CE methods * 1 sym_0.1) * 2 datasets * 5 seeds = 380
    assert len(train_jobs) == 380
    # 8 rank-sweep configs * 5 seeds + 2 DeBERTa configs * 3 noises * 5 seeds = 70
    assert len(rq3_jobs) == 70

    # Verify strict LPT (non-increasing estimated_cost) on all queues
    for queue in (tune_jobs, train_jobs, rq3_jobs):
        costs = [j.estimated_cost for j in queue]
        assert costs == sorted(costs, reverse=True)

    # First train jobs must be AG News Full FT (heaviest), last must be SST-2 LoRA (lightest)
    assert train_jobs[0].dataset == "ag_news" and train_jobs[0].adapter_mode == "full_ft"
    assert train_jobs[-1].dataset == "sst2" and train_jobs[-1].adapter_mode == "lora"

    # Synthetic LPT tie-break check
    synthetic = [
        JobSpec("b", "train", "c", "sst2", "lora", 1.0, "x"),
        JobSpec("a", "train", "c", "ag_news", "full_ft", 3.0, "y"),
        JobSpec("c", "train", "c", "ag_news", "lora", 2.2, "z"),
    ]
    ordered = sort_jobs_lpt(synthetic)
    assert [j.job_id for j in ordered] == ["a", "c", "b"]


def test_atomic_json_write_and_resume_skip_recovery(tmp_path):
    ok_path = tmp_path / "ok" / "metrics.json"
    corrupt_path = tmp_path / "corrupt" / "metrics.json"
    missing_path = tmp_path / "missing" / "metrics.json"

    save_json({"status": "done", "ece": 0.03}, ok_path)
    assert is_valid_json_file(ok_path)
    # Atomic write must not leave behind .tmp files
    assert list(ok_path.parent.glob("*.tmp")) == []

    # Simulate mid-write disconnect leaving truncated JSON
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text('{"status": "partial", "ece": ', encoding="utf-8")
    assert not is_valid_json_file(corrupt_path)
    assert not is_valid_json_file(missing_path)

    jobs = [
        JobSpec("j_ok", "train", "c", "sst2", "lora", 1.0, str(ok_path)),
        JobSpec("j_corrupt", "train", "c", "sst2", "lora", 1.0, str(corrupt_path)),
        JobSpec("j_missing", "train", "c", "sst2", "lora", 1.0, str(missing_path)),
    ]
    pending, skipped = filter_pending_jobs(jobs)
    assert skipped == 1
    assert [j.job_id for j in pending] == ["j_corrupt", "j_missing"]


def test_colab_notebook_valid_json_and_required_cells():
    nb_path = Path("notebooks/run_colab.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5

    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for token in (
        'STAGE = "pilot"',
        'LOCAL_WORKERS = "auto"',
        'DRIVE_ROOT = "/content/drive/MyDrive/NIC_LoRA_Project"',
        "AUTO_UNASSIGN = None",
        "torch.bfloat16",
        "requirements-colab.txt",
        "scripts/run_phase3.py",
        "runtime.unassign()",
        "results_export.zip",
    ):
        assert token in all_src, f"Missing expected notebook snippet: {token}"


def test_pack_colab_bundle_clean_and_lightweight(tmp_path):
    zip_out = tmp_path / "colab_bundle.zip"
    info = pack_bundle(zip_out)
    assert zip_out.exists()
    assert info["zip_mb"] < 5.0
    assert info["n_files"] >= 40

    with zipfile.ZipFile(zip_out, "r") as zf:
        names = zf.namelist()
    assert "requirements-colab.txt" in names
    assert "src/train.py" in names
    assert "scripts/run_phase3.py" in names
    assert "data/splits/dataset_manifest.json" in names
    assert not any(".venv" in n or n.endswith(".pdf") or n.endswith(".pyc") for n in names)
