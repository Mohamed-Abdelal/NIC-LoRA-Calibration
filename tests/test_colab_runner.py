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
    BERT_CONFIGS,
    DEBERTA_CONFIGS,
    JobSpec,
    build_bert_jobs,
    build_deberta_jobs,
    build_rq3_jobs,
    build_train_jobs,
    build_tune_jobs,
    filter_pending_jobs,
    purge_stale_deberta_bf16_outputs,
    select_local_workers,
    sort_jobs_lpt,
)
from src.data import DEFAULT_SEEDS
from src.methods import compute_training_loss
from src.models import build_classifier
from src.utils import is_valid_json_file, save_json, select_amp_dtype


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
    # 8 rank-sweep configs * 5 seeds + 3 BERT configs * 3 noises * 5 seeds = 85
    assert len(rq3_jobs) == 85
    assert len(build_bert_jobs(tmp_path / "final", DEFAULT_SEEDS)) == 45
    assert len(BERT_CONFIGS) == 3
    bert_tune_jobs = build_tune_jobs(tmp_path / "tuning", BERT_CONFIGS)
    assert len(bert_tune_jobs) == 3
    assert all(j.n_trials == 12 for j in bert_tune_jobs)
    assert len(build_deberta_jobs(tmp_path / "final", DEFAULT_SEEDS)) == 45
    assert len(DEBERTA_CONFIGS) == 3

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


def test_deberta_forces_fp32_and_selective_cleanup(tmp_path):
    # DeBERTa-v3 must ALWAYS resolve to fp32 (None), even when prefer_amp=True
    assert select_amp_dtype(prefer_amp=True, model_name="microsoft/deberta-v3-small") is None
    assert select_amp_dtype(prefer_amp=True, model_name="Microsoft/DeBERTa-v3-base") is None

    # Selective purge must remove old bf16/NaN DeBERTa files, keep clean fp32 DeBERTa & all RoBERTa files
    tuning_root = tmp_path / "tuning"
    final_root = tmp_path / "final"

    rob_tune = tuning_root / "sst2" / "sst2_lora_ce" / "best_hparams.json"
    deb_old_tune = tuning_root / "sst2" / "sst2_deberta_lora_ce" / "best_hparams.json"
    deb_fp32_tune = tuning_root / "sst2" / "sst2_deberta_lora_ls" / "best_hparams.json"

    rob_final = final_root / "sst2_lora_ce" / "sym_0.2" / "seed_42" / "metrics.json"
    deb_nan_final = final_root / "sst2_deberta_fft_ce" / "sym_0.2" / "seed_42" / "metrics.json"
    deb_fp32_final = final_root / "sst2_deberta_lora_ls" / "sym_0.2" / "seed_42" / "metrics.json"

    save_json({"experiment_id": "sst2_lora_ce", "best_val_noisy_acc": 0.78}, rob_tune)
    save_json({"experiment_id": "sst2_deberta_lora_ce", "best_val_noisy_acc": 0.486}, deb_old_tune)
    save_json({"experiment_id": "sst2_deberta_lora_ls", "amp_dtype": "fp32", "best_val_noisy_acc": 0.77}, deb_fp32_tune)

    save_json({"experiment_id": "sst2_lora_ce", "amp_dtype": "torch.bfloat16", "runtime_sec": 12.0}, rob_final)
    save_json({"experiment_id": "sst2_deberta_fft_ce", "amp_dtype": "torch.bfloat16", "loss": float("nan")}, deb_nan_final)
    save_json({"experiment_id": "sst2_deberta_lora_ls", "amp_dtype": "fp32", "runtime_sec": 15.0}, deb_fp32_final)

    res = purge_stale_deberta_bf16_outputs(tuning_root, final_root)
    assert res == {"purged_tune": 1, "purged_final": 1}
    assert rob_tune.exists() and rob_final.exists()
    assert deb_fp32_tune.exists() and deb_fp32_final.exists()
    assert not deb_old_tune.exists() and not deb_nan_final.exists()


def test_colab_notebook_valid_json_and_required_cells():
    nb_path = Path("notebooks/run_colab.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5

    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for token in (
        'STAGE = "rq3_bert_backbone"',
        'LOCAL_WORKERS = "auto"',
        'DRIVE_ROOT = "/content/drive/MyDrive/NIC_LoRA_Project"',
        "AUTO_UNASSIGN = None",
        "t0 = time.time()",
        "torch.bfloat16",
        "requirements-colab.txt",
        "scripts/run_phase3.py",
        "runtime.unassign()",
        "results_export.zip",
    ):
        assert token in all_src, f"Missing expected notebook snippet: {token}"


def test_bert_padded_batch_finite_loss_and_grads():
    """Guard against masked-softmax NaN bugs: real 2-example variable-length padded batch on bert-base-uncased."""
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    # Deliberately stark length difference so example 0 has heavy zero-padding in attention_mask
    texts = [
        "great movie",
        "a remarkably thoughtful, nuanced drama with standout performances across the entire cast",
    ]
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=32,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    labels = torch.tensor([1, 0], dtype=torch.long)

    # Confirm actual zero padding exists in the batch (triggers pad-mask attention code paths)
    assert (attention_mask[0] == 0).sum().item() >= 15
    assert (attention_mask[1] == 1).sum().item() > (attention_mask[0] == 1).sum().item()

    for adapter_mode, loss_name, ls_eps in [
        ("full_ft", "ce", 0.0),
        ("lora", "ce", 0.0),
        ("lora", "ls", 0.1),
    ]:
        model, stats = build_classifier(
            model_name="bert-base-uncased",
            num_classes=2,
            adapter_mode=adapter_mode,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.05,
        )
        model.train()
        model.zero_grad()

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        assert logits.shape == (2, 2)
        assert torch.isfinite(logits).all().item(), f"Non-finite logits for BERT {adapter_mode}/{loss_name}"
        assert not torch.isnan(logits).any().item()

        loss = compute_training_loss(logits, labels, loss_name=loss_name, label_smoothing=ls_eps)
        assert torch.isfinite(loss).item() and loss.item() > 0.0, f"Non-finite loss for BERT {adapter_mode}/{loss_name}"

        loss.backward()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable_params) > 0 and stats["trainable_params"] > 0
        grads = [p.grad for p in trainable_params if p.grad is not None]
        assert len(grads) > 0, f"No gradients populated for BERT {adapter_mode}/{loss_name}"
        for g in grads:
            assert torch.isfinite(g).all().item(), f"Non-finite gradient for BERT {adapter_mode}/{loss_name}"
        assert any(g.abs().sum().item() > 0.0 for g in grads), f"All-zero gradients for BERT {adapter_mode}/{loss_name}"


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
