r"""Automated verification suite (Phase 2) covering leakage, exact math, determinism, and artifacts.

Run with: .\.venv\Scripts\python.exe -m pytest -v
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.calibration import (
    compute_calibration_metrics,
    direct_invert_probabilities,
    estimate_transition_matrix,
    evaluate_all_calibrators,
    fit_forward_temperature,
    fit_joint_transitional_ts,
    paired_significance_test,
    softmax_np,
    symmetric_transition,
)
from src.data import (
    build_transition_matrix,
    inject_label_noise,
    load_frozen_splits,
    load_ood_imdb_test,
    normalize_text,
)
from src.methods import compute_training_loss, effective_rank_ls_eps
from src.train import run_training
from src.tune import tune_method


# ---------------------------------------------------------------------------
# 1. Zero train/val/test text overlap & zero test-set access during tuning
# ---------------------------------------------------------------------------
def test_zero_text_overlap_across_all_frozen_splits():
    manifest_path = Path("data/splits/dataset_manifest.json")
    assert manifest_path.exists(), "Run `python -m src.data` first to freeze splits."

    sst_all_norm: set[str] = set()
    for ds_name in ("sst2", "ag_news"):
        sp = load_frozen_splits(ds_name, noise_name="sym_0.2", seed=42, allow_test=True)
        assert sp.test_texts is not None and sp.test_clean is not None

        tr_norm = {normalize_text(t) for t in sp.train_texts}
        va_norm = {normalize_text(t) for t in sp.val_texts}
        te_norm = {normalize_text(t) for t in sp.test_texts}

        assert len(tr_norm & va_norm) == 0, f"{ds_name}: train/val text overlap detected!"
        assert len(tr_norm & te_norm) == 0, f"{ds_name}: train/test text overlap detected!"
        assert len(va_norm & te_norm) == 0, f"{ds_name}: val/test text overlap detected!"

        # Test labels must never be corrupted (check clean split matches sym_0.2 split test labels)
        sp_clean = load_frozen_splits(ds_name, noise_name="clean", seed=42, allow_test=True)
        assert np.array_equal(sp.test_clean, sp_clean.test_clean)

        if ds_name == "sst2":
            sst_all_norm = tr_norm | va_norm | te_norm

    imdb_texts, imdb_labels = load_ood_imdb_test(allow_test=True)
    imdb_norm = {normalize_text(t) for t in imdb_texts}
    assert len(imdb_norm & sst_all_norm) == 0, "IMDb OOD test overlaps SST-2!"
    assert len(imdb_labels) == 2000


def test_zero_test_access_during_tuning(monkeypatch, tmp_path):
    # Direct API guardrails
    sp = load_frozen_splits("sst2", noise_name="sym_0.2", seed=42, allow_test=False)
    assert sp.test_texts is None and sp.test_clean is None
    with pytest.raises(RuntimeError):
        load_ood_imdb_test(allow_test=False)

    # Verify tune_method ALWAYS passes allow_test=False to run_training
    seen_allow_test: list[bool] = []

    def fake_run_training(cfg, noise_name=None, seed=42, allow_test=True, **kwargs):
        seen_allow_test.append(bool(allow_test))
        assert allow_test is False, "Tuning attempted to access test split!"
        return {"best_val_noisy_acc": 0.75, "best_epoch": 2, "runtime_sec": 0.1, "peak_vram_gb": 0.0}

    monkeypatch.setattr("src.tune.run_training", fake_run_training)
    cfg = {
        "experiment_id": "unit_test_lora",
        "dataset": "sst2",
        "model_name": "distilbert-base-uncased",
        "adapter_mode": "lora",
        "loss_name": "ce",
    }
    summary = tune_method(cfg, n_trials=4, out_root=tmp_path)
    assert len(seen_allow_test) == 4
    assert all(flag is False for flag in seen_allow_test)
    assert summary["test_set_accessed"] is False


# ---------------------------------------------------------------------------
# 2. Exact metric math: ECE, Adaptive ECE, NLL, Brier, Signed Gap
# ---------------------------------------------------------------------------
def test_exact_calibration_metric_math():
    # Case A: 100% accurate with confidence 0.70 -> under-confident by -0.30
    probs_under = np.array([[0.70, 0.30]] * 100, dtype=np.float64)
    labels = np.zeros(100, dtype=np.int64)
    m = compute_calibration_metrics(probs_under, labels, n_bins=15)
    assert m["accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert m["macro_f1"] == pytest.approx(1.0, abs=1e-12)
    assert m["ece_15"] == pytest.approx(0.30, abs=1e-12)
    assert m["adaptive_ece_15"] == pytest.approx(0.30, abs=1e-12)
    assert m["signed_gap"] == pytest.approx(-0.30, abs=1e-12)
    assert m["nll"] == pytest.approx(-np.log(0.70), abs=1e-10)
    # Multi-class Brier: (0.7 - 1)^2 + (0.3 - 0)^2 = 0.09 + 0.09 = 0.18
    assert m["brier"] == pytest.approx(0.18, abs=1e-12)

    # Case B: 50% accurate with confidence 0.90 -> over-confident by +0.40
    probs_over = np.array([[0.90, 0.10]] * 100, dtype=np.float64)
    labels_half = np.array([0] * 50 + [1] * 50, dtype=np.int64)
    m2 = compute_calibration_metrics(probs_over, labels_half, n_bins=15)
    assert m2["accuracy"] == pytest.approx(0.50, abs=1e-12)
    assert m2["ece_15"] == pytest.approx(0.40, abs=1e-12)
    assert m2["signed_gap"] == pytest.approx(+0.40, abs=1e-12)
    expected_nll = 0.5 * (-np.log(0.90)) + 0.5 * (-np.log(0.10))
    assert m2["nll"] == pytest.approx(expected_nll, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. Anchor-point T_hat, direct T^-1 inversion, forward-corrected NLL, & losses
# ---------------------------------------------------------------------------
def test_anchor_estimation_inversion_and_nic_recovery():
    rng = np.random.default_rng(123)
    K, N = 4, 4000
    eta_true = 0.25
    T_true = build_transition_matrix(K, "symmetric", eta_true)

    # Generate clean probabilities including high-confidence anchor points for every class
    y_clean = rng.integers(0, K, size=N)
    clean_logits = np.zeros((N, K), dtype=np.float64)
    for i in range(N):
        # Mix of sharp anchor examples and moderately uncertain examples
        strength = 7.0 if (i % 5 == 0) else rng.uniform(1.5, 4.0)
        clean_logits[i, y_clean[i]] = strength
    p_clean = softmax_np(clean_logits)

    # Non-memorising model converges to noisy posterior q(x) = p_clean(x) @ T_true
    q_noisy = p_clean @ T_true
    z_noisy = np.log(np.clip(q_noisy, 1e-12, 1.0))
    y_noisy = inject_label_noise(y_clean, T_true, seed=999)

    # Proposition 2: non-memorising model must be under-confident on clean labels!
    raw_m = compute_calibration_metrics(q_noisy, y_clean)
    assert raw_m["signed_gap"] < -0.15

    # Anchor estimator recovers eta_true accurately without any clean labels
    T_hat, eta_hat, T_raw = estimate_transition_matrix(q_noisy, quantile=0.95, symmetric=True)
    assert abs(eta_hat - eta_true) < 0.02
    assert np.allclose(T_hat.sum(axis=1), 1.0)
    assert np.allclose(T_raw.sum(axis=1), 1.0)

    # Direct inversion baseline outputs valid simplex probabilities and recovers p_clean exactly for true T
    p_inv_exact = direct_invert_probabilities(q_noisy, T_true)
    assert np.all(p_inv_exact > 0.0)
    assert np.allclose(p_inv_exact.sum(axis=1), 1.0)
    assert np.allclose(p_inv_exact, p_clean, atol=1e-4)

    # NIC-LoRA forward-corrected NLL optimization finds tau* < 1 and slashes ECE vs vanilla TS
    eval_out = evaluate_all_calibrators(
        val_logits=z_noisy[:2000],
        val_noisy_labels=y_noisy[:2000],
        test_logits=z_noisy[2000:],
        test_clean_labels=y_clean[2000:],
        true_T=T_true,
    )
    assert eval_out["diagnostics"]["tau_nic_sym"] < 0.8
    assert eval_out["methods"]["nic_sym"]["ece_15"] < eval_out["methods"]["vanilla_ts"]["ece_15"] * 0.5
    # NIC preserves Top-1 accuracy identically
    assert eval_out["methods"]["nic_sym"]["accuracy"] == pytest.approx(
        eval_out["methods"]["uncal"]["accuracy"], abs=1e-12
    )
    for required_key in ("uncal", "vanilla_ts", "joint_trans_ts", "direct_inv_sym", "direct_inv_full", "nic_sym", "nic_full", "oracle_t"):
        assert required_key in eval_out["methods"]

    # Joint transitional TS also runs cleanly
    tau_j, eta_j = fit_joint_transitional_ts(z_noisy[:2000], y_noisy[:2000])
    assert 0.05 <= tau_j <= 10.0
    assert 0.0 <= eta_j < (K - 1) / K


def test_training_losses_and_significance_math():
    import torch

    logits = torch.tensor([[2.0, -1.0, 0.5], [-0.5, 1.5, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)
    T = torch.tensor(symmetric_transition(3, 0.2), dtype=torch.float32)

    for lname in ("ce", "ls", "rank_ls", "gce", "forward"):
        val = compute_training_loss(
            logits, targets, loss_name=lname, label_smoothing=0.1, gce_q=0.7, transition_matrix=T, lora_r=8
        )
        assert torch.isfinite(val) and float(val) > 0.0

    assert effective_rank_ls_eps(0.1, lora_r=1) < effective_rank_ls_eps(0.1, lora_r=16) < effective_rank_ls_eps(0.1, lora_r=None)

    sig = paired_significance_test([0.02, 0.03, 0.025, 0.022, 0.028], [0.10, 0.12, 0.11, 0.105, 0.115])
    assert sig["mean_diff"] < -0.05
    assert sig["t_pvalue"] < 0.01 and sig["boot_pvalue"] < 0.01


# ---------------------------------------------------------------------------
# 4. Seed determinism + End-to-end dry run of tables, figures, error analysis
# ---------------------------------------------------------------------------
def test_seed_determinism_and_artifact_scripts_dry_run(tmp_path):
    cfg = {
        "experiment_id": "dry_sst2_lora_ce",
        "dataset": "sst2",
        "model_name": "distilbert-base-uncased",
        "adapter_mode": "lora",
        "lora_r": 4,
        "lora_alpha": 8,
        "loss_name": "ce",
        "lr": 3e-4,
        "batch_size": 32,
        "eval_batch_size": 32,
        "epochs": 1,
        "max_length": 32,
        "max_train": 32,
        "max_val": 16,
        "max_test": 16,
        "bf16": False,  # fp32 for strict determinism check
        "num_workers": 0,
    }
    dir_a = tmp_path / "run_a" / "dry_sst2_lora_ce" / "sym_0.2" / "seed_42"
    dir_b = tmp_path / "run_b" / "dry_sst2_lora_ce" / "sym_0.2" / "seed_42"
    res_a = run_training(cfg, noise_name="sym_0.2", seed=42, allow_test=True, out_dir=dir_a)
    res_b = run_training(cfg, noise_name="sym_0.2", seed=42, allow_test=True, out_dir=dir_b)

    arr_a = np.load(dir_a / "logits.npz")
    arr_b = np.load(dir_b / "logits.npz")
    assert np.allclose(arr_a["val_logits"], arr_b["val_logits"], atol=1e-4)
    assert np.allclose(arr_a["test_logits"], arr_b["test_logits"], atol=1e-4)
    assert res_a["test_calibration"]["methods"]["nic_sym"]["ece_15"] == pytest.approx(
        res_b["test_calibration"]["methods"]["nic_sym"]["ece_15"], abs=1e-4
    )

    # Dry run make_tables.py, make_figures.py, error_analysis.py on real smoke output dir_a
    tab_dir = tmp_path / "tables"
    fig_dir = tmp_path / "figures"
    err_out = tmp_path / "error_analysis.json"

    py = sys.executable
    subprocess.run(
        [py, "scripts/make_tables.py", "--results-root", str(tmp_path / "run_a"),
         "--tuning-root", str(tmp_path / "no_tuning"), "--out-dir", str(tab_dir)],
        check=True,
    )
    subprocess.run(
        [py, "scripts/make_figures.py", "--results-root", str(tmp_path / "run_a"), "--out-dir", str(fig_dir)],
        check=True,
    )
    subprocess.run(
        [py, "scripts/error_analysis.py", "--run-dir", str(dir_a), "--out", str(err_out)],
        check=True,
    )

    assert (tab_dir / "table1_main_rq1.tex").exists()
    assert (tab_dir / "table_app_compute.tex").exists()
    assert (tab_dir / "compute_summary.json").exists()
    assert "dry\\_sst2\\_lora\\_ce" in (tab_dir / "table1_main_rq1.tex").read_text(encoding="utf-8")
    for fn in ("fig1_reliability_diagrams.pdf", "fig2_rank_sign_flip.pdf", "fig3_noise_sweep_ece.pdf"):
        p = fig_dir / fn
        assert p.exists() and p.read_bytes().startswith(b"%PDF-")
    err_data = json.loads(err_out.read_text(encoding="utf-8"))
    assert err_data["n_test"] == 16 and "confusion_matrix" in err_data
