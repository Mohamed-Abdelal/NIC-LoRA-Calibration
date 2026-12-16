r"""Deep Phase 4A quantitative & qualitative error analysis strictly from saved `results/` logs.

Analyzes:
  1. Direct T^-1 inversion vs NIC (Top-1 prediction flips, Acc delta, ECE, NLL, Brier — esp. AG News asym_0.3).
  2. Anchor estimation error ||T_hat - T_true||_F and |eta_hat - eta| by method, dataset, and noise type.
  3. Honest LoRA vs FFT breakdown (memorization rate, signed confidence gap, accuracy, and NIC gain).
  4. Concrete qualitative failure cases extracted from saved `logits.npz` (AG News asym_0.3, SST-2 asym_0.3,
     and SST-2 -> IMDb OOD shift).

Usage: .\.venv\Scripts\python.exe scripts/phase4_error_analysis.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.calibration import (
    direct_invert_probabilities,
    estimate_transition_matrix,
    fit_forward_temperature,
    softmax_np,
)
from src.data import DATASET_META, load_frozen_splits, load_ood_imdb_test
from src.utils import save_json


def _load_agg() -> dict[str, Any]:
    return json.loads(Path("results/final/aggregated_summary.json").read_text(encoding="utf-8"))


def analyze_direct_inv_vs_nic(agg: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare direct_inv_full & direct_inv_sym against nic_full & nic_sym on Acc, ECE, NLL, Brier."""
    rows = []
    for g in agg["groups"]:
        if "deberta" in g["experiment_id"]:
            continue
        if g["experiment_id"] not in {
            "sst2_fft_ce", "sst2_lora_ce", "sst2_lora_ls", "sst2_lora_rank_ls",
            "agnews_fft_ce", "agnews_lora_ce", "agnews_lora_ls", "agnews_lora_rank_ls",
            "sst2_bert_fft_ce", "sst2_bert_lora_ce", "sst2_bert_lora_ls",
        }:
            continue
        tm = g["test_metrics"]
        acc_nic = tm["nic_full"]["accuracy"]["mean"]
        acc_df = tm["direct_inv_full"]["accuracy"]["mean"]
        acc_ds = tm["direct_inv_sym"]["accuracy"]["mean"]
        rows.append({
            "experiment_id": g["experiment_id"],
            "dataset": g["dataset"],
            "noise_name": g["noise_name"],
            "acc_nic_full_pct": round(acc_nic * 100, 2),
            "acc_direct_inv_sym_pct": round(acc_ds * 100, 2),
            "acc_direct_inv_full_pct": round(acc_df * 100, 2),
            "acc_delta_direct_full_pp": round((acc_df - acc_nic) * 100, 2),
            "ece_nic_sym_pct": round(tm["nic_sym"]["ece_15"]["mean"] * 100, 2),
            "ece_nic_full_pct": round(tm["nic_full"]["ece_15"]["mean"] * 100, 2),
            "ece_direct_inv_full_pct": round(tm["direct_inv_full"]["ece_15"]["mean"] * 100, 2),
            "nll_nic_sym": round(tm["nic_sym"]["nll"]["mean"], 4),
            "nll_nic_full": round(tm["nic_full"]["nll"]["mean"], 4),
            "nll_direct_inv_full": round(tm["direct_inv_full"]["nll"]["mean"], 4),
            "brier_nic_full": round(tm["nic_full"]["brier"]["mean"], 4),
            "brier_direct_inv_full": round(tm["direct_inv_full"]["brier"]["mean"], 4),
        })
    return rows


def analyze_anchor_estimation(agg: dict[str, Any]) -> list[dict[str, Any]]:
    """Quantify anchor T_hat Frobenius error and eta_hat bias across every method/dataset/noise."""
    rows = []
    for g in agg["groups"]:
        if "deberta" in g["experiment_id"] or "_r" in g["experiment_id"] and "rank_ls" not in g["experiment_id"]:
            continue
        diag = g["diagnostics"]
        if not diag:
            continue
        true_eta = {"clean": 0.0, "sym_0.1": 0.1, "sym_0.2": 0.2, "sym_0.3": 0.3, "asym_0.3": 0.3}[g["noise_name"]]
        if g["noise_name"] == "asym_0.3" and g["dataset"] == "sst2":
            # Effective average off-diagonal noise rate on SST-2 asym_0.3: (0.0 + 0.3)/2 = 0.15
            true_eta = 0.15
        eta_hat = diag.get("eta_hat_anchor", {}).get("mean", float("nan"))
        rows.append({
            "experiment_id": g["experiment_id"],
            "dataset": g["dataset"],
            "noise_name": g["noise_name"],
            "true_avg_eta": true_eta,
            "eta_hat_mean": round(eta_hat, 4),
            "eta_bias": round(eta_hat - true_eta, 4),
            "T_frob_sym": round(diag.get("T_frobenius_error_sym", {}).get("mean", float("nan")), 4),
            "T_frob_full": round(diag.get("T_frobenius_error_full", {}).get("mean", float("nan")), 4),
            "ece_nic_sym_pct": round(g["test_metrics"]["nic_sym"]["ece_15"]["mean"] * 100, 2),
            "ece_nic_full_pct": round(g["test_metrics"]["nic_full"]["ece_15"]["mean"] * 100, 2),
            "ece_oracle_t_pct": round(g["test_metrics"]["oracle_t"]["ece_15"]["mean"] * 100, 2),
            "memorization_pct": round(g["memorization_rate"]["mean"] * 100, 2),
        })
    return rows


def analyze_lora_vs_fft(agg: dict[str, Any]) -> list[dict[str, Any]]:
    """Direct side-by-side comparison of FFT vs LoRA on identical (dataset, loss, noise)."""
    by = {(g["experiment_id"], g["noise_name"]): g for g in agg["groups"] if "deberta" not in g["experiment_id"]}
    rows = []
    for ds_tag in ("sst2", "agnews", "sst2_bert"):
        for loss in ("ce", "ls", "gce", "fwd"):
            for noise in ("clean", "sym_0.1", "sym_0.2", "sym_0.3", "asym_0.3"):
                gf = by.get((f"{ds_tag}_fft_{loss}", noise))
                gl = by.get((f"{ds_tag}_lora_{loss}", noise))
                if not gf or not gl:
                    continue
                tf, tl = gf["test_metrics"], gl["test_metrics"]
                rows.append({
                    "dataset": ds_tag,
                    "loss": loss,
                    "noise": noise,
                    "fft_acc": round(tf["uncal"]["accuracy"]["mean"] * 100, 2),
                    "lora_acc": round(tl["uncal"]["accuracy"]["mean"] * 100, 2),
                    "fft_mem_pct": round(gf["memorization_rate"]["mean"] * 100, 2),
                    "lora_mem_pct": round(gl["memorization_rate"]["mean"] * 100, 2),
                    "fft_gap_uncal": round(tf["uncal"]["signed_gap"]["mean"] * 100, 2),
                    "lora_gap_uncal": round(tl["uncal"]["signed_gap"]["mean"] * 100, 2),
                    "fft_ece_ts": round(tf["vanilla_ts"]["ece_15"]["mean"] * 100, 2),
                    "fft_ece_nic_sym": round(tf["nic_sym"]["ece_15"]["mean"] * 100, 2),
                    "fft_nic_gain_vs_ts": round((tf["vanilla_ts"]["ece_15"]["mean"] - tf["nic_sym"]["ece_15"]["mean"]) * 100, 2),
                    "lora_ece_ts": round(tl["vanilla_ts"]["ece_15"]["mean"] * 100, 2),
                    "lora_ece_nic_sym": round(tl["nic_sym"]["ece_15"]["mean"] * 100, 2),
                    "lora_nic_gain_vs_ts": round((tl["vanilla_ts"]["ece_15"]["mean"] - tl["nic_sym"]["ece_15"]["mean"]) * 100, 2),
                })
    return rows


def extract_prediction_flip_and_failures(
    run_dir: Path,
    dataset: str,
    noise: str,
    seed: int,
    ood: bool = False,
    top_k: int = 6,
) -> dict[str, Any]:
    """Extract exact prediction flips (Direct T^-1 vs NIC-Full) + concrete high-confidence failure examples."""
    arrs = np.load(run_dir / "logits.npz")
    val_logits = arrs["val_logits"]
    val_noisy = arrs["val_noisy"]

    if ood:
        texts, clean_y = load_ood_imdb_test(allow_test=True)
        test_logits = arrs["ood_logits"]
        class_names = DATASET_META["imdb"]["class_names"]
    else:
        sp = load_frozen_splits(dataset, noise_name=noise, seed=seed, allow_test=True)
        assert sp.test_texts is not None and sp.test_clean is not None
        texts = sp.test_texts
        clean_y = arrs["test_clean"]
        test_logits = arrs["test_logits"]
        class_names = DATASET_META[dataset]["class_names"]

    T_sym, eta_hat, T_full = estimate_transition_matrix(softmax_np(val_logits), symmetric=True)
    tau_nic_full = fit_forward_temperature(val_logits, val_noisy, transition_matrix=T_full)
    tau_ts = fit_forward_temperature(val_logits, val_noisy, transition_matrix=None)

    p_raw = softmax_np(test_logits)
    p_ts = softmax_np(test_logits / tau_ts)
    p_nic = softmax_np(test_logits / tau_nic_full)
    p_dinv = direct_invert_probabilities(p_raw, T_full)

    pred_nic = p_nic.argmax(axis=1)
    pred_dinv = p_dinv.argmax(axis=1)

    flipped = np.where(pred_nic != pred_dinv)[0]
    helped = int(((pred_dinv[flipped] == clean_y[flipped]) & (pred_nic[flipped] != clean_y[flipped])).sum())
    hurt = int(((pred_nic[flipped] == clean_y[flipped]) & (pred_dinv[flipped] != clean_y[flipped])).sum())

    # High-confidence wrong predictions under NIC-Full
    wrong_idx = np.where(pred_nic != clean_y)[0]
    conf_nic = p_nic.max(axis=1)
    conf_dinv = p_dinv.max(axis=1)
    conf_raw = p_raw.max(axis=1)
    order = wrong_idx[np.argsort(-conf_nic[wrong_idx])][:top_k]

    failures = [
        {
            "index": int(i),
            "text": texts[int(i)].replace("\n", " ")[:240],
            "true_label": class_names[int(clean_y[int(i)])],
            "pred_nic_full": class_names[int(pred_nic[int(i)])],
            "pred_direct_inv_full": class_names[int(pred_dinv[int(i)])],
            "conf_raw": round(float(conf_raw[int(i)]), 4),
            "conf_ts": round(float(p_ts[int(i)].max()), 4),
            "conf_nic_full": round(float(conf_nic[int(i)]), 4),
            "conf_direct_inv_full": round(float(conf_dinv[int(i)]), 4),
        }
        for i in order
    ]

    # Examples where Direct T^-1 flipped the prediction (showing both helped & hurt cases)
    flip_examples = []
    for i in flipped[:top_k]:
        flip_examples.append({
            "index": int(i),
            "text": texts[int(i)].replace("\n", " ")[:200],
            "true_label": class_names[int(clean_y[int(i)])],
            "pred_nic_full": class_names[int(pred_nic[int(i)])],
            "pred_direct_inv_full": class_names[int(pred_dinv[int(i)])],
            "outcome": "helped" if pred_dinv[int(i)] == clean_y[int(i)] else "hurt",
        })

    return {
        "tag": f"{run_dir.parent.parent.name}_{noise}{'_ood_imdb' if ood else ''}_seed{seed}",
        "n_examples": int(len(clean_y)),
        "T_hat_full": np.round(T_full, 4).tolist(),
        "eta_hat_anchor": round(float(eta_hat), 4),
        "tau_vanilla_ts": round(float(tau_ts), 4),
        "tau_nic_full": round(float(tau_nic_full), 4),
        "n_direct_inv_flips": int(len(flipped)),
        "flips_helped": helped,
        "flips_hurt": hurt,
        "net_acc_gain_examples": helped - hurt,
        "confusion_matrix_nic_full": confusion_matrix(clean_y, pred_nic, labels=list(range(len(class_names)))).tolist(),
        "confusion_matrix_direct_inv_full": confusion_matrix(clean_y, pred_dinv, labels=list(range(len(class_names)))).tolist(),
        "top_overconfident_failures": failures,
        "sample_direct_inv_flips": flip_examples,
    }


def main() -> None:
    agg = _load_agg()
    out_dir = Path("results/error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    direct_inv_cmp = analyze_direct_inv_vs_nic(agg)
    anchor_err = analyze_anchor_estimation(agg)
    lora_vs_fft = analyze_lora_vs_fft(agg)

    qualitative = [
        extract_prediction_flip_and_failures(
            Path("results/final/agnews_lora_ce/asym_0.3/seed_42"), "ag_news", "asym_0.3", 42, ood=False
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/agnews_fft_ce/asym_0.3/seed_42"), "ag_news", "asym_0.3", 42, ood=False
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/sst2_lora_ce/asym_0.3/seed_42"), "sst2", "asym_0.3", 42, ood=False
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/sst2_lora_ce/sym_0.2/seed_42"), "sst2", "sym_0.2", 42, ood=True
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/sst2_lora_ce/asym_0.3/seed_42"), "sst2", "asym_0.3", 42, ood=True
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/sst2_bert_lora_ce/asym_0.3/seed_42"), "sst2", "asym_0.3", 42, ood=False
        ),
        extract_prediction_flip_and_failures(
            Path("results/final/sst2_bert_lora_ls/asym_0.3/seed_42"), "sst2", "asym_0.3", 42, ood=False
        ),
    ]

    full_report = {
        "direct_inv_vs_nic": direct_inv_cmp,
        "anchor_estimation_errors": anchor_err,
        "lora_vs_fft_comparison": lora_vs_fft,
        "qualitative_and_flip_analysis": qualitative,
    }
    save_json(full_report, out_dir / "phase4_error_analysis.json")
    print(f"Saved deep Phase 4A error analysis -> {out_dir / 'phase4_error_analysis.json'}")
    for q in qualitative:
        print(
            f"  {q['tag']:42s} | flips={q['n_direct_inv_flips']:4d} "
            f"(helped={q['flips_helped']:3d}, hurt={q['flips_hurt']:3d}, net={q['net_acc_gain_examples']:+3d})"
        )


if __name__ == "__main__":
    main()
