"""Dedicated RQ3 error analysis: extract high-confidence failure cases & calibration diagnostics.

Reads saved `logits.npz` and `metrics.json` from executed runs and joins them against frozen
test splits to export concrete qualitative failure cases (most over-confident wrong predictions,
most under-confident correct predictions, confusion matrices, and anchor-collapse diagnostics).

Usage:
  python scripts/error_analysis.py --run-dir results/final/sst2_lora_ce/sym_0.2/seed_42 --out results/error_analysis/sst2_lora_ce.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import confusion_matrix

from src.calibration import (
    estimate_transition_matrix,
    fit_forward_temperature,
    softmax_np,
)
from src.data import load_frozen_splits
from src.utils import save_json


def analyze_run(run_dir: str | Path, splits_dir: str | Path = "data/splits", top_k: int = 10) -> dict[str, Any]:
    rdir = Path(run_dir)
    meta = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    arrs = np.load(rdir / "logits.npz")

    dataset = meta["dataset"]
    noise = meta["noise_name"]
    seed = int(meta["seed"])
    splits = load_frozen_splits(
        dataset_name=dataset,
        noise_name=noise,
        seed=seed,
        splits_dir=splits_dir,
        allow_test=True,
        max_test=len(arrs["test_clean"]),
    )
    assert splits.test_texts is not None

    val_logits = arrs["val_logits"]
    val_noisy = arrs["val_noisy"]
    test_logits = arrs["test_logits"]
    test_clean = arrs["test_clean"]

    T_sym, eta_hat, T_full = estimate_transition_matrix(softmax_np(val_logits), symmetric=True)
    tau_nic = fit_forward_temperature(val_logits, val_noisy, transition_matrix=T_sym)

    p_raw = softmax_np(test_logits)
    p_nic = softmax_np(test_logits / tau_nic)
    preds = p_nic.argmax(axis=1)
    conf_raw = p_raw.max(axis=1)
    conf_nic = p_nic.max(axis=1)

    wrong_idx = np.where(preds != test_clean)[0]
    right_idx = np.where(preds == test_clean)[0]

    # Top over-confident wrong predictions (under NIC)
    overconf_wrong_order = wrong_idx[np.argsort(-conf_nic[wrong_idx])][:top_k]
    overconf_wrong = [
        {
            "test_index": int(i),
            "text": splits.test_texts[int(i)][:300],
            "true_label": int(test_clean[int(i)]),
            "pred_label": int(preds[int(i)]),
            "conf_raw": round(float(conf_raw[int(i)]), 4),
            "conf_nic": round(float(conf_nic[int(i)]), 4),
        }
        for i in overconf_wrong_order
    ]

    # Top under-confident correct predictions (before vs after NIC)
    underconf_right_order = right_idx[np.argsort(conf_raw[right_idx])][:top_k]
    underconf_right = [
        {
            "test_index": int(i),
            "text": splits.test_texts[int(i)][:300],
            "true_label": int(test_clean[int(i)]),
            "pred_label": int(preds[int(i)]),
            "conf_raw": round(float(conf_raw[int(i)]), 4),
            "conf_nic": round(float(conf_nic[int(i)]), 4),
        }
        for i in underconf_right_order
    ]

    cm = confusion_matrix(test_clean, preds, labels=list(range(splits.num_classes))).tolist()
    return {
        "run_dir": str(rdir),
        "experiment_id": meta["experiment_id"],
        "dataset": dataset,
        "noise_name": noise,
        "seed": seed,
        "eta_hat_anchor": round(float(eta_hat), 4),
        "tau_nic_sym": round(float(tau_nic), 4),
        "T_hat_full": np.round(T_full, 4).tolist(),
        "confusion_matrix": cm,
        "n_test": int(len(test_clean)),
        "n_errors": int(len(wrong_idx)),
        "top_overconfident_errors": overconf_wrong,
        "top_underconfident_correct_raw": underconf_right,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract RQ3 qualitative failure cases and confusion matrix.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report = analyze_run(args.run_dir, splits_dir=args.splits_dir, top_k=args.top_k)
    save_json(report, args.out)
    print(f"Error analysis saved to {args.out} ({report['n_errors']}/{report['n_test']} errors).")


if __name__ == "__main__":
    main()
