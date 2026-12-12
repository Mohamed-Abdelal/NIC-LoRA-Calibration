"""Generate publication-grade vector PDF figures strictly from saved logs in results/.

Emits:
  - results/figures/fig1_reliability_diagrams.pdf  (Reliability diagrams: Raw vs TS vs NIC-LoRA)
  - results/figures/fig2_rank_sign_flip.pdf        (RQ3: Signed Confidence Gap & Memorization vs LoRA Rank)
  - results/figures/fig3_noise_sweep_ece.pdf       (RQ1: Clean-test ECE vs Noise Rate eta across methods)

Usage:
  python scripts/make_figures.py --results-root results/final --out-dir results/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval import aggregate_runs, load_all_runs

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def plot_reliability_diagrams(runs: list[dict[str, Any]], out_path: Path) -> None:
    """Plot 3-panel reliability diagram (Raw, Vanilla TS, NIC-LoRA) from real saved bin stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Pick the first available run with reliability_bins (prefer lora_ce under sym_0.2)
    cand = [r for r in runs if "test_calibration" in r and r["model_stats"]["adapter_mode"] == "lora"]
    if not cand:
        cand = [r for r in runs if "test_calibration" in r]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    panels = [("uncal", "Uncalibrated"), ("vanilla_ts", "Vanilla TS (noisy val)"), ("nic_sym", "NIC-LoRA (Ours)")]

    if not cand:
        for ax, (_, title) in zip(axes, panels):
            ax.set_title(title)
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    else:
        run = cand[0]
        methods = run["test_calibration"]["methods"]
        for ax, (mkey, title) in zip(axes, panels):
            ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
            m = methods.get(mkey, {})
            bins = m.get("reliability_bins", [])
            confs = [b["conf"] for b in bins if b["count"] > 0]
            accs = [b["acc"] for b in bins if b["count"] > 0]
            centers = [0.5 * (b["lo"] + b["hi"]) for b in bins if b["count"] > 0]
            widths = [(b["hi"] - b["lo"]) * 0.85 for b in bins if b["count"] > 0]
            if centers:
                ax.bar(centers, accs, width=widths, alpha=0.72, edgecolor="black", linewidth=0.6, label="Accuracy")
                ax.plot(confs, accs, "o-", color="#d62728", markersize=3.5, lw=1.2)
            ece = 100.0 * float(m.get("ece_15", 0.0))
            gap = 100.0 * float(m.get("signed_gap", 0.0))
            ax.set_title(f"{title}\nECE={ece:.2f}%, Gap={gap:+.2f}%", fontsize=9.5)
            ax.set_xlabel("Confidence")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Empirical Accuracy")

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_rank_sign_flip(agg: dict[str, Any], out_path: Path) -> None:
    """Plot RQ3 Signed Confidence Gap (conf - acc) & Noise Memorization vs Adapter Capacity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Order ranks: numeric LoRA ranks ascending, then Full FT
    groups = [g for g in agg["groups"] if g["loss_name"] == "ce"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))

    if not groups:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
    else:
        def rank_key(g: dict[str, Any]) -> int:
            return 10000 if g["adapter_mode"] == "full_ft" else int(g["lora_r"] or 0)

        groups = sorted(groups, key=rank_key)
        labels = ["Full FT" if g["adapter_mode"] == "full_ft" else f"r={g['lora_r']}" for g in groups]
        x = np.arange(len(labels))

        raw_gap = [100.0 * g["test_metrics"]["uncal"]["signed_gap"]["mean"] for g in groups]
        raw_gap_sd = [100.0 * g["test_metrics"]["uncal"]["signed_gap"]["std"] for g in groups]
        nic_gap = [100.0 * g["test_metrics"]["nic_sym"]["signed_gap"]["mean"] for g in groups]
        nic_gap_sd = [100.0 * g["test_metrics"]["nic_sym"]["signed_gap"]["std"] for g in groups]
        mem = [100.0 * g["memorization_rate"]["mean"] for g in groups]
        mem_sd = [100.0 * g["memorization_rate"]["std"] for g in groups]

        ax1.axhline(0.0, color="black", ls="--", lw=0.9, alpha=0.7)
        ax1.errorbar(x, raw_gap, yerr=raw_gap_sd, marker="o", capsize=3, label="Raw (Uncalibrated)")
        ax1.errorbar(x, nic_gap, yerr=nic_gap_sd, marker="s", capsize=3, label="NIC-LoRA")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=20)
        ax1.set_ylabel("Signed Gap: Conf $-$ Acc (%)")
        ax1.set_title("Capacity-Driven Calibration Sign Flip")
        ax1.legend(frameon=False, fontsize=8.5)

        ax2.errorbar(x, mem, yerr=mem_sd, marker="^", color="#d62728", capsize=3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=20)
        ax2.set_ylabel("Noise Memorization Rate (%)")
        ax2.set_title("Corrupted-Label Memorization vs. Capacity")

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_noise_sweep_ece(agg: dict[str, Any], out_path: Path) -> None:
    """Plot Clean-Test ECE vs Symmetric Noise Rate eta for key comparators."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eta_map = {"clean": 0.0, "sym_0.1": 0.1, "sym_0.2": 0.2, "sym_0.3": 0.3}
    sym_groups = [g for g in agg["groups"] if g["noise_name"] in eta_map]

    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    if not sym_groups:
        ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
    else:
        exp_ids = sorted({g["experiment_id"] for g in sym_groups})
        for exp_id in exp_ids:
            sub = sorted([g for g in sym_groups if g["experiment_id"] == exp_id],
                         key=lambda g: eta_map[g["noise_name"]])
            xs = [100.0 * eta_map[g["noise_name"]] for g in sub]
            for cm, ls, mk in [("vanilla_ts", "--", "o"), ("nic_sym", "-", "s")]:
                if cm in sub[0]["test_metrics"]:
                    ys = [100.0 * g["test_metrics"][cm]["ece_15"]["mean"] for g in sub]
                    es = [100.0 * g["test_metrics"][cm]["ece_15"]["std"] for g in sub]
                    ax.errorbar(xs, ys, yerr=es, linestyle=ls, marker=mk, capsize=3,
                                label=f"{exp_id} ({cm})")
        ax.set_xlabel("Symmetric Label Noise Rate $\\eta$ (%)")
        ax.set_ylabel("Clean-Test ECE-15 (%) $\\downarrow$")
        ax.set_title("Calibration Error Across Noise Rates")
        ax.legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate vector PDF figures from results/ logs.")
    ap.add_argument("--results-root", default="results/final")
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    runs = load_all_runs(args.results_root)
    agg = aggregate_runs(runs)
    out_dir = Path(args.out_dir)
    plot_reliability_diagrams(runs, out_dir / "fig1_reliability_diagrams.pdf")
    plot_rank_sign_flip(agg, out_dir / "fig2_rank_sign_flip.pdf")
    plot_noise_sweep_ece(agg, out_dir / "fig3_noise_sweep_ece.pdf")
    print(f"Generated vector PDF figures in {out_dir} from {len(runs)} real run logs.")


if __name__ == "__main__":
    main()
