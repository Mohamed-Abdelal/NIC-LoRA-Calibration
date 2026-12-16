r"""Generate publication-grade vector PDF + 300-DPI PNG figures strictly from saved results/ logs.

Designed for ACL two-column width (7.0 in wide), serif typography, Okabe-Ito colorblind-safe palette,
and clean non-overlapping layouts. Emits both `.pdf` (vector) and `.png` (300 DPI) for visual QA:
  - fig1_reliability_diagrams.{pdf,png}  (2x4 reliability diagrams: Raw vs Vanilla TS vs NIC-Sym vs Oracle-T)
  - fig2_rank_sign_flip.{pdf,png}        (RQ3: Memorization & Signed Confidence Gap vs LoRA Rank)
  - fig3_noise_sweep_ece.{pdf,png}       (RQ1: Clean-test ECE vs Symmetric Noise Rate eta)
  - fig4_anchor_error_and_asym.{pdf,png} (RQ2/RQ3: Anchor T_hat Frobenius Error & Asymmetric Noise Breakdown)
  - fig5_ood_imdb_calibration.{pdf,png}  (RQ3: SST-2 -> IMDb OOD Calibration & Accuracy under Label Noise)

Usage:
  python scripts/make_figures.py --results-root results/final --out-dir results/figures
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval import aggregate_runs, load_all_runs

# Okabe-Ito colorblind-safe palette
C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "red": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "figure.dpi": 300,
})


def _is_finite_group(g: dict[str, Any]) -> bool:
    tm = g.get("test_metrics", {})
    if "uncal" not in tm or "nic_sym" not in tm:
        return False
    v = tm["uncal"]["ece_15"]["mean"]
    return v is not None and not (math.isnan(v) or math.isinf(v))


def _save_both(fig: plt.Figure, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _avg_bins(runs_list: list[dict[str, Any]], mkey: str) -> tuple[list[float], list[float], list[float], list[float], float, float]:
    """Average reliability bin accuracy/confidence across seeds for a group of runs."""
    n_bins = 15
    centers = [(i + 0.5) / n_bins for i in range(n_bins)]
    widths = [0.85 / n_bins] * n_bins
    acc_sum = np.zeros(n_bins)
    conf_sum = np.zeros(n_bins)
    cnt_sum = np.zeros(n_bins)
    eces, gaps = [], []
    for r in runs_list:
        m = r["test_calibration"]["methods"].get(mkey, {})
        eces.append(float(m.get("ece_15", 0.0)))
        gaps.append(float(m.get("signed_gap", 0.0)))
        for i, b in enumerate(m.get("reliability_bins", [])[:n_bins]):
            if b["count"] > 0:
                acc_sum[i] += b["acc"] * b["count"]
                conf_sum[i] += b["conf"] * b["count"]
                cnt_sum[i] += b["count"]
    xs, accs, confs, ws = [], [], [], []
    for i in range(n_bins):
        if cnt_sum[i] > 0:
            xs.append(centers[i])
            accs.append(float(acc_sum[i] / cnt_sum[i]))
            confs.append(float(conf_sum[i] / cnt_sum[i]))
            ws.append(widths[i])
    return xs, accs, confs, ws, float(np.mean(eces)) * 100.0, float(np.mean(gaps)) * 100.0


def plot_reliability_diagrams(runs: list[dict[str, Any]], out_path: Path) -> None:
    """Fig 1: 2x4 reliability diagrams (AG News sym_0.3: LoRA-CE vs LoRA-RankLS across 4 calibrators)."""
    valid = [r for r in runs if "test_calibration" in r and not math.isnan(r["test_calibration"]["methods"]["uncal"]["ece_15"])]
    row_specs = [
        ("agnews_lora_ce", "sym_0.3", "AG News LoRA-CE ($\\eta=0.3$)"),
        ("agnews_lora_rank_ls", "sym_0.3", "AG News LoRA-RankLS ($\\eta=0.3$)"),
    ]
    rows_runs = []
    for eid, noise, rlbl in row_specs:
        sub = [r for r in valid if r["experiment_id"] == eid and r["noise_name"] == noise]
        if sub:
            rows_runs.append((rlbl, sub))

    # Graceful fallback for unit-test dry runs
    if not rows_runs and valid:
        rows_runs = [(f"{valid[0]['experiment_id']} ({valid[0]['noise_name']})", [valid[0]])]

    cols = [
        ("uncal", "Uncalibrated"),
        ("vanilla_ts", "Vanilla TS (noisy val)"),
        ("nic_sym", "NIC-Sym (Ours)"),
        ("oracle_t", "Oracle-$T$ Ref."),
    ]
    n_rows = max(1, len(rows_runs))
    fig, axes = plt.subplots(n_rows, 4, figsize=(7.0, 2.05 * n_rows), sharex=True, sharey=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    if not rows_runs:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
    else:
        for ri, (rlbl, sub) in enumerate(rows_runs):
            for ci, (mkey, title) in enumerate(cols):
                ax = axes[ri, ci]
                ax.plot([0, 1], [0, 1], "--", color=C["black"], lw=0.9, alpha=0.7)
                xs, accs, confs, ws, ece, gap = _avg_bins(sub, mkey)
                bar_color = C["blue"] if mkey == "nic_sym" else (C["red"] if mkey == "vanilla_ts" else C["sky"])
                if xs:
                    ax.bar(xs, accs, width=ws, color=bar_color, alpha=0.72, edgecolor=C["black"], lw=0.45)
                    # Gap overlay shading
                    ax.plot(confs, accs, "o-", color=C["black"], markersize=2.5, lw=0.9)
                if ri == 0:
                    ax.set_title(title, pad=4)
                ax.text(
                    0.04, 0.92, f"ECE: {ece:.2f}%\nGap: {gap:+.1f}%",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.9),
                )
                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.0)
                ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
                ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
                if ri == n_rows - 1:
                    ax.set_xlabel("Confidence")
                if ci == 0:
                    ax.set_ylabel(f"{rlbl}\nAccuracy", fontsize=7.6)

    fig.tight_layout(w_pad=0.9, h_pad=0.7)
    _save_both(fig, out_path)


def plot_rank_sign_flip(agg: dict[str, Any], out_path: Path) -> None:
    """Fig 2: RQ3 Memorization & Signed Confidence Gap vs Adapter Capacity (r=1..64, Full FT)."""
    by = {(g["experiment_id"], g["noise_name"]): g for g in agg["groups"] if _is_finite_group(g)}
    ranks = [
        ("lora_r1_ce", "r=1"), ("lora_r4_ce", "r=4"), ("lora_ce", "r=8"),
        ("lora_r16_ce", "r=16"), ("lora_r64_ce", "r=64"), ("fft_ce", "Full"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65))

    has_data = False
    x = np.arange(len(ranks))
    for ds_tag, ds_lbl, col, mk in (("sst2", "SST-2", C["red"], "o"), ("agnews", "AG News", C["blue"], "s")):
        pts = [(i, by[(f"{ds_tag}_{suf}", "sym_0.2")]) for i, (suf, _) in enumerate(ranks) if (f"{ds_tag}_{suf}", "sym_0.2") in by]
        if not pts:
            continue
        has_data = True
        xs = [p[0] for p in pts]
        mem = [p[1]["memorization_rate"]["mean"] * 100.0 for p in pts]
        mem_sd = [p[1]["memorization_rate"]["std"] * 100.0 for p in pts]
        ax1.errorbar(xs, mem, yerr=mem_sd, color=col, marker=mk, capsize=2.5, lw=1.4, label=ds_lbl)

        g_unc = [p[1]["test_metrics"]["uncal"]["signed_gap"]["mean"] * 100.0 for p in pts]
        g_unc_sd = [p[1]["test_metrics"]["uncal"]["signed_gap"]["std"] * 100.0 for p in pts]
        g_ts = [p[1]["test_metrics"]["vanilla_ts"]["signed_gap"]["mean"] * 100.0 for p in pts]
        g_nic = [p[1]["test_metrics"]["nic_sym"]["signed_gap"]["mean"] * 100.0 for p in pts]
        g_nic_sd = [p[1]["test_metrics"]["nic_sym"]["signed_gap"]["std"] * 100.0 for p in pts]

        ax2.errorbar(xs, g_unc, yerr=g_unc_sd, color=col, ls="--", marker=mk, capsize=2, lw=1.1, alpha=0.8, label=f"{ds_lbl} Uncal")
        ax2.plot(xs, g_ts, color=col, ls=":", marker="x", lw=1.0, alpha=0.65, label=f"{ds_lbl} Van-TS")
        ax2.errorbar(xs, g_nic, yerr=g_nic_sd, color=col, ls="-", marker=mk, capsize=2, lw=1.5, label=f"{ds_lbl} NIC-Sym")

    if not has_data:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
    else:
        lbls = [r[1] for r in ranks]
        ax1.set_xticks(x)
        ax1.set_xticklabels(lbls)
        ax1.set_xlabel("Adapter Capacity")
        ax1.set_ylabel("Corrupted-Label Memorization (%)")
        ax1.set_title("(a) Noise Memorization vs. Capacity ($\\eta=0.2$)")
        ax1.legend(frameon=False, loc="upper left")

        ax2.axhline(0.0, color=C["black"], ls="-", lw=0.8, alpha=0.6)
        ax2.set_xticks(x)
        ax2.set_xticklabels(lbls)
        ax2.set_xlabel("Adapter Capacity")
        ax2.set_ylabel("Signed Gap: Conf $-$ Acc (%)")
        ax2.set_title("(b) Calibration Bias vs. Capacity ($\\eta=0.2$)")
        ax2.legend(
            frameon=False, ncol=3, loc="upper center",
            bbox_to_anchor=(0.48, -0.24), fontsize=6.8, columnspacing=0.9, handlelength=1.8,
        )

    fig.tight_layout(w_pad=1.0)
    _save_both(fig, out_path)


def plot_noise_sweep_ece(agg: dict[str, Any], out_path: Path) -> None:
    """Fig 3: Clean-Test ECE-15 vs Symmetric Noise Rate eta across SST-2 and AG News."""
    by = {(g["experiment_id"], g["noise_name"]): g for g in agg["groups"] if _is_finite_group(g)}
    eta_pairs = [("clean", 0), ("sym_0.1", 10), ("sym_0.2", 20), ("sym_0.3", 30)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)

    has_data = False
    for ax, (ds_tag, ds_lbl, ls_id, ls_lbl) in zip(
        axes,
        [("sst2", "SST-2 ($K=2$)", "sst2_lora_ls", "LoRA-LS + NIC-Sym"),
         ("agnews", "AG News ($K=4$)", "agnews_lora_rank_ls", "LoRA-RankLS + NIC-Sym")],
    ):
        series = [
            (f"{ds_tag}_lora_ce", "uncal", "LoRA-CE Uncal", C["gray"], "--", "v"),
            (f"{ds_tag}_lora_ce", "vanilla_ts", "LoRA-CE + Van-TS", C["red"], ":", "x"),
            (f"{ds_tag}_lora_ce", "nic_sym", "LoRA-CE + NIC-Sym", C["orange"], "-.", "^"),
            (f"{ds_tag}_lora_ce", "joint_trans_ts", "LoRA-CE + J-TransTS", C["purple"], "--", "d"),
            (ls_id, "nic_sym", ls_lbl, C["blue"], "-", "s"),
            (f"{ds_tag}_lora_ce", "oracle_t", "LoRA-CE + Oracle-$T$", C["green"], "-", "o"),
        ]
        for eid, cm, lbl, col, ls, mk in series:
            xs, ys, es = [], [], []
            for nname, eta_pct in eta_pairs:
                g = by.get((eid, nname))
                if g is not None and cm in g["test_metrics"]:
                    xs.append(eta_pct)
                    ys.append(g["test_metrics"][cm]["ece_15"]["mean"] * 100.0)
                    es.append(g["test_metrics"][cm]["ece_15"]["std"] * 100.0)
            if xs:
                has_data = True
                ax.errorbar(xs, ys, yerr=es, color=col, ls=ls, marker=mk, capsize=2.5, lw=1.4, markersize=4.5, label=lbl)
        ax.set_title(ds_lbl)
        ax.set_xlabel("Symmetric Label Noise Rate $\\eta$ (%)")
        ax.set_xticks([0, 10, 20, 30])
        ax.legend(frameon=False, loc="upper left", fontsize=6.7)
    axes[0].set_ylabel("Clean-Test ECE-15 (%) $\\downarrow$")

    if not has_data:
        for ax in axes:
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")

    fig.tight_layout(w_pad=0.8)
    _save_both(fig, out_path)


def plot_anchor_error_and_asym(agg: dict[str, Any], out_path: Path) -> None:
    """Fig 4: (a) Anchor ||T_hat - T_true||_F across losses; (b) Asymmetric noise (asym_0.3) comparison."""
    by = {(g["experiment_id"], g["noise_name"]): g for g in agg["groups"] if _is_finite_group(g)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Frobenius error ||T_hat_full - T_true||_F at sym_0.3 across training losses (AG News LoRA vs FFT)
    losses = [("ce", "CE"), ("ls", "LS"), ("rank_ls", "RankLS"), ("gce", "GCE"), ("fwd", "Fwd")]
    x1 = np.arange(len(losses))
    w = 0.35
    lora_err, lora_sd, fft_err, fft_sd = [], [], [], []
    any_a = False
    for suf, _ in losses:
        gl = by.get((f"agnews_lora_{suf}", "sym_0.3"))
        gf = by.get((f"agnews_fft_{suf}", "sym_0.3")) if suf != "rank_ls" else None
        if gl and "T_frobenius_error_full" in gl["diagnostics"]:
            any_a = True
            lora_err.append(gl["diagnostics"]["T_frobenius_error_full"]["mean"])
            lora_sd.append(gl["diagnostics"]["T_frobenius_error_full"]["std"])
        else:
            lora_err.append(0.0); lora_sd.append(0.0)
        if gf and "T_frobenius_error_full" in gf["diagnostics"]:
            fft_err.append(gf["diagnostics"]["T_frobenius_error_full"]["mean"])
            fft_sd.append(gf["diagnostics"]["T_frobenius_error_full"]["std"])
        else:
            fft_err.append(0.0); fft_sd.append(0.0)

    if any_a:
        lora_x = [x1[i] if suf == "rank_ls" else x1[i] - w / 2 for i, (suf, _) in enumerate(losses)]
        ax1.bar(lora_x, lora_err, width=w, yerr=lora_sd, capsize=2, color=C["blue"], alpha=0.85, label="LoRA")
        fft_mask = [i for i, (suf, _) in enumerate(losses) if suf != "rank_ls"]
        ax1.bar([x1[i] + w / 2 for i in fft_mask], [fft_err[i] for i in fft_mask], width=w,
                yerr=[fft_sd[i] for i in fft_mask], capsize=2, color=C["orange"], alpha=0.85, label="Full FT")
        ax1.set_xticks(x1)
        ax1.set_xticklabels([l[1] for l in losses])
        ax1.set_ylabel("$\\|\\hat{T}_{\\mathrm{full}} - T_{\\mathrm{true}}\\|_F$ $\\downarrow$")
        ax1.set_title("(a) Anchor Error by Loss (AG News, $\\eta=0.3$)")
        ax1.legend(frameon=False, loc="upper left")
    else:
        ax1.text(0.5, 0.5, "PENDING", ha="center", va="center")

    # Panel (b): Asymmetric noise (asym_0.3) ECE comparison across post-hoc calibrators
    cals = [
        ("uncal", "Uncal", C["gray"]),
        ("vanilla_ts", "Van-TS", C["red"]),
        ("joint_trans_ts", "J-TransTS", C["purple"]),
        ("nic_sym", "NIC-Sym", C["orange"]),
        ("nic_full", "NIC-Full", C["blue"]),
        ("direct_inv_full", "Dir-$T_f^{-1}$", C["green"]),
    ]
    g_sst = by.get(("sst2_lora_ce", "asym_0.3"))
    g_ag = by.get(("agnews_lora_ce", "asym_0.3"))
    if g_sst and g_ag:
        x2 = np.arange(len(cals))
        w2 = 0.36
        ys_sst = [g_sst["test_metrics"][c]["ece_15"]["mean"] * 100.0 for c, _, _ in cals]
        es_sst = [g_sst["test_metrics"][c]["ece_15"]["std"] * 100.0 for c, _, _ in cals]
        ys_ag = [g_ag["test_metrics"][c]["ece_15"]["mean"] * 100.0 for c, _, _ in cals]
        es_ag = [g_ag["test_metrics"][c]["ece_15"]["std"] * 100.0 for c, _, _ in cals]
        ax2.bar(x2 - w2 / 2, ys_sst, width=w2, yerr=es_sst, capsize=2, color=C["sky"], edgecolor=C["black"], lw=0.4, label="SST-2 LoRA-CE")
        ax2.bar(x2 + w2 / 2, ys_ag, width=w2, yerr=es_ag, capsize=2, color=C["blue"], edgecolor=C["black"], lw=0.4, label="AG News LoRA-CE")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([l for _, l, _ in cals], rotation=22, ha="right")
        ax2.set_ylabel("Clean-Test ECE-15 (%) $\\downarrow$")
        ax2.set_title("(b) Asymmetric Noise ($\\eta=0.3$) Breakdown")
        ax2.legend(frameon=False, loc="upper right")
    else:
        ax2.text(0.5, 0.5, "PENDING", ha="center", va="center")

    fig.tight_layout(w_pad=1.0)
    _save_both(fig, out_path)


def plot_ood_imdb(agg: dict[str, Any], out_path: Path) -> None:
    """Fig 5: RQ3 SST-2 -> IMDb OOD Shift ECE and Accuracy across train noise regimes."""
    by = {(g["experiment_id"], g["noise_name"]): g for g in agg["groups"] if _is_finite_group(g) and g.get("ood_imdb_metrics")}
    noises = [("clean", "Clean"), ("sym_0.2", "Sym 0.2"), ("sym_0.3", "Sym 0.3"), ("asym_0.3", "Asym 0.3")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65))

    x = np.arange(len(noises))
    has_data = any(("sst2_lora_ce", n) in by for n, _ in noises)
    if not has_data:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center")
    else:
        # Left: OOD ECE across calibrators on LoRA-LS & LoRA-CE
        ood_series = [
            ("sst2_lora_ce", "vanilla_ts", "LoRA-CE + Van-TS", C["red"], ":", "x"),
            ("sst2_lora_ce", "nic_sym", "LoRA-CE + NIC-Sym", C["orange"], "-.", "^"),
            ("sst2_lora_ce", "direct_inv_full", "LoRA-CE + Dir-$T_f^{-1}$", C["green"], "--", "d"),
            ("sst2_lora_ls", "nic_sym", "LoRA-LS + NIC-Sym", C["blue"], "-", "s"),
        ]
        for eid, cm, lbl, col, ls, mk in ood_series:
            ys = [by[(eid, n)]["ood_imdb_metrics"][cm]["ece_15"]["mean"] * 100.0 for n, _ in noises]
            es = [by[(eid, n)]["ood_imdb_metrics"][cm]["ece_15"]["std"] * 100.0 for n, _ in noises]
            ax1.errorbar(x, ys, yerr=es, color=col, ls=ls, marker=mk, capsize=2.5, lw=1.4, label=lbl)
        ax1.set_xticks(x)
        ax1.set_xticklabels([l for _, l in noises])
        ax1.set_ylabel("IMDb OOD ECE-15 (%) $\\downarrow$")
        ax1.set_title("(a) OOD Calibration (SST-2 $\\to$ IMDb)")
        ax1.legend(frameon=False, loc="upper left", fontsize=6.7)

        # Right: OOD Accuracy FFT vs LoRA
        for eid, lbl, col, mk in [
            ("sst2_fft_ce", "FFT-CE", C["red"], "o"),
            ("sst2_lora_ce", "LoRA-CE", C["blue"], "s"),
            ("sst2_lora_ls", "LoRA-LS", C["green"], "^"),
        ]:
            ys = [by[(eid, n)]["ood_imdb_metrics"]["uncal"]["accuracy"]["mean"] * 100.0 for n, _ in noises]
            es = [by[(eid, n)]["ood_imdb_metrics"]["uncal"]["accuracy"]["std"] * 100.0 for n, _ in noises]
            ax2.errorbar(x, ys, yerr=es, color=col, marker=mk, capsize=2.5, lw=1.5, label=lbl)
        ax2.set_xticks(x)
        ax2.set_xticklabels([l for _, l in noises])
        ax2.set_ylabel("IMDb OOD Accuracy (%) $\\uparrow$")
        ax2.set_title("(b) OOD Accuracy Under Train Noise")
        ax2.legend(frameon=False, loc="lower left")

    fig.tight_layout(w_pad=1.0)
    _save_both(fig, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate ACL-grade vector PDF + 300-DPI PNG figures from results/.")
    ap.add_argument("--results-root", default="results/final")
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    runs = load_all_runs(args.results_root)
    agg = aggregate_runs(runs)
    out_dir = Path(args.out_dir)
    plot_reliability_diagrams(runs, out_dir / "fig1_reliability_diagrams.pdf")
    plot_rank_sign_flip(agg, out_dir / "fig2_rank_sign_flip.pdf")
    plot_noise_sweep_ece(agg, out_dir / "fig3_noise_sweep_ece.pdf")
    plot_anchor_error_and_asym(agg, out_dir / "fig4_anchor_error_and_asym.pdf")
    plot_ood_imdb(agg, out_dir / "fig5_ood_imdb_calibration.pdf")
    print(f"Generated 5 vector PDF + PNG figure pairs in {out_dir} from {len(runs)} real run logs.")


if __name__ == "__main__":
    main()
