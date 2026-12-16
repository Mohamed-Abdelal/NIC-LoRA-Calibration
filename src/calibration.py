"""Post-hoc calibration comparators, exact calibration metrics, and paired significance tests.

Comparators evaluated on identical trained model logits (zero extra training cost):
  1. uncal           : Uncalibrated softmax(z)
  2. vanilla_ts      : Vanilla temperature scaling fitted on noisy validation labels (Guo et al., 2017)
  3. joint_trans_ts  : Jointly optimizes (tau, eta) on noisy validation NLL (transitional TS comparator)
  4. direct_inv_sym  : Clipped, simplex-renormalized (T_hat_sym^T)^{-1} q(x) inversion baseline
  5. direct_inv_full : Clipped, simplex-renormalized (T_hat_full^T)^{-1} q(x) inversion baseline
  6. nic_sym         : NIC-LoRA (anchor-estimated symmetric T_hat + forward-corrected NLL for tau*)
  7. nic_full        : NIC-LoRA-Full (anchor-estimated KxK T_hat + forward-corrected NLL for tau*)
  8. oracle_t        : Oracle-T NIC ablation (ground-truth T in Eq. 1; isolates T_hat estimation error)
  9. oracle_clean_ts : Clean-validation TS reference only (NOT a deployable baseline; upper-bound ref)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import f1_score


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def symmetric_transition(num_classes: int, eta: float) -> np.ndarray:
    eta = float(np.clip(eta, 0.0, (num_classes - 1) / num_classes - 1e-4))
    off = eta / (num_classes - 1)
    T = np.full((num_classes, num_classes), off, dtype=np.float64)
    np.fill_diagonal(T, 1.0 - eta)
    return T


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    adaptive: bool = False,
) -> tuple[float, list[dict[str, float]]]:
    """Compute 15-bin equal-width ECE or equal-mass Adaptive ECE (Nixon et al., 2019)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    n = len(labels)
    if n == 0:
        return 0.0, []

    bins: list[dict[str, float]] = []
    ece = 0.0

    if not adaptive:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for b in range(n_bins):
            lo, hi = float(edges[b]), float(edges[b + 1])
            mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                acc_b = float(correct[mask].mean())
                conf_b = float(confs[mask].mean())
                ece += (cnt / n) * abs(acc_b - conf_b)
                bins.append({"lo": lo, "hi": hi, "count": cnt, "acc": acc_b, "conf": conf_b})
            else:
                bins.append({"lo": lo, "hi": hi, "count": 0, "acc": 0.0, "conf": 0.0})
    else:
        order = np.argsort(confs, kind="mergesort")
        chunks = np.array_split(order, n_bins)
        for idxs in chunks:
            cnt = len(idxs)
            if cnt == 0:
                continue
            acc_b = float(correct[idxs].mean())
            conf_b = float(confs[idxs].mean())
            ece += (cnt / n) * abs(acc_b - conf_b)
            bins.append({
                "lo": float(confs[idxs[0]]),
                "hi": float(confs[idxs[-1]]),
                "count": cnt,
                "acc": acc_b,
                "conf": conf_b,
            })
    return float(ece), bins


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    include_bins: bool = False,
) -> dict[str, Any]:
    """Compute exact Accuracy, Macro-F1, ECE-15, Adaptive ECE-15, NLL, Brier, and Signed Gap."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    K = probs.shape[1]
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == labels).astype(np.float64)

    acc = float(correct.mean())
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    mean_conf = float(confs.mean())
    signed_gap = float(mean_conf - acc)  # negative = under-confident, positive = over-confident

    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    nll = float(-np.log(p_true).mean())
    one_hot = np.eye(K, dtype=np.float64)[labels]
    brier = float(((probs - one_hot) ** 2).sum(axis=1).mean())

    ece, ece_bins = compute_ece(probs, labels, n_bins=n_bins, adaptive=False)
    aece, _ = compute_ece(probs, labels, n_bins=n_bins, adaptive=True)

    out: dict[str, Any] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "ece_15": ece,
        "adaptive_ece_15": aece,
        "nll": nll,
        "brier": brier,
        "mean_conf": mean_conf,
        "signed_gap": signed_gap,
    }
    if include_bins:
        out["reliability_bins"] = ece_bins
    return out


def compute_memorization_rate(
    train_probs: np.ndarray,
    train_noisy: np.ndarray,
    train_clean: np.ndarray,
) -> dict[str, float]:
    """Measure how strongly the model fits corrupted vs. clean training examples."""
    preds = np.asarray(train_probs).argmax(axis=1)
    noisy_mask = train_noisy != train_clean
    clean_mask = ~noisy_mask
    mem_rate = float((preds[noisy_mask] == train_noisy[noisy_mask]).mean()) if noisy_mask.any() else 0.0
    clean_fit = float((preds[clean_mask] == train_clean[clean_mask]).mean()) if clean_mask.any() else 0.0
    corrupted_correct_clean = (
        float((preds[noisy_mask] == train_clean[noisy_mask]).mean()) if noisy_mask.any() else 0.0
    )
    overall_noisy_acc = float((preds == train_noisy).mean())
    overall_clean_acc = float((preds == train_clean).mean())
    return {
        "noise_memorization_rate": mem_rate,
        "corrupted_clean_acc": corrupted_correct_clean,
        "clean_train_acc": clean_fit,
        "train_noisy_acc": overall_noisy_acc,
        "train_clean_acc": overall_clean_acc,
        "n_corrupted": int(noisy_mask.sum()),
    }


def estimate_transition_matrix(
    val_probs: np.ndarray,
    quantile: float = 0.95,
    symmetric: bool = True,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Anchor-point transition matrix estimation (Patrini et al., 2017) on noisy validation set.

    Returns (T_hat, eta_hat, T_raw) where T_hat[i, j] = P_hat(y_tilde = j | y = i).
    """
    p = np.asarray(val_probs, dtype=np.float64)
    K = p.shape[1]
    T_raw = np.zeros((K, K), dtype=np.float64)
    for c in range(K):
        thresh = float(np.quantile(p[:, c], quantile))
        anchors = p[p[:, c] >= thresh]
        row = anchors.mean(axis=0)
        row = np.clip(row, 1e-6, 1.0)
        T_raw[c] = row / row.sum()

    diag_mean = float(np.clip(np.diag(T_raw).mean(), 1.0 / K + 1e-3, 1.0))
    eta_hat = float(np.clip(1.0 - diag_mean, 0.0, (K - 1) / K - 1e-3))
    T_sym = symmetric_transition(K, eta_hat)
    return (T_sym if symmetric else T_raw), eta_hat, T_raw


def fit_forward_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    transition_matrix: np.ndarray | None = None,
    tau_bounds: tuple[float, float] = (0.05, 10.0),
) -> float:
    """Fit scalar temperature tau* minimizing forward-corrected NLL on validation set (Eq. 1)."""
    val_logits = np.asarray(val_logits, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    T = None if transition_matrix is None else np.asarray(transition_matrix, dtype=np.float64)
    idx = np.arange(len(val_labels))

    def obj(log_tau: float) -> float:
        tau = math.exp(log_tau)
        p = softmax_np(val_logits / tau)
        if T is not None:
            p = p @ T
        return float(-np.log(np.clip(p[idx, val_labels], 1e-12, 1.0)).mean())

    res = minimize_scalar(obj, bounds=(math.log(tau_bounds[0]), math.log(tau_bounds[1])), method="bounded")
    return float(math.exp(res.x))


def fit_joint_transitional_ts(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    tau_bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, float]:
    """Jointly optimize (tau, eta) on noisy validation NLL with multi-start initialization."""
    val_logits = np.asarray(val_logits, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    K = val_logits.shape[1]
    eta_max = (K - 1) / K - 1e-3
    idx = np.arange(len(val_labels))

    def obj(params: np.ndarray) -> float:
        log_tau, eta = float(params[0]), float(params[1])
        tau = math.exp(log_tau)
        T = symmetric_transition(K, eta)
        p = softmax_np(val_logits / tau) @ T
        return float(-np.log(np.clip(p[idx, val_labels], 1e-12, 1.0)).mean())

    best_loss = float("inf")
    best_x = (0.0, 0.0)
    bounds = [(math.log(tau_bounds[0]), math.log(tau_bounds[1])), (0.0, eta_max)]
    for init_tau in (0.5, 1.0, 2.0):
        for init_eta in (0.0, 0.15, 0.30):
            if init_eta >= eta_max:
                continue
            res = minimize(obj, x0=np.array([math.log(init_tau), init_eta]), method="L-BFGS-B", bounds=bounds)
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_x = (float(res.x[0]), float(res.x[1]))
    return float(math.exp(best_x[0])), float(best_x[1])


def direct_invert_probabilities(
    probs: np.ndarray,
    transition_matrix: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Direct inversion baseline: clip and simplex-renormalize (T^T)^{-1} q(x).

    In row-vector form q = p @ T, solving for p yields p = q @ T^{-1}.
    """
    q = np.asarray(probs, dtype=np.float64)
    T = np.asarray(transition_matrix, dtype=np.float64)
    try:
        T_inv = np.linalg.inv(T)
    except np.linalg.LinAlgError:
        T_inv = np.linalg.pinv(T)
    p_raw = q @ T_inv
    p_clipped = np.clip(p_raw, eps, None)
    return p_clipped / p_clipped.sum(axis=1, keepdims=True)


def evaluate_all_calibrators(
    val_logits: np.ndarray,
    val_noisy_labels: np.ndarray,
    test_logits: np.ndarray,
    test_clean_labels: np.ndarray,
    true_T: np.ndarray | None = None,
    val_clean_labels: np.ndarray | None = None,
    anchor_quantile: float = 0.95,
    include_bins: bool = True,
) -> dict[str, Any]:
    """Fit all post-hoc calibrators on val_logits and evaluate on clean target logits."""
    val_probs = softmax_np(val_logits)
    test_probs_raw = softmax_np(test_logits)

    T_sym, eta_hat, T_full = estimate_transition_matrix(val_probs, quantile=anchor_quantile, symmetric=True)
    tau_ts = fit_forward_temperature(val_logits, val_noisy_labels, transition_matrix=None)
    tau_nic_sym = fit_forward_temperature(val_logits, val_noisy_labels, transition_matrix=T_sym)
    tau_nic_full = fit_forward_temperature(val_logits, val_noisy_labels, transition_matrix=T_full)
    tau_joint, eta_joint = fit_joint_transitional_ts(val_logits, val_noisy_labels)

    results: dict[str, Any] = {
        "diagnostics": {
            "anchor_quantile": anchor_quantile,
            "eta_hat_anchor": float(eta_hat),
            "T_hat_sym": T_sym.tolist(),
            "T_hat_full": T_full.tolist(),
            "tau_vanilla_ts": float(tau_ts),
            "tau_nic_sym": float(tau_nic_sym),
            "tau_nic_full": float(tau_nic_full),
            "tau_joint_trans_ts": float(tau_joint),
            "eta_hat_joint_trans_ts": float(eta_joint),
        },
        "methods": {
            "uncal": compute_calibration_metrics(test_probs_raw, test_clean_labels, include_bins=include_bins),
            "vanilla_ts": compute_calibration_metrics(
                softmax_np(test_logits / tau_ts), test_clean_labels, include_bins=include_bins
            ),
            "joint_trans_ts": compute_calibration_metrics(
                softmax_np(test_logits / tau_joint), test_clean_labels, include_bins=include_bins
            ),
            "direct_inv_sym": compute_calibration_metrics(
                direct_invert_probabilities(test_probs_raw, T_sym), test_clean_labels, include_bins=include_bins
            ),
            "direct_inv_full": compute_calibration_metrics(
                direct_invert_probabilities(test_probs_raw, T_full), test_clean_labels, include_bins=include_bins
            ),
            "nic_sym": compute_calibration_metrics(
                softmax_np(test_logits / tau_nic_sym), test_clean_labels, include_bins=include_bins
            ),
            "nic_full": compute_calibration_metrics(
                softmax_np(test_logits / tau_nic_full), test_clean_labels, include_bins=include_bins
            ),
        },
    }

    if true_T is not None:
        true_eta = float(1.0 - np.diag(true_T).mean())
        results["diagnostics"]["true_eta"] = true_eta
        results["diagnostics"]["abs_eta_error_anchor"] = float(abs(eta_hat - true_eta))
        results["diagnostics"]["abs_eta_error_joint"] = float(abs(eta_joint - true_eta))
        results["diagnostics"]["T_frobenius_error_sym"] = float(np.linalg.norm(T_sym - true_T, ord="fro"))
        results["diagnostics"]["T_frobenius_error_full"] = float(np.linalg.norm(T_full - true_T, ord="fro"))
        tau_oracle_T = fit_forward_temperature(val_logits, val_noisy_labels, transition_matrix=true_T)
        results["diagnostics"]["tau_oracle_t"] = float(tau_oracle_T)
        results["methods"]["oracle_t"] = compute_calibration_metrics(
            softmax_np(test_logits / tau_oracle_T), test_clean_labels, include_bins=include_bins
        )

    if val_clean_labels is not None:
        tau_clean = fit_forward_temperature(val_logits, val_clean_labels, transition_matrix=None)
        results["diagnostics"]["tau_oracle_clean_ts"] = float(tau_clean)
        results["methods"]["oracle_clean_ts"] = compute_calibration_metrics(
            softmax_np(test_logits / tau_clean), test_clean_labels, include_bins=include_bins
        )

    return results


def holm_bonferroni_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment across a family of named p-values."""
    if not pvalues:
        return {}
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[name] = float(running_max)
    return adjusted


def paired_significance_test(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired t-test, Wilcoxon signed-rank test, Cohen's d_z, and paired bootstrap CI for mean(a - b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Need matched arrays of length >= 2 for paired significance test")
    diff = a - b
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1))

    if np.allclose(diff, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
        cohens_dz = 0.0
    else:
        res = ttest_rel(a, b)
        t_stat, t_p = float(res.statistic), float(res.pvalue)
        try:
            wres = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_stat, w_p = float(wres.statistic), float(wres.pvalue)
        except ValueError:
            w_stat, w_p = 0.0, 1.0
        cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else float(np.sign(mean_diff) * 1e6)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_bootstrap, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    centered = boot_means - mean_diff
    boot_p = float((np.abs(centered) >= abs(mean_diff)).mean())

    return {
        "n": int(len(diff)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "cohens_dz": cohens_dz,
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
        "boot_pvalue": boot_p,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }
