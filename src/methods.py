"""Noise-robust training loss functions and rank-scaled label smoothing ablation.

Supported training objectives:
  - ce       : Standard cross-entropy
  - ls       : Fixed label smoothing (Szegedy et al., 2016; Lukasik et al., 2020)
  - rank_ls  : Rank-scaled label smoothing ablation: eps_eff(r) = eps_0 * min(1, log2(r+1)/log2(r_ref+1))
  - gce      : Generalized Cross-Entropy (Zhang & Sabuncu, 2018): (1 - p_y^q) / q
  - forward  : Forward loss correction (Patrini et al., 2017): -log((T^T p)_y_tilde)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def effective_rank_ls_eps(base_eps: float, lora_r: int | None, ref_rank: int = 64) -> float:
    """Scale label smoothing monotonically with adapter capacity (full_ft uses full base_eps)."""
    if base_eps <= 0.0:
        return 0.0
    if lora_r is None:
        return float(base_eps)
    scale = min(1.0, math.log2(lora_r + 1.0) / math.log2(ref_rank + 1.0))
    return float(base_eps * scale)


def compute_training_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_name: str = "ce",
    label_smoothing: float = 0.0,
    gce_q: float = 0.7,
    transition_matrix: torch.Tensor | None = None,
    lora_r: int | None = None,
    rank_ls_ref_rank: int = 64,
) -> torch.Tensor:
    """Compute scalar batch loss for the requested training objective."""
    if loss_name == "ce":
        return F.cross_entropy(logits, targets)

    if loss_name == "ls":
        return F.cross_entropy(logits, targets, label_smoothing=float(label_smoothing))

    if loss_name == "rank_ls":
        eps = effective_rank_ls_eps(float(label_smoothing), lora_r=lora_r, ref_rank=rank_ls_ref_rank)
        return F.cross_entropy(logits, targets, label_smoothing=eps)

    if loss_name == "gce":
        q = float(gce_q)
        if q <= 0.0 or q > 1.0:
            raise ValueError(f"GCE q must be in (0, 1], got {q}")
        probs = F.softmax(logits.float(), dim=-1)
        py = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        if q < 1e-4:
            return -torch.log(py).mean()
        return ((1.0 - py.pow(q)) / q).mean()

    if loss_name == "forward":
        if transition_matrix is None:
            return F.cross_entropy(logits, targets)
        probs = F.softmax(logits.float(), dim=-1)
        T = transition_matrix.to(device=probs.device, dtype=probs.dtype)
        # Noisy posterior p_tilde = p @ T  (since (p @ T)_j = sum_i p_i T_{ij})
        noisy_probs = torch.matmul(probs, T).clamp(min=1e-7, max=1.0)
        py = noisy_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        return -torch.log(py).mean()

    raise ValueError(f"Unknown loss_name '{loss_name}'; expected ce|ls|rank_ls|gce|forward")


def transition_tensor(T_np: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(T_np, dtype=torch.float32, device=device)


def loss_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "loss_name": cfg.get("loss_name", "ce"),
        "label_smoothing": cfg.get("label_smoothing", 0.0),
        "gce_q": cfg.get("gce_q", 0.7),
    }
