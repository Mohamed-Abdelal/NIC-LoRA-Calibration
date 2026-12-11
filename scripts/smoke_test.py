r"""Phase 1 end-to-end smoke test for Baseline 1 (Full FT, CE) + LoRA (CE) on a tiny SST-2 subset.

Purpose: verify that data loading, deterministic seeding, fixed train/val/test splits,
symmetric label-noise injection, bf16 training on RTX 5070, clean-test evaluation
(Accuracy, ECE, NLL, Brier, signed confidence gap), post-hoc TS vs NIC, and JSON logging
all work end-to-end with zero bugs before Phase 2 full engineering.

NOT a paper result — tiny subset (512 train / 256 val / 256 test) for pipeline validation only.

Usage: .\.venv\Scripts\python.exe scripts/smoke_test.py
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inject_symmetric_noise(labels: np.ndarray, eta: float, num_classes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = labels.copy()
    if eta <= 0.0:
        return noisy
    flip = rng.random(len(labels)) < eta
    for idx in np.where(flip)[0]:
        choices = [c for c in range(num_classes) if c != labels[idx]]
        noisy[idx] = int(rng.choice(choices))
    return noisy


def compute_metrics(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == labels).astype(np.float64)

    acc = float(correct.mean())
    mean_conf = float(confs.mean())
    signed_gap = mean_conf - acc
    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    one_hot = np.eye(probs.shape[1])[labels]
    brier = float(((probs - one_hot) ** 2).sum(axis=1).mean())

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - confs[mask].mean())
    return {
        "accuracy": round(acc, 4),
        "ece_15": round(float(ece), 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "mean_conf": round(mean_conf, 4),
        "signed_gap": round(signed_gap, 4),
    }


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray, T_mat: np.ndarray | None = None) -> float:
    def nll_of(log_tau: float) -> float:
        tau = math.exp(log_tau)
        z = val_logits / tau
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        if T_mat is not None:
            p = p @ T_mat
        return float(-np.log(np.clip(p[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)).mean())

    res = minimize_scalar(nll_of, bounds=(math.log(0.05), math.log(10.0)), method="bounded")
    return float(math.exp(res.x))


def estimate_symmetric_transition(val_logits: np.ndarray, quantile: float = 0.95) -> tuple[np.ndarray, float]:
    z = val_logits - val_logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    K = p.shape[1]
    T_raw = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        thresh = np.quantile(p[:, i], quantile)
        anchors = p[p[:, i] >= thresh]
        T_raw[i] = anchors.mean(axis=0)
    # Pool to symmetric transition rate eta_hat
    diag_mean = float(np.clip(np.diag(T_raw).mean(), 1.0 / K + 1e-3, 1.0))
    eta_hat = float(np.clip(1.0 - diag_mean, 0.0, (K - 1) / K - 1e-3))
    off = eta_hat / (K - 1)
    T_sym = np.full((K, K), off, dtype=np.float64)
    np.fill_diagonal(T_sym, 1.0 - eta_hat)
    return T_sym, eta_hat


def run_one(
    mode: str,
    model_name: str,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    test_ds: TensorDataset,
    val_noisy_labels: np.ndarray,
    test_clean_labels: np.ndarray,
    seed: int = 42,
    epochs: int = 2,
    lr: float = 3e-5,
) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if mode == "lora":
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_lin", "v_lin"],
        )
        model = get_peft_model(model, cfg)
        lr = 3e-4
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for ids, mask, y in train_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(loader: DataLoader) -> np.ndarray:
        model.eval()
        chunks = []
        for ids, mask, _ in loader:
            ids, mask = ids.to(device), mask.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                chunks.append(model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    val_logits = predict(val_loader)
    test_logits = predict(test_loader)
    elapsed = round(time.perf_counter() - t0, 2)

    tau_ts = fit_temperature(val_logits, val_noisy_labels, T_mat=None)
    T_hat, eta_hat = estimate_symmetric_transition(val_logits)
    tau_nic = fit_temperature(val_logits, val_noisy_labels, T_mat=T_hat)

    return {
        "mode": mode,
        "trainable_params": trainable,
        "total_params": total,
        "elapsed_sec": elapsed,
        "tau_ts": round(tau_ts, 4),
        "eta_hat": round(eta_hat, 4),
        "tau_nic": round(tau_nic, 4),
        "test_uncalibrated": compute_metrics(test_logits, test_clean_labels),
        "test_ts_noisy_val": compute_metrics(test_logits / tau_ts, test_clean_labels),
        "test_nic_noisy_val": compute_metrics(test_logits / tau_nic, test_clean_labels),
    }


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    seed = 42
    eta = 0.2
    model_name = "distilbert-base-uncased"

    ds = load_dataset("SetFit/sst2")
    tok = AutoTokenizer.from_pretrained(model_name)

    def make_split(split_name: str, n: int, noise_eta: float, noise_seed: int):
        sub = ds[split_name].shuffle(seed=seed).select(range(n))
        enc = tok(list(sub["text"]), truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        clean_y = np.array(sub["label"], dtype=np.int64)
        noisy_y = inject_symmetric_noise(clean_y, noise_eta, num_classes=2, seed=noise_seed)
        return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(noisy_y)), clean_y, noisy_y

    train_ds, _, train_noisy = make_split("train", 512, eta, seed + 1)
    val_ds, _, val_noisy = make_split("validation", 256, eta, seed + 2)
    test_ds, test_clean, _ = make_split("test", 256, 0.0, seed + 3)

    out = {
        "note": "Phase 1 smoke test only (tiny subset 512/256/256) — NOT a paper result.",
        "dataset": "SetFit/sst2",
        "dataset_sizes_full": {k: len(ds[k]) for k in ds.keys()},
        "model": model_name,
        "noise_eta": eta,
        "seed": seed,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "runs": [
            run_one("full_ft", model_name, train_ds, val_ds, test_ds, val_noisy, test_clean, seed=seed),
            run_one("lora", model_name, train_ds, val_ds, test_ds, val_noisy, test_clean, seed=seed),
        ],
    }
    out_path = Path("results/smoke/baseline1_smoke.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
