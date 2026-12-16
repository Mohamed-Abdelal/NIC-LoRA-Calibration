"""Unified deterministic training, validation-checkpoint selection, and evaluation pipeline.

Hardware optimizations & guardrails:
  - Enables Blackwell/Ampere TF32 matmuls (`allow_tf32=True`, `set_float32_matmul_precision("high")`).
  - Auto-selects `bf16` when supported (G4/A100/L4), with automatic `fp16` + GradScaler fallback.
  - Uses `DataLoader(num_workers=2, pin_memory=True, persistent_workers=True)` on Linux/Colab.
  - NEVER saves large model checkpoints; writes only compact JSON metrics and `.npz` logits atomically.
  - Test split is NEVER accessed when `allow_test=False` (used during all tuning and pilot runs).

Usage:
  python -m src.train --config configs/sst2_lora_ce.yaml --noise sym_0.2 --seed 42
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.calibration import (
    compute_memorization_rate,
    estimate_transition_matrix,
    evaluate_all_calibrators,
    softmax_np,
)
from src.data import (
    load_frozen_splits,
    load_ood_imdb_test,
    tokenize_to_tensor_dataset,
)
from src.methods import compute_training_loss, transition_tensor
from src.models import build_classifier
from src.utils import (
    append_csv_row,
    default_num_workers,
    enable_gpu_speedups,
    get_device_info,
    load_yaml,
    save_json,
    seed_everything,
    select_amp_dtype,
)


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda" and amp_dtype is not None
    for ids, mask, _ in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=mask).logits
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _snapshot_trainable(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def _restore_trainable(model: torch.nn.Module, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in snap:
                v.copy_(snap[k].to(v.device))


def _make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
    seed: int | None = None,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    if shuffle and seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, **kwargs)


def run_training(
    cfg: dict[str, Any],
    noise_name: str | None = None,
    seed: int = 42,
    allow_test: bool = True,
    out_dir: str | Path | None = None,
    splits_dir: str | Path = "data/splits",
    save_logits: bool = True,
    include_val_pilot_eval: bool = False,
) -> dict[str, Any]:
    """Execute one training run with fixed seed, returning structured results dictionary."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    enable_gpu_speedups()
    seed_everything(seed, deterministic_cudnn=True)

    dataset_name = str(cfg["dataset"])
    model_name = str(cfg["model_name"])
    adapter_mode = str(cfg.get("adapter_mode", "lora"))
    lora_r = int(cfg.get("lora_r", 8)) if adapter_mode == "lora" else None
    lora_alpha = cfg.get("lora_alpha", None)
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    loss_name = str(cfg.get("loss_name", "ce"))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    gce_q = float(cfg.get("gce_q", 0.7))
    anchor_quantile = float(cfg.get("anchor_quantile", 0.95))
    max_length = int(cfg.get("max_length", 128))
    batch_size = int(cfg.get("batch_size", 32))
    eval_batch_size = int(cfg.get("eval_batch_size", 64))
    epochs = int(cfg.get("epochs", 4))
    lr = float(cfg.get("lr", 3e-4 if adapter_mode == "lora" else 2e-5))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
    prefer_amp = bool(cfg.get("bf16", True))
    num_workers = int(cfg.get("num_workers", default_num_workers()))
    eval_ood_imdb = bool(cfg.get("eval_ood_imdb", False)) and allow_test and dataset_name == "sst2"
    noise = noise_name or str(cfg.get("noise_name", "sym_0.2"))

    splits = load_frozen_splits(
        dataset_name=dataset_name,
        noise_name=noise,
        seed=seed,
        splits_dir=splits_dir,
        allow_test=allow_test,
        max_train=cfg.get("max_train"),
        max_val=cfg.get("max_val"),
        max_test=cfg.get("max_test"),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds = tokenize_to_tensor_dataset(splits.train_texts, splits.train_noisy, tokenizer, max_length)
    val_ds = tokenize_to_tensor_dataset(splits.val_texts, splits.val_noisy, tokenizer, max_length)

    dev_info = get_device_info()
    device = torch.device(dev_info["device"])
    amp_dtype = select_amp_dtype(prefer_amp=prefer_amp, model_name=model_name)
    use_amp = device.type == "cuda" and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    train_loader = _make_loader(train_ds, batch_size, True, device, num_workers, seed=seed)
    train_eval_loader = _make_loader(train_ds, eval_batch_size, False, device, num_workers)
    val_loader = _make_loader(val_ds, eval_batch_size, False, device, num_workers)

    model, param_stats = build_classifier(
        model_name=model_name,
        num_classes=splits.num_classes,
        adapter_mode=adapter_mode,
        lora_r=lora_r if lora_r is not None else 8,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    best_val_noisy_acc = -1.0
    best_epoch = 0
    best_snap: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, float]] = []
    train_T_tensor: torch.Tensor | None = None
    if loss_name == "forward" and bool(cfg.get("oracle_train_T", False)):
        train_T_tensor = transition_tensor(splits.true_T, device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        step_loss_name = "ce" if (loss_name == "forward" and train_T_tensor is None) else loss_name

        for ids, mask, y in train_loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = compute_training_loss(
                    logits,
                    y,
                    loss_name=step_loss_name,
                    label_smoothing=label_smoothing,
                    gce_q=gce_q,
                    transition_matrix=train_T_tensor,
                    lora_r=lora_r,
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1

        val_logits_ep = predict_logits(model, val_loader, device, amp_dtype=amp_dtype)
        val_preds_ep = val_logits_ep.argmax(axis=1)
        val_noisy_acc = float((val_preds_ep == splits.val_noisy).mean())
        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_batches, 1), 5),
            "val_noisy_acc": round(val_noisy_acc, 5),
        })

        if val_noisy_acc > best_val_noisy_acc:
            best_val_noisy_acc = val_noisy_acc
            best_epoch = epoch
            best_snap = _snapshot_trainable(model)

        if loss_name == "forward" and train_T_tensor is None and epoch == 1:
            T_est, _, _ = estimate_transition_matrix(
                softmax_np(val_logits_ep), quantile=anchor_quantile, symmetric=True
            )
            train_T_tensor = transition_tensor(T_est, device)

    if best_snap is not None:
        _restore_trainable(model, best_snap)

    val_logits = predict_logits(model, val_loader, device, amp_dtype=amp_dtype)
    train_logits = predict_logits(model, train_eval_loader, device, amp_dtype=amp_dtype)
    mem_stats = compute_memorization_rate(softmax_np(train_logits), splits.train_noisy, splits.train_clean)

    result: dict[str, Any] = {
        "experiment_id": cfg.get("experiment_id", f"{dataset_name}_{adapter_mode}_{loss_name}"),
        "dataset": dataset_name,
        "noise_name": noise,
        "seed": int(seed),
        "test_set_accessed": bool(allow_test),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "config": cfg,
        "model_stats": param_stats,
        "device_info": dev_info,
        "best_epoch": int(best_epoch),
        "best_val_noisy_acc": float(best_val_noisy_acc),
        "epoch_history": epoch_history,
        "memorization": mem_stats,
    }

    if include_val_pilot_eval:
        # Validation-only pilot diagnostic (fits calibrators on first half of val_noisy,
        # evaluates on second half's val_clean — ZERO test-set access).
        half = len(val_logits) // 2
        result["val_pilot_calibration"] = evaluate_all_calibrators(
            val_logits=val_logits[:half],
            val_noisy_labels=splits.val_noisy[:half],
            test_logits=val_logits[half:],
            test_clean_labels=splits.val_clean[half:],
            true_T=splits.true_T,
            val_clean_labels=splits.val_clean[:half],
            anchor_quantile=anchor_quantile,
            include_bins=False,
        )

    saved_arrays: dict[str, np.ndarray] = {
        "val_logits": val_logits.astype(np.float32),
        "val_noisy": splits.val_noisy.astype(np.int64),
        "val_clean": splits.val_clean.astype(np.int64),
    }

    if allow_test:
        assert splits.test_texts is not None and splits.test_clean is not None
        test_ds = tokenize_to_tensor_dataset(splits.test_texts, splits.test_clean, tokenizer, max_length)
        test_loader = _make_loader(test_ds, eval_batch_size, False, device, num_workers)
        test_logits = predict_logits(model, test_loader, device, amp_dtype=amp_dtype)
        result["test_calibration"] = evaluate_all_calibrators(
            val_logits=val_logits,
            val_noisy_labels=splits.val_noisy,
            test_logits=test_logits,
            test_clean_labels=splits.test_clean,
            true_T=splits.true_T,
            val_clean_labels=splits.val_clean,
            anchor_quantile=anchor_quantile,
            include_bins=True,
        )
        saved_arrays["test_logits"] = test_logits.astype(np.float32)
        saved_arrays["test_clean"] = splits.test_clean.astype(np.int64)

        if eval_ood_imdb:
            ood_texts, ood_clean = load_ood_imdb_test(
                splits_dir=splits_dir, allow_test=True, max_test=cfg.get("max_ood_test")
            )
            ood_ds = tokenize_to_tensor_dataset(ood_texts, ood_clean, tokenizer, max_length)
            ood_loader = _make_loader(ood_ds, eval_batch_size, False, device, num_workers)
            ood_logits = predict_logits(model, ood_loader, device, amp_dtype=amp_dtype)
            result["ood_imdb_calibration"] = evaluate_all_calibrators(
                val_logits=val_logits,
                val_noisy_labels=splits.val_noisy,
                test_logits=ood_logits,
                test_clean_labels=ood_clean,
                true_T=splits.true_T,
                val_clean_labels=splits.val_clean,
                anchor_quantile=anchor_quantile,
                include_bins=True,
            )
            saved_arrays["ood_logits"] = ood_logits.astype(np.float32)
            saved_arrays["ood_clean"] = ood_clean.astype(np.int64)

    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0
    )
    result["runtime_sec"] = round(elapsed, 2)
    result["peak_vram_gb"] = peak_vram_gb

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_json(result, out_path / "metrics.json")
        if save_logits:
            _save_npz_atomic(out_path / "logits.npz", saved_arrays)
        if allow_test and "test_calibration" in result:
            cal = result["test_calibration"]["methods"]
            append_csv_row(
                {
                    "experiment_id": result["experiment_id"],
                    "dataset": dataset_name,
                    "noise": noise,
                    "seed": seed,
                    "adapter_mode": adapter_mode,
                    "lora_r": lora_r if lora_r is not None else -1,
                    "loss_name": loss_name,
                    "gpu_name": dev_info.get("gpu_name") or "cpu",
                    "acc": round(cal["uncal"]["accuracy"], 4),
                    "ece_uncal": round(cal["uncal"]["ece_15"], 4),
                    "ece_vanilla_ts": round(cal["vanilla_ts"]["ece_15"], 4),
                    "ece_joint_trans_ts": round(cal["joint_trans_ts"]["ece_15"], 4),
                    "ece_direct_inv_sym": round(cal["direct_inv_sym"]["ece_15"], 4),
                    "ece_nic_sym": round(cal["nic_sym"]["ece_15"], 4),
                    "ece_nic_full": round(cal["nic_full"]["ece_15"], 4),
                    "gap_uncal": round(cal["uncal"]["signed_gap"], 4),
                    "gap_nic_sym": round(cal["nic_sym"]["signed_gap"], 4),
                    "mem_rate": round(mem_stats["noise_memorization_rate"], 4),
                    "runtime_sec": result["runtime_sec"],
                    "peak_vram_gb": peak_vram_gb,
                },
                out_path.parent / "runs_summary.csv",
            )

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a single NIC-LoRA / baseline experiment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--no-test", action="store_true", help="Disable test evaluation (validation only)")
    ap.add_argument("--val-pilot", action="store_true", help="Include validation-only 2-fold pilot eval")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    noise = args.noise or cfg.get("noise_name", "sym_0.2")
    exp_id = cfg.get("experiment_id", Path(args.config).stem)
    out_dir = args.out_dir or f"results/final/{exp_id}/{noise}/seed_{args.seed}"
    res = run_training(
        cfg,
        noise_name=noise,
        seed=args.seed,
        allow_test=not args.no_test,
        out_dir=out_dir,
        splits_dir=args.splits_dir,
        include_val_pilot_eval=args.val_pilot,
    )
    print(
        f"[DONE] {exp_id} noise={noise} seed={args.seed} "
        f"val_noisy_acc={res['best_val_noisy_acc']:.4f} time={res['runtime_sec']}s"
    )


if __name__ == "__main__":
    main()
