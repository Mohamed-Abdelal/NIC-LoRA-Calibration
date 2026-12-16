"""Shared utilities: deterministic seeding, Blackwell/Ampere speedups, atomic fsync JSON/CSV I/O.

Note: PyTorch is imported lazily inside GPU/seeding functions so CPU-only analysis scripts
(`src/eval.py`, `scripts/make_tables.py`, `scripts/make_figures.py`) start instantaneously.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def seed_everything(seed: int, deterministic_cudnn: bool = True) -> None:
    """Fix all Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def enable_gpu_speedups() -> None:
    """Enable Blackwell/Ampere TF32 tensor-core speedups safely."""
    import torch

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def select_amp_dtype(prefer_amp: bool = True, model_name: str | None = None):
    """Auto-select bf16 on Blackwell/Ampere/Ada (G4/A100/L4), fp16 fallback on older GPUs (T4).

    Forces pure fp32 (None) for DeBERTa-v3 backbones whose disentangled attention overflows in bf16/fp16.
    """
    if model_name and "deberta" in model_name.lower():
        return None
    if not prefer_amp:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def default_num_workers() -> int:
    """Use 2 persistent DataLoader workers on Linux/Colab; 0 on Windows to avoid spawn overhead."""
    return 0 if platform.system() == "Windows" else 2


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Any, path: str | Path) -> Path:
    """Disconnect-proof atomic JSON write: write .tmp -> flush + fsync -> os.replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    payload = json.dumps(data, indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    return out


def is_valid_json_file(path: str | Path) -> bool:
    """Return True iff path exists, is non-empty, and parses cleanly as JSON."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        json.loads(p.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def append_csv_row(row: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    exists = out.exists() and out.stat().st_size > 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
    return out


def get_device_info() -> dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "gpu_name": torch.cuda.get_device_name(0),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "total_vram_gb": round(props.total_memory / 1e9, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "cpu_count": int(os.cpu_count() or 1),
        }
    return {
        "device": "cpu",
        "gpu_name": None,
        "bf16_supported": False,
        "total_vram_gb": 0.0,
        "compute_capability": None,
        "cpu_count": int(os.cpu_count() or 1),
    }
