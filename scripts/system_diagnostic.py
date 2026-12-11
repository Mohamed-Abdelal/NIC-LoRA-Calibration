"""Phase 0 system diagnostic: OS, Python, CPU, RAM, disk, GPU/CUDA, key packages.

Usage:  python scripts/system_diagnostic.py [--out results/system/diagnostic.json]
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _ram_gb() -> float | None:
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / 1e9, 2)
    except ImportError:
        pass
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return round(stat.ullTotalPhys / 1e9, 2)
    return None


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=30)
            if out.stdout.strip():
                return out.stdout.strip()
        except Exception:
            pass
    return platform.processor()


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/system/diagnostic.json")
    args = ap.parse_args()

    info: dict = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "virtualenv": os.environ.get("VIRTUAL_ENV"),
        "cpu": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 1e9, 1),
        "tools": {t: shutil.which(t) for t in
                  ["git", "pdflatex", "bibtex", "latexmk", "tectonic", "conda", "nvidia-smi"]},
        "packages": {p: _pkg_version(p) for p in
                     ["torch", "torchvision", "transformers", "datasets", "peft", "numpy",
                      "pandas", "sklearn", "scipy", "matplotlib", "yaml", "optuna"]},
    }

    try:
        import torch

        gpu: dict = {"cuda_available": torch.cuda.is_available(),
                     "torch_cuda_build": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()}
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu.update({
                "name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "multiprocessors": props.multi_processor_count,
                "bf16_supported": torch.cuda.is_bf16_supported(),
            })
            # Sanity kernel to prove the GPU actually executes work.
            a = torch.randn(1024, 1024, device="cuda")
            gpu["matmul_ok"] = bool(torch.isfinite(a @ a).all().item())
        info["gpu"] = gpu
    except Exception as exc:  # pragma: no cover
        info["gpu"] = {"error": repr(exc)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
