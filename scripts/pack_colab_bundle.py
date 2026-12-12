"""Pack a lightweight, clean upload bundle (`dist/colab_bundle.zip`) for Google Colab.

Includes ONLY:
  - src/
  - configs/
  - scripts/
  - data/splits/
  - requirements-colab.txt

Excludes `.venv/`, `.git/`, PDFs, checkpoints, `__pycache__/`, and `results/`.

Usage: python scripts/pack_colab_bundle.py [--out dist/colab_bundle.zip]
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src", "configs", "scripts", "data/splits"]
INCLUDE_FILES = ["requirements-colab.txt"]
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pdf"}


def pack_bundle(out_path: str | Path = "dist/colab_bundle.zip") -> dict[str, object]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    files_added: list[str] = []
    raw_bytes = 0

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel_file in INCLUDE_FILES:
            src_p = REPO_ROOT / rel_file
            if not src_p.exists():
                raise FileNotFoundError(f"Missing required file for bundle: {src_p}")
            zf.write(src_p, arcname=rel_file)
            files_added.append(rel_file)
            raw_bytes += src_p.stat().st_size

        for rel_dir in INCLUDE_DIRS:
            dir_p = REPO_ROOT / rel_dir
            if not dir_p.exists():
                raise FileNotFoundError(f"Missing required directory for bundle: {dir_p}")
            for p in sorted(dir_p.rglob("*")):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.name == ".gitkeep":
                    continue
                if p.suffix.lower() in FORBIDDEN_SUFFIXES:
                    raise RuntimeError(f"Forbidden artifact inside bundle source tree: {p}")
                arc = p.relative_to(REPO_ROOT).as_posix()
                zf.write(p, arcname=arc)
                files_added.append(arc)
                raw_bytes += p.stat().st_size

    zip_bytes = out.stat().st_size
    info = {
        "bundle_path": str(out),
        "n_files": len(files_added),
        "raw_kb": round(raw_bytes / 1024.0, 2),
        "zip_kb": round(zip_bytes / 1024.0, 2),
        "zip_mb": round(zip_bytes / (1024.0 * 1024.0), 3),
        "files": files_added,
    }
    print(
        f"Packed {info['n_files']} files -> {out} "
        f"(raw={info['raw_kb']} KB, zip={info['zip_kb']} KB / {info['zip_mb']} MB)"
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Build lightweight Colab upload zip.")
    ap.add_argument("--out", default="dist/colab_bundle.zip")
    args = ap.parse_args()
    pack_bundle(args.out)


if __name__ == "__main__":
    main()
