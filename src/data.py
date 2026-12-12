"""Deterministic dataset loading, zero-overlap split freezing, and label-noise injection.

Datasets:
  - sst2    : SetFit/sst2 (K=2, sentence-level SST-2; Socher et al., 2013)
  - ag_news : fancyzhx/ag_news (K=4, topic classification; Zhang et al., 2015)
  - imdb    : stanfordnlp/imdb (K=2, OOD shift test set only for RQ3; Maas et al., 2011)

Frozen split indices and per-seed noisy label vectors are stored in `data/splits/`
before any training runs. Test labels are NEVER corrupted and test split access is
blocked unless `allow_test=True`.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import TensorDataset
from transformers import PreTrainedTokenizerBase

from src.utils import save_json

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
TUNING_SEED = 100
NOISE_SPECS: list[tuple[str, str, float]] = [
    ("clean", "symmetric", 0.0),
    ("sym_0.1", "symmetric", 0.1),
    ("sym_0.2", "symmetric", 0.2),
    ("sym_0.3", "symmetric", 0.3),
    ("asym_0.3", "asymmetric", 0.3),
]

DATASET_META: dict[str, dict[str, Any]] = {
    "sst2": {
        "hf_id": "SetFit/sst2",
        "num_classes": 2,
        "text_col": "text",
        "label_col": "label",
        "class_names": ["negative", "positive"],
        "license": "Unknown/Research (Stanford Sentiment Treebank, Socher et al., EMNLP 2013; CC0/academic redistribution via SetFit)",
        "citation_key": "socher2013sst",
    },
    "ag_news": {
        "hf_id": "fancyzhx/ag_news",
        "num_classes": 4,
        "text_col": "text",
        "label_col": "label",
        "class_names": ["World", "Sports", "Business", "Sci/Tech"],
        "license": "Non-commercial research use (AG's Corpus of News Articles, Zhang et al., NeurIPS 2015)",
        "citation_key": "zhang2015charcnn",
    },
    "imdb": {
        "hf_id": "stanfordnlp/imdb",
        "num_classes": 2,
        "text_col": "text",
        "label_col": "label",
        "class_names": ["negative", "positive"],
        "license": "Non-commercial research use (Large Movie Review Dataset, Maas et al., ACL 2011)",
        "citation_key": "maas2011imdb",
    },
}


def normalize_text(text: str) -> str:
    """Canonical normalization for strict cross-split leakage detection."""
    t = text.lower().strip()
    t = re.sub(r"\s+", " ", t)
    return t


def build_transition_matrix(num_classes: int, noise_type: str, eta: float) -> np.ndarray:
    """Construct ground-truth class-conditional noise transition matrix T_{ij} = P(y_tilde=j | y=i)."""
    if eta < 0.0 or eta >= 1.0:
        raise ValueError(f"eta must be in [0, 1), got {eta}")
    if eta == 0.0:
        return np.eye(num_classes, dtype=np.float64)

    if noise_type == "symmetric":
        if eta >= (num_classes - 1) / num_classes:
            raise ValueError(f"Symmetric eta={eta} violates eta < (K-1)/K for K={num_classes}")
        off = eta / (num_classes - 1)
        T = np.full((num_classes, num_classes), off, dtype=np.float64)
        np.fill_diagonal(T, 1.0 - eta)
        return T

    if noise_type == "asymmetric":
        T = np.eye(num_classes, dtype=np.float64)
        if num_classes == 2:
            # Asymmetric binary: positive (1) flips to negative (0) with prob eta; negative stays clean
            T[1, 1] = 1.0 - eta
            T[1, 0] = eta
        elif num_classes == 4:
            # Semantically adjacent AG News flips: World(0)->Business(2), Sports(1)->World(0),
            # Business(2)->Sci/Tech(3), Sci/Tech(3)->Business(2); strictly diagonally dominant for eta < 0.5
            flip_map = {0: 2, 1: 0, 2: 3, 3: 2}
            for src, dst in flip_map.items():
                T[src, src] = 1.0 - eta
                T[src, dst] = eta
        else:
            for c in range(num_classes):
                T[c, c] = 1.0 - eta
                T[c, (c + 1) % num_classes] = eta
        return T

    raise ValueError(f"Unknown noise_type: {noise_type}")


def inject_label_noise(
    clean_labels: np.ndarray,
    transition_matrix: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Sample noisy labels y_tilde ~ Categorical(T[y_i, :]) deterministically."""
    rng = np.random.default_rng(seed)
    K = transition_matrix.shape[0]
    noisy = np.empty_like(clean_labels)
    for i, y in enumerate(clean_labels):
        probs = transition_matrix[int(y)]
        noisy[i] = int(rng.choice(K, p=probs))
    return noisy


def _dedup_against(
    texts: list[str],
    forbidden_norm: set[str],
    dedup_internal: bool = True,
) -> list[int]:
    """Return indices of texts whose normalized form is not in forbidden_norm (and optionally unique)."""
    kept: list[int] = []
    seen = set(forbidden_norm)
    for idx, t in enumerate(texts):
        nt = normalize_text(t)
        if nt in seen:
            continue
        kept.append(idx)
        if dedup_internal:
            seen.add(nt)
    return kept


def _stratified_subsample(indices: list[int], labels: np.ndarray, n_target: int, seed: int) -> list[int]:
    if len(indices) <= n_target:
        return list(indices)
    sub_y = labels[indices]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_target, random_state=seed)
    pick, _ = next(sss.split(np.zeros(len(indices)), sub_y))
    return [indices[int(i)] for i in sorted(pick)]


def build_and_save_splits(
    splits_dir: str | Path = "data/splits",
    ag_train_size: int = 20000,
    ag_val_size: int = 2000,
    imdb_test_size: int = 2000,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Download datasets, enforce strict zero cross-split text overlap, and freeze splits + noisy labels."""
    root = Path(splits_dir)
    root.mkdir(parents=True, exist_ok=True)
    all_seeds = sorted(set((seeds or DEFAULT_SEEDS) + [TUNING_SEED]))
    manifest: dict[str, Any] = {"seeds": all_seeds, "noise_specs": {}, "datasets": {}}

    # ---- 1. SST-2 (SetFit/sst2) ----
    sst = load_dataset(DATASET_META["sst2"]["hf_id"])
    sst_te_texts = list(sst["test"]["text"])
    sst_te_labels = np.array(sst["test"]["label"], dtype=np.int64)
    sst_te_norm = {normalize_text(t) for t in sst_te_texts}

    sst_va_texts = list(sst["validation"]["text"])
    sst_va_labels = np.array(sst["validation"]["label"], dtype=np.int64)
    sst_va_idx = _dedup_against(sst_va_texts, sst_te_norm, dedup_internal=True)
    sst_va_norm = {normalize_text(sst_va_texts[i]) for i in sst_va_idx}

    sst_tr_texts = list(sst["train"]["text"])
    sst_tr_labels = np.array(sst["train"]["label"], dtype=np.int64)
    sst_tr_idx = _dedup_against(sst_tr_texts, sst_te_norm | sst_va_norm, dedup_internal=True)

    _save_dataset_split_artifacts(
        root / "sst2",
        train_idx=sst_tr_idx,
        val_idx=sst_va_idx,
        test_idx=list(range(len(sst_te_texts))),
        train_clean=sst_tr_labels[sst_tr_idx],
        val_clean=sst_va_labels[sst_va_idx],
        test_clean=sst_te_labels,
        num_classes=2,
        seeds=all_seeds,
    )
    manifest["datasets"]["sst2"] = {
        **DATASET_META["sst2"],
        "raw_sizes": {k: len(sst[k]) for k in ("train", "validation", "test")},
        "frozen_sizes": {"train": len(sst_tr_idx), "validation": len(sst_va_idx), "test": len(sst_te_texts)},
        "dedup_removed": {
            "train": len(sst_tr_texts) - len(sst_tr_idx),
            "validation": len(sst_va_texts) - len(sst_va_idx),
        },
        "hf_card_license": getattr(sst["train"].info, "license", "") or "unspecified-in-card",
    }

    # ---- 2. AG News (fancyzhx/ag_news) ----
    ag = load_dataset(DATASET_META["ag_news"]["hf_id"])
    ag_te_texts = list(ag["test"]["text"])
    ag_te_labels = np.array(ag["test"]["label"], dtype=np.int64)
    ag_te_norm = {normalize_text(t) for t in ag_te_texts}

    ag_tr_texts = list(ag["train"]["text"])
    ag_tr_labels = np.array(ag["train"]["label"], dtype=np.int64)
    ag_clean_pool = _dedup_against(ag_tr_texts, ag_te_norm, dedup_internal=True)
    pool_y = ag_tr_labels[ag_clean_pool]

    sss = StratifiedShuffleSplit(
        n_splits=1,
        train_size=ag_train_size,
        test_size=ag_val_size,
        random_state=42,
    )
    tr_rel, va_rel = next(sss.split(np.zeros(len(ag_clean_pool)), pool_y))
    ag_tr_idx = sorted(ag_clean_pool[int(i)] for i in tr_rel)
    ag_va_idx = sorted(ag_clean_pool[int(i)] for i in va_rel)

    _save_dataset_split_artifacts(
        root / "ag_news",
        train_idx=ag_tr_idx,
        val_idx=ag_va_idx,
        test_idx=list(range(len(ag_te_texts))),
        train_clean=ag_tr_labels[ag_tr_idx],
        val_clean=ag_tr_labels[ag_va_idx],
        test_clean=ag_te_labels,
        num_classes=4,
        seeds=all_seeds,
    )
    manifest["datasets"]["ag_news"] = {
        **DATASET_META["ag_news"],
        "raw_sizes": {k: len(ag[k]) for k in ("train", "test")},
        "frozen_sizes": {"train": len(ag_tr_idx), "validation": len(ag_va_idx), "test": len(ag_te_texts)},
        "dedup_pool_size": len(ag_clean_pool),
        "hf_card_license": getattr(ag["train"].info, "license", "") or "unspecified-in-card",
    }

    # ---- 3. IMDb (stanfordnlp/imdb) — OOD test only for RQ3 ----
    imdb = load_dataset(DATASET_META["imdb"]["hf_id"])
    imdb_te_texts = list(imdb["test"]["text"])
    imdb_te_labels = np.array(imdb["test"]["label"], dtype=np.int64)
    sst_all_norm = sst_te_norm | sst_va_norm | {normalize_text(sst_tr_texts[i]) for i in sst_tr_idx}
    imdb_pool = _dedup_against(imdb_te_texts, sst_all_norm, dedup_internal=True)
    imdb_te_idx = _stratified_subsample(imdb_pool, imdb_te_labels, imdb_test_size, seed=42)

    imdb_dir = root / "imdb"
    imdb_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        imdb_dir / "indices.npz",
        test_idx=np.array(imdb_te_idx, dtype=np.int64),
        test_clean=imdb_te_labels[imdb_te_idx],
    )
    manifest["datasets"]["imdb"] = {
        **DATASET_META["imdb"],
        "raw_sizes": {"test": len(imdb_te_texts)},
        "frozen_sizes": {"test": len(imdb_te_idx)},
        "role": "OOD shift test only (RQ3, SST-2 -> IMDb); never used for training or tuning",
        "hf_card_license": getattr(imdb["test"].info, "license", "") or "unspecified-in-card",
    }

    for name, ntype, eta in NOISE_SPECS:
        manifest["noise_specs"][name] = {
            "noise_type": ntype,
            "eta": eta,
            "T_k2": build_transition_matrix(2, ntype, eta).tolist(),
            "T_k4": build_transition_matrix(4, ntype, eta).tolist(),
        }

    save_json(manifest, root / "dataset_manifest.json")
    return manifest


def _save_dataset_split_artifacts(
    out_dir: Path,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    train_clean: np.ndarray,
    val_clean: np.ndarray,
    test_clean: np.ndarray,
    num_classes: int,
    seeds: list[int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "indices.npz",
        train_idx=np.array(train_idx, dtype=np.int64),
        val_idx=np.array(val_idx, dtype=np.int64),
        test_idx=np.array(test_idx, dtype=np.int64),
        train_clean=train_clean.astype(np.int64),
        val_clean=val_clean.astype(np.int64),
        test_clean=test_clean.astype(np.int64),
    )
    noise_arrays: dict[str, np.ndarray] = {}
    for noise_name, noise_type, eta in NOISE_SPECS:
        T = build_transition_matrix(num_classes, noise_type, eta)
        for seed in seeds:
            # Distinct deterministic noise seeds for train vs val
            tr_noisy = inject_label_noise(train_clean, T, seed=seed * 1000 + 1)
            va_noisy = inject_label_noise(val_clean, T, seed=seed * 1000 + 2)
            noise_arrays[f"{noise_name}_s{seed}_train"] = tr_noisy.astype(np.int64)
            noise_arrays[f"{noise_name}_s{seed}_val"] = va_noisy.astype(np.int64)
    np.savez_compressed(out_dir / "noisy_labels.npz", **noise_arrays)


@dataclass
class LoadedSplits:
    dataset_name: str
    num_classes: int
    noise_name: str
    true_T: np.ndarray
    train_texts: list[str]
    train_noisy: np.ndarray
    train_clean: np.ndarray
    val_texts: list[str]
    val_noisy: np.ndarray
    val_clean: np.ndarray
    test_texts: list[str] | None = None
    test_clean: np.ndarray | None = None


def load_frozen_splits(
    dataset_name: str,
    noise_name: str = "sym_0.2",
    seed: int = 42,
    splits_dir: str | Path = "data/splits",
    allow_test: bool = False,
    max_train: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
) -> LoadedSplits:
    """Load frozen splits and noisy labels. Test split is blocked unless allow_test=True."""
    if dataset_name not in ("sst2", "ag_news"):
        raise ValueError(f"Primary dataset must be 'sst2' or 'ag_news', got {dataset_name}")
    spec_map = {name: (ntype, eta) for name, ntype, eta in NOISE_SPECS}
    if noise_name not in spec_map:
        raise ValueError(f"Unknown noise_name '{noise_name}'; choices: {list(spec_map)}")

    meta = DATASET_META[dataset_name]
    K = int(meta["num_classes"])
    ntype, eta = spec_map[noise_name]
    true_T = build_transition_matrix(K, ntype, eta)

    dpath = Path(splits_dir) / dataset_name
    idx_data = np.load(dpath / "indices.npz")
    noise_data = np.load(dpath / "noisy_labels.npz")

    train_idx = idx_data["train_idx"].tolist()
    val_idx = idx_data["val_idx"].tolist()
    train_clean = idx_data["train_clean"]
    val_clean = idx_data["val_clean"]

    tr_key = f"{noise_name}_s{seed}_train"
    va_key = f"{noise_name}_s{seed}_val"
    if tr_key in noise_data and va_key in noise_data:
        train_noisy = noise_data[tr_key]
        val_noisy = noise_data[va_key]
    else:
        train_noisy = inject_label_noise(train_clean, true_T, seed=seed * 1000 + 1)
        val_noisy = inject_label_noise(val_clean, true_T, seed=seed * 1000 + 2)

    raw = load_dataset(meta["hf_id"])
    raw_tr_split = raw["train"]
    raw_va_split = raw["validation"] if dataset_name == "sst2" else raw["train"]

    train_texts = [raw_tr_split[i]["text"] for i in train_idx]
    val_texts = [raw_va_split[i]["text"] for i in val_idx]

    if max_train is not None:
        train_texts = train_texts[:max_train]
        train_noisy = train_noisy[:max_train]
        train_clean = train_clean[:max_train]
    if max_val is not None:
        val_texts = val_texts[:max_val]
        val_noisy = val_noisy[:max_val]
        val_clean = val_clean[:max_val]

    test_texts, test_clean = None, None
    if allow_test:
        test_idx = idx_data["test_idx"].tolist()
        test_clean = idx_data["test_clean"]
        raw_te = raw["test"]
        test_texts = [raw_te[i]["text"] for i in test_idx]
        if max_test is not None:
            test_texts = test_texts[:max_test]
            test_clean = test_clean[:max_test]

    return LoadedSplits(
        dataset_name=dataset_name,
        num_classes=K,
        noise_name=noise_name,
        true_T=true_T,
        train_texts=train_texts,
        train_noisy=train_noisy,
        train_clean=train_clean,
        val_texts=val_texts,
        val_noisy=val_noisy,
        val_clean=val_clean,
        test_texts=test_texts,
        test_clean=test_clean,
    )


def load_ood_imdb_test(
    splits_dir: str | Path = "data/splits",
    allow_test: bool = False,
    max_test: int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Load frozen IMDb OOD test split (RQ3 only)."""
    if not allow_test:
        raise RuntimeError("IMDb OOD test split access forbidden without allow_test=True")
    dpath = Path(splits_dir) / "imdb" / "indices.npz"
    idx_data = np.load(dpath)
    test_idx = idx_data["test_idx"].tolist()
    test_clean = idx_data["test_clean"]
    raw = load_dataset(DATASET_META["imdb"]["hf_id"])["test"]
    texts = [raw[i]["text"] for i in test_idx]
    if max_test is not None:
        texts = texts[:max_test]
        test_clean = test_clean[:max_test]
    return texts, test_clean


def tokenize_to_tensor_dataset(
    texts: list[str],
    labels: np.ndarray,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
) -> TensorDataset:
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and freeze zero-overlap splits & noisy labels.")
    ap.add_argument("--splits-dir", default="data/splits")
    args = ap.parse_args()
    manifest = build_and_save_splits(args.splits_dir)
    for ds_name, info in manifest["datasets"].items():
        print(f"{ds_name:10s} frozen={info['frozen_sizes']} license={info['license']}")


if __name__ == "__main__":
    main()
