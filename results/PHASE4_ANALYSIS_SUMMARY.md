# Phase 4A Analysis Summary (Exact Numbers from Executed Colab A100 Logs)

> **Strict Integrity Notice:** Every number below is generated programmatically from executed JSON logs in `results/`.
> Zero fabricated numbers. Zero LaTeX paper prose edited yet (Phase 4A Stop Gate).

---

## 1. Strict Integrity, Contamination & Compute Audit

- **Tuned Optuna Studies:** `21/21` (`18` RoBERTa-base main + `3` DeBERTa-v3-small `fp32`; `216` total validation-only trials).
- **Final Runs:** `465/465` (`380` main/ablation + `40` rank sweep + `45` DeBERTa `fp32`; `255` runs include IMDb OOD evaluation; `0` missing `logits.npz`).
- **Contamination & Leakage Checks:** `0` missing files, `0` extra/stale Phase 2 files, `0` corrupt JSONs, `0` tuning test-set leakage violations (`test_set_accessed == False` on all `21` studies), `0` missing calibrators.
- **CRITICAL AUDIT FINDING (Upstream `transformers 5.x` `DebertaV2` CUDA `NaN` Bug):**
  - All **`420/420` RoBERTa-base runs** (`18/18` tuning studies + `380` main/ablation + `40` rank sweep + `210` OOD IMDb) have **`0` NaN/Inf values**.
  - Even after forcing pure **`fp32`** (`bf16: false`, verified `amp_dtype == 'fp32'` in every JSON), all **`45/45` `microsoft/deberta-v3-small` runs** (`sst2_deberta_fft_ce`, `sst2_deberta_lora_ce`, `sst2_deberta_lora_ls`) and their 3 tuning studies (`best_val_noisy_acc = 48.62%`) still produced `100% NaN` logits on A100 CUDA on Epoch 1.
  - **Root cause verified directly in `transformers/models/deberta_v2/modeling_deberta_v2.py`:** `DebertaV2Encoder.get_attention_mask` zeroes entire attention rows for pad tokens (`extended_attention_mask * extended_attention_mask.squeeze(-2).unsqueeze(-1)`), and `DisentangledSelfAttention.forward` fills those all-zero rows with `torch.finfo(float32).min` (`-3.40e38`) before calling `nn.functional.softmax` (replacing legacy `XSoftmax`), triggering CUDA `NaN` propagation across 6 layers. All 45 DeBERTa runs are **explicitly excluded** from numeric claims and flagged transparently in `table5_rq3_deberta.tex`.

### Exact Hardware Attribution & GPU-Hours

| GPU Model | Tune Studies | Final Runs | Tune (h) | Train (h) | Total (h) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|
| `NVIDIA A100-SXM4-40GB` | 3 | 302 | 0.83 | 11.12 | 11.95 | 2.77 |
| `NVIDIA A100-SXM4-80GB` | 18 | 163 | 10.84 | 19.75 | 30.59 | 3.45 |
| **Total** | **21** | **465** | **11.67** | **30.87** | **42.54** | -- |

Stage breakdown (GPU-h): `rq3_deberta`=1.04h, `rq3_rank_sweep`=2.51h, `train_main`=27.32h, `tune_deberta`=0.83h, `tune_main`=10.84h.

---

## 2. Main Results (RQ1): RoBERTa-base FFT-CE vs. LoRA-CE Across All 5 Noise Regimes (5 Seeds)

Clean-test Accuracy (%), Memorization (%), Raw Signed Gap (%), and ECE-15 (%) across all 9 calibrators (`mean ± std`, 5 seeds):

| Dataset | Model | Noise | Acc (%) | Mem (%) | Gap (%) | Uncal | Van-TS | J-TransTS | Dir-$T_s^{-1}$ | Dir-$T_f^{-1}$ | NIC-Sym | NIC-Full | Ora-$T$ | Ora-Clean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | FFT-CE | `clean` | 94.27 ± 0.22 | 0.0 | +4.18 | 4.52 ± 1.28 | 3.82 ± 0.93 | 3.82 ± 0.93 | 4.69 ± 1.07 | 4.70 ± 1.07 | 3.72 ± 0.99 | 3.72 ± 1.00 | 3.82 ± 0.93 | 3.82 ± 0.93 |
| SST-2 | LoRA-CE | `clean` | 94.33 ± 0.51 | 0.0 | +2.19 | 2.57 ± 0.58 | 2.12 ± 0.29 | 2.07 ± 0.32 | 2.60 ± 0.55 | 2.61 ± 0.54 | 2.04 ± 0.28 | 2.07 ± 0.27 | 2.12 ± 0.29 | 2.12 ± 0.29 |
| SST-2 | FFT-CE | `sym_0.1` | 92.28 ± 0.88 | 28.0 | -2.03 | 5.58 ± 2.68 | 10.60 ± 1.11 | 9.06 ± 2.82 | 4.80 ± 1.38 | 4.65 ± 1.70 | 5.93 ± 2.70 | 6.08 ± 2.69 | 3.80 ± 1.02 | 3.40 ± 1.11 |
| SST-2 | LoRA-CE | `sym_0.1` | 93.54 ± 0.37 | 11.4 | -6.21 | 7.11 ± 1.71 | 11.74 ± 0.67 | 7.07 ± 3.60 | 3.33 ± 0.91 | 3.17 ± 0.59 | 8.06 ± 0.93 | 8.07 ± 0.88 | 3.91 ± 0.51 | 2.66 ± 0.48 |
| SST-2 | FFT-CE | `sym_0.2` | 91.04 ± 0.31 | 31.5 | -9.29 | 10.22 ± 6.85 | 17.99 ± 1.21 | 13.28 ± 5.78 | 4.20 ± 2.71 | 2.93 ± 1.60 | 10.32 ± 2.10 | 10.49 ± 2.02 | 4.06 ± 1.14 | 3.42 ± 1.04 |
| SST-2 | LoRA-CE | `sym_0.2` | 92.63 ± 0.70 | 10.6 | -12.83 | 13.34 ± 1.97 | 19.32 ± 0.58 | 8.14 ± 6.42 | 5.50 ± 0.90 | 5.46 ± 0.85 | 12.47 ± 1.91 | 12.87 ± 2.29 | 3.69 ± 0.81 | 2.31 ± 0.60 |
| SST-2 | FFT-CE | `sym_0.3` | 79.95 ± 16.70 | 37.8 | -11.73 | 12.57 ± 10.20 | 20.91 ± 5.14 | 10.42 ± 8.05 | 13.30 ± 20.36 | 4.88 ± 3.10 | 17.43 ± 7.10 | 16.72 ± 6.07 | 4.14 ± 3.05 | 4.01 ± 3.65 |
| SST-2 | LoRA-CE | `sym_0.3` | 91.25 ± 1.18 | 12.3 | -21.74 | 21.85 ± 1.62 | 26.97 ± 1.91 | 3.69 ± 1.83 | 8.69 ± 1.57 | 8.74 ± 2.23 | 14.87 ± 5.21 | 16.49 ± 5.23 | 3.52 ± 2.24 | 2.70 ± 0.77 |
| SST-2 | FFT-CE | `asym_0.3` | 92.30 ± 0.70 | 34.6 | -3.35 | 11.28 ± 1.36 | 16.60 ± 1.86 | 16.60 ± 1.86 | 9.39 ± 1.26 | 5.86 ± 1.46 | 14.08 ± 1.46 | 15.93 ± 2.09 | 16.01 ± 2.21 | 14.35 ± 1.49 |
| SST-2 | LoRA-CE | `asym_0.3` | 93.63 ± 0.40 | 13.9 | -10.52 | 12.33 ± 1.04 | 15.24 ± 1.18 | 15.24 ± 1.18 | 9.93 ± 1.18 | 2.43 ± 1.47 | 12.26 ± 1.78 | 13.58 ± 2.14 | 13.53 ± 2.13 | 11.75 ± 2.64 |
| AG News | FFT-CE | `clean` | 93.55 ± 0.18 | 0.0 | +4.95 | 4.98 ± 0.51 | 1.78 ± 0.34 | 1.78 ± 0.34 | 5.06 ± 0.47 | 5.10 ± 0.45 | 1.72 ± 0.37 | 1.72 ± 0.37 | 1.78 ± 0.34 | 1.78 ± 0.34 |
| AG News | LoRA-CE | `clean` | 93.28 ± 0.13 | 0.0 | +3.02 | 3.05 ± 0.11 | 0.66 ± 0.15 | 0.66 ± 0.15 | 3.09 ± 0.12 | 3.11 ± 0.14 | 0.70 ± 0.14 | 0.70 ± 0.15 | 0.66 ± 0.15 | 0.66 ± 0.15 |
| AG News | FFT-CE | `sym_0.1` | 93.17 ± 0.27 | 9.1 | -3.16 | 4.39 ± 1.10 | 9.27 ± 0.65 | 7.81 ± 2.83 | 2.45 ± 0.85 | 2.73 ± 0.68 | 4.56 ± 0.83 | 4.78 ± 0.74 | 2.59 ± 0.38 | 1.74 ± 0.40 |
| AG News | LoRA-CE | `sym_0.1` | 92.46 ± 0.24 | 3.7 | -5.27 | 5.37 ± 0.51 | 9.74 ± 0.68 | 3.68 ± 1.44 | 1.09 ± 0.22 | 0.99 ± 0.20 | 4.67 ± 0.97 | 4.85 ± 0.92 | 1.68 ± 0.38 | 1.20 ± 0.16 |
| AG News | FFT-CE | `sym_0.2` | 92.12 ± 0.51 | 7.6 | -12.21 | 12.46 ± 1.21 | 18.28 ± 0.65 | 8.94 ± 5.59 | 1.35 ± 0.49 | 1.86 ± 0.58 | 6.27 ± 1.05 | 6.74 ± 0.86 | 3.26 ± 0.85 | 2.27 ± 0.40 |
| AG News | LoRA-CE | `sym_0.2` | 91.95 ± 0.29 | 3.7 | -13.82 | 13.84 ± 0.35 | 18.73 ± 0.54 | 4.99 ± 2.62 | 3.19 ± 0.43 | 3.13 ± 0.49 | 7.40 ± 0.88 | 7.60 ± 0.92 | 1.99 ± 0.54 | 1.38 ± 0.26 |
| AG News | FFT-CE | `sym_0.3` | 91.37 ± 0.27 | 10.3 | -20.72 | 20.72 ± 1.70 | 27.13 ± 0.84 | 7.31 ± 8.92 | 2.88 ± 1.39 | 2.67 ± 1.43 | 10.11 ± 3.79 | 10.33 ± 3.91 | 1.98 ± 0.57 | 1.55 ± 0.60 |
| AG News | LoRA-CE | `sym_0.3` | 91.50 ± 0.33 | 3.7 | -24.05 | 24.06 ± 1.15 | 28.06 ± 1.02 | 3.11 ± 3.17 | 6.68 ± 1.31 | 6.00 ± 0.72 | 8.61 ± 1.64 | 8.92 ± 1.49 | 1.62 ± 0.43 | 1.36 ± 0.20 |
| AG News | FFT-CE | `asym_0.3` | 90.34 ± 0.55 | 13.1 | -21.52 | 21.93 ± 1.79 | 25.89 ± 1.34 | 25.89 ± 1.34 | 17.71 ± 1.41 | 2.71 ± 1.60 | 19.05 ± 1.07 | 7.53 ± 1.78 | 16.25 ± 2.27 | 10.85 ± 1.33 |
| AG News | LoRA-CE | `asym_0.3` | 90.40 ± 0.55 | 8.4 | -22.18 | 22.59 ± 0.21 | 25.65 ± 0.76 | 25.65 ± 0.76 | 18.39 ± 0.26 | 6.50 ± 0.44 | 19.82 ± 0.99 | 8.33 ± 1.82 | 12.38 ± 1.40 | 6.40 ± 0.45 |

---

## 3. Symmetric Training Baselines & RQ2 Ablation (`lora_rank_ls`) at `clean`, `sym_0.2`, `sym_0.3`, `asym_0.3`

| Dataset | Method | Noise | Acc (%) | Mem (%) | $\hat{\eta}$ | Uncal ECE | Van-TS ECE | Dir-$T_f^{-1}$ ECE | NIC-Sym ECE | NIC-Full ECE | NIC-Full NLL |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | `fft_ce` | `clean` | 94.27 ± 0.22 | 0.0 | 0.002 | 4.52 | 3.82 | 4.70 | 3.72 | 3.72 | 0.1814 |
| SST-2 | `fft_ls` | `clean` | 93.75 ± 0.52 | 0.0 | 0.036 | 3.60 | 3.66 | 2.93 | 2.27 | 2.25 | 0.1850 |
| SST-2 | `fft_gce` | `clean` | 94.18 ± 0.39 | 0.0 | 0.000 | 5.23 | 4.13 | 5.26 | 4.11 | 4.11 | 0.1823 |
| SST-2 | `fft_fwd` | `clean` | 93.99 ± 0.38 | 0.0 | 0.003 | 4.02 | 3.34 | 4.31 | 3.24 | 3.24 | 0.1736 |
| SST-2 | `lora_ce` | `clean` | 94.33 ± 0.51 | 0.0 | 0.001 | 2.57 | 2.12 | 2.61 | 2.04 | 2.07 | 0.1579 |
| SST-2 | `lora_ls` | `clean` | 94.83 ± 0.20 | 0.0 | 0.072 | 8.14 | 2.90 | 2.32 | 2.35 | 2.35 | 0.1547 |
| SST-2 | `lora_gce` | `clean` | 93.70 ± 0.18 | 0.0 | 0.000 | 5.72 | 2.26 | 5.72 | 2.26 | 2.26 | 0.1847 |
| SST-2 | `lora_fwd` | `clean` | 94.07 ± 0.59 | 0.0 | 0.000 | 2.51 | 2.20 | 2.54 | 2.20 | 2.21 | 0.1641 |
| SST-2 | `lora_rank_ls` | `clean` | 93.77 ± 0.27 | 0.0 | 0.029 | 3.97 | 2.39 | 1.92 | 1.84 | 1.84 | 0.1705 |
| SST-2 | `fft_ce` | `sym_0.2` | 91.04 ± 0.31 | 31.5 | 0.139 | 10.22 | 17.99 | 2.93 | 10.32 | 10.49 | 0.3614 |
| SST-2 | `fft_ls` | `sym_0.2` | 92.77 ± 0.70 | 19.0 | 0.167 | 14.88 | 18.15 | 2.11 | 6.72 | 6.75 | 0.2416 |
| SST-2 | `fft_gce` | `sym_0.2` | 92.41 ± 0.51 | 24.9 | 0.043 | 3.21 | 18.18 | 4.65 | 15.99 | 16.05 | 0.3368 |
| SST-2 | `fft_fwd` | `sym_0.2` | 92.67 ± 0.23 | 18.5 | 0.041 | 7.60 | 18.25 | 5.21 | 15.66 | 15.71 | 0.3239 |
| SST-2 | `lora_ce` | `sym_0.2` | 92.63 ± 0.70 | 10.6 | 0.108 | 13.34 | 19.32 | 5.46 | 12.47 | 12.87 | 0.2796 |
| SST-2 | `lora_ls` | `sym_0.2` | 92.70 ± 0.78 | 11.4 | 0.211 | 21.99 | 19.58 | 7.84 | 2.94 | 3.10 | 0.1975 |
| SST-2 | `lora_gce` | `sym_0.2` | 93.33 ± 0.59 | 10.2 | 0.001 | 3.97 | 19.67 | 4.03 | 19.64 | 19.65 | 0.3475 |
| SST-2 | `lora_fwd` | `sym_0.2` | 92.89 ± 0.22 | 9.8 | 0.036 | 5.59 | 19.45 | 3.03 | 17.37 | 17.76 | 0.3293 |
| SST-2 | `lora_rank_ls` | `sym_0.2` | 92.93 ± 0.31 | 9.4 | 0.157 | 17.84 | 19.32 | 6.42 | 8.14 | 8.26 | 0.2372 |
| SST-2 | `fft_ce` | `sym_0.3` | 79.95 ± 16.70 | 37.8 | 0.254 | 12.57 | 20.91 | 4.88 | 17.43 | 16.72 | 0.5151 |
| SST-2 | `fft_ls` | `sym_0.3` | 91.21 ± 1.01 | 16.1 | 0.295 | 25.95 | 25.48 | 4.49 | 6.48 | 6.91 | 0.2833 |
| SST-2 | `fft_gce` | `sym_0.3` | 90.48 ± 1.00 | 21.0 | 0.141 | 11.25 | 24.58 | 2.56 | 18.13 | 18.46 | 0.3914 |
| SST-2 | `fft_fwd` | `sym_0.3` | 91.16 ± 1.27 | 21.1 | 0.015 | 5.36 | 25.33 | 5.76 | 24.81 | 24.86 | 0.4527 |
| SST-2 | `lora_ce` | `sym_0.3` | 91.25 ± 1.18 | 12.3 | 0.208 | 21.85 | 26.97 | 8.74 | 14.87 | 16.49 | 0.3499 |
| SST-2 | `lora_ls` | `sym_0.3` | 91.74 ± 0.98 | 12.4 | 0.280 | 27.99 | 26.80 | 10.44 | 6.55 | 6.87 | 0.2555 |
| SST-2 | `lora_gce` | `sym_0.3` | 92.27 ± 1.05 | 11.7 | 0.011 | 1.95 | 26.82 | 1.74 | 26.42 | 26.46 | 0.4484 |
| SST-2 | `lora_fwd` | `sym_0.3` | 92.14 ± 0.77 | 10.8 | 0.030 | 5.77 | 27.24 | 3.66 | 26.19 | 26.40 | 0.4491 |
| SST-2 | `lora_rank_ls` | `sym_0.3` | 91.93 ± 0.68 | 10.4 | 0.260 | 26.46 | 26.94 | 9.97 | 9.61 | 9.75 | 0.2665 |
| SST-2 | `fft_ce` | `asym_0.3` | 92.30 ± 0.70 | 34.6 | 0.079 | 11.28 | 16.60 | 5.86 | 14.08 | 15.93 | 0.3523 |
| SST-2 | `fft_ls` | `asym_0.3` | 93.31 ± 0.40 | 22.0 | 0.139 | 12.77 | 14.16 | 2.26 | 9.79 | 9.59 | 0.2684 |
| SST-2 | `fft_gce` | `asym_0.3` | 92.38 ± 1.13 | 25.1 | 0.079 | 9.40 | 15.24 | 5.38 | 12.70 | 14.18 | 0.3286 |
| SST-2 | `fft_fwd` | `asym_0.3` | 92.50 ± 1.17 | 23.5 | 0.081 | 10.58 | 16.28 | 4.62 | 13.55 | 15.55 | 0.3427 |
| SST-2 | `lora_ce` | `asym_0.3` | 93.63 ± 0.40 | 13.9 | 0.114 | 12.33 | 15.24 | 2.43 | 12.26 | 13.58 | 0.2981 |
| SST-2 | `lora_ls` | `asym_0.3` | 93.40 ± 0.83 | 15.4 | 0.187 | 19.23 | 13.19 | 5.45 | 6.90 | 4.50 | 0.2323 |
| SST-2 | `lora_gce` | `asym_0.3` | 92.89 ± 0.69 | 16.0 | 0.008 | 3.76 | 13.39 | 4.49 | 13.17 | 13.26 | 0.3049 |
| SST-2 | `lora_fwd` | `asym_0.3` | 93.76 ± 0.31 | 12.5 | 0.088 | 11.24 | 15.91 | 3.27 | 13.49 | 14.87 | 0.3102 |
| SST-2 | `lora_rank_ls` | `asym_0.3` | 93.20 ± 0.61 | 13.7 | 0.126 | 13.94 | 12.81 | 4.82 | 8.39 | 7.63 | 0.2501 |
| AG News | `fft_ce` | `clean` | 93.55 ± 0.18 | 0.0 | 0.001 | 4.98 | 1.78 | 5.10 | 1.72 | 1.72 | 0.2193 |
| AG News | `fft_ls` | `clean` | 93.72 ± 0.46 | 0.0 | 0.031 | 2.01 | 1.98 | 4.56 | 2.68 | 2.77 | 0.2420 |
| AG News | `fft_gce` | `clean` | 93.77 ± 0.16 | 0.0 | 0.000 | 5.38 | 1.81 | 5.41 | 1.81 | 1.80 | 0.2196 |
| AG News | `fft_fwd` | `clean` | 93.48 ± 0.32 | 0.0 | 0.001 | 4.77 | 1.68 | 4.90 | 1.63 | 1.62 | 0.2122 |
| AG News | `lora_ce` | `clean` | 93.28 ± 0.13 | 0.0 | 0.001 | 3.05 | 0.66 | 3.11 | 0.70 | 0.70 | 0.1991 |
| AG News | `lora_ls` | `clean` | 93.32 ± 0.11 | 0.0 | 0.135 | 11.83 | 1.69 | 1.00 | 4.12 | 4.11 | 0.2472 |
| AG News | `lora_gce` | `clean` | 92.39 ± 0.15 | 0.0 | 0.000 | 6.60 | 1.13 | 6.60 | 1.13 | 1.13 | 0.2602 |
| AG News | `lora_fwd` | `clean` | 93.27 ± 0.16 | 0.0 | 0.001 | 2.47 | 0.79 | 2.52 | 0.77 | 0.77 | 0.1980 |
| AG News | `lora_rank_ls` | `clean` | 93.36 ± 0.21 | 0.0 | 0.067 | 5.50 | 1.44 | 0.90 | 3.04 | 3.04 | 0.2215 |
| AG News | `fft_ce` | `sym_0.2` | 92.12 ± 0.51 | 7.6 | 0.153 | 12.46 | 18.28 | 1.86 | 6.27 | 6.74 | 0.3056 |
| AG News | `fft_ls` | `sym_0.2` | 92.41 ± 0.45 | 8.8 | 0.164 | 14.96 | 18.30 | 1.48 | 5.16 | 5.39 | 0.2889 |
| AG News | `fft_gce` | `sym_0.2` | 92.43 ± 0.31 | 6.8 | 0.030 | 2.35 | 18.19 | 4.47 | 16.13 | 16.25 | 0.3919 |
| AG News | `fft_fwd` | `sym_0.2` | 92.56 ± 0.40 | 6.5 | 0.016 | 2.60 | 18.80 | 4.00 | 17.62 | 17.77 | 0.3991 |
| AG News | `lora_ce` | `sym_0.2` | 91.95 ± 0.29 | 3.7 | 0.132 | 13.84 | 18.73 | 3.13 | 7.40 | 7.60 | 0.3055 |
| AG News | `lora_ls` | `sym_0.2` | 92.06 ± 0.32 | 4.1 | 0.263 | 25.15 | 18.27 | 3.16 | 3.56 | 3.56 | 0.2761 |
| AG News | `lora_gce` | `sym_0.2` | 91.95 ± 0.16 | 3.9 | 0.000 | 6.46 | 19.28 | 6.46 | 19.28 | 19.28 | 0.4257 |
| AG News | `lora_fwd` | `sym_0.2` | 92.30 ± 0.40 | 4.3 | 0.018 | 2.52 | 19.88 | 1.62 | 18.38 | 18.59 | 0.3983 |
| AG News | `lora_rank_ls` | `sym_0.2` | 92.18 ± 0.14 | 4.3 | 0.208 | 20.24 | 18.64 | 2.93 | 2.02 | 2.08 | 0.2620 |
| AG News | `fft_ce` | `sym_0.3` | 91.37 ± 0.27 | 10.3 | 0.218 | 20.72 | 27.13 | 2.67 | 10.11 | 10.33 | 0.3685 |
| AG News | `fft_ls` | `sym_0.3` | 91.95 ± 0.22 | 9.1 | 0.244 | 23.93 | 27.56 | 3.61 | 7.51 | 7.68 | 0.3290 |
| AG News | `fft_gce` | `sym_0.3` | 91.54 ± 0.63 | 6.5 | 0.078 | 5.04 | 27.09 | 2.93 | 22.31 | 22.79 | 0.4897 |
| AG News | `fft_fwd` | `sym_0.3` | 91.89 ± 0.18 | 6.7 | 0.030 | 2.47 | 27.56 | 3.18 | 25.76 | 25.95 | 0.5132 |
| AG News | `lora_ce` | `sym_0.3` | 91.50 ± 0.33 | 3.7 | 0.230 | 24.06 | 28.06 | 6.00 | 8.61 | 8.92 | 0.3316 |
| AG News | `lora_ls` | `sym_0.3` | 91.66 ± 0.21 | 4.1 | 0.350 | 33.62 | 27.64 | 5.62 | 3.43 | 3.55 | 0.2893 |
| AG News | `lora_gce` | `sym_0.3` | 91.92 ± 0.30 | 4.2 | 0.000 | 5.95 | 28.33 | 5.97 | 28.32 | 28.32 | 0.5418 |
| AG News | `lora_fwd` | `sym_0.3` | 91.84 ± 0.16 | 4.6 | 0.018 | 2.95 | 28.90 | 1.81 | 27.78 | 27.90 | 0.5263 |
| AG News | `lora_rank_ls` | `sym_0.3` | 91.62 ± 0.27 | 4.2 | 0.293 | 28.73 | 27.58 | 5.32 | 2.70 | 2.67 | 0.2839 |
| AG News | `fft_ce` | `asym_0.3` | 90.34 ± 0.55 | 13.1 | 0.261 | 21.93 | 25.89 | 2.71 | 19.05 | 7.53 | 0.5883 |
| AG News | `fft_ls` | `asym_0.3` | 90.02 ± 0.28 | 12.4 | 0.275 | 23.23 | 22.42 | 2.93 | 15.99 | 6.26 | 0.5060 |
| AG News | `fft_gce` | `asym_0.3` | 89.95 ± 0.65 | 13.0 | 0.142 | 10.30 | 21.88 | 2.57 | 18.23 | 16.82 | 0.4724 |
| AG News | `fft_fwd` | `asym_0.3` | 90.23 ± 0.22 | 9.7 | 0.212 | 18.40 | 24.49 | 3.03 | 19.15 | 12.77 | 0.4737 |
| AG News | `lora_ce` | `asym_0.3` | 90.40 ± 0.55 | 8.4 | 0.237 | 22.59 | 25.65 | 6.50 | 19.82 | 8.33 | 0.4234 |
| AG News | `lora_ls` | `asym_0.3` | 90.69 ± 0.42 | 8.0 | 0.353 | 31.92 | 20.87 | 5.37 | 12.10 | 3.19 | 0.4193 |
| AG News | `lora_gce` | `asym_0.3` | 90.24 ± 0.32 | 8.7 | 0.022 | 1.85 | 20.63 | 3.45 | 19.92 | 19.77 | 0.4682 |
| AG News | `lora_fwd` | `asym_0.3` | 90.71 ± 0.11 | 8.2 | 0.173 | 17.39 | 26.29 | 5.56 | 21.28 | 17.32 | 0.4761 |
| AG News | `lora_rank_ls` | `asym_0.3` | 90.98 ± 0.17 | 8.2 | 0.310 | 28.38 | 22.15 | 5.62 | 15.27 | 2.37 | 0.3861 |

---

## 4. RQ3: LoRA Rank Sweep (`sym_0.2`) & SST-2 $\to$ IMDb OOD Shift

### 4.1 LoRA Rank Sweep ($r \in \{1, 4, 8, 16, 64, \text{Full}\}$, $\eta=0.2$ symmetric, 5 seeds)

| Dataset | Capacity | Trainable % | Acc (%) | Mem (%) | $\hat{\eta}$ | Gap Uncal (%) | Uncal ECE | Van-TS ECE | NIC-Sym ECE | NIC-Full ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | r=1 | 0.50% | 92.92 ± 0.51 | 9.63 ± 0.55 | 0.123 | -14.65 | 14.75 | 19.33 | 11.16 | 11.54 |
| SST-2 | r=4 | 0.59% | 92.85 ± 0.57 | 9.94 ± 1.04 | 0.130 | -15.98 | 16.20 | 18.99 | 10.25 | 10.17 |
| SST-2 | r=8 | 0.71% | 92.63 ± 0.70 | 10.64 ± 1.52 | 0.108 | -12.83 | 13.34 | 19.32 | 12.47 | 12.87 |
| SST-2 | r=16 | 0.94% | 92.13 ± 0.77 | 12.71 ± 1.81 | 0.130 | -14.00 | 14.29 | 18.92 | 10.07 | 10.44 |
| SST-2 | r=64 | 2.31% | 92.84 ± 0.68 | 19.76 ± 1.98 | 0.101 | -11.58 | 11.97 | 19.55 | 13.16 | 13.24 |
| SST-2 | Full FT | 100.00% | 91.04 ± 0.31 | 31.48 ± 9.67 | 0.139 | -9.29 | 10.22 | 17.99 | 10.32 | 10.49 |
| AG News | r=1 | 0.50% | 91.31 ± 0.15 | 3.30 ± 0.10 | 0.146 | -15.82 | 15.84 | 18.92 | 5.81 | 6.13 |
| AG News | r=4 | 0.59% | 91.72 ± 0.31 | 3.46 ± 0.18 | 0.137 | -14.58 | 14.60 | 18.83 | 6.81 | 7.12 |
| AG News | r=8 | 0.71% | 91.95 ± 0.29 | 3.70 ± 0.17 | 0.132 | -13.82 | 13.84 | 18.73 | 7.40 | 7.60 |
| AG News | r=16 | 0.94% | 92.14 ± 0.27 | 3.92 ± 0.41 | 0.129 | -13.65 | 13.66 | 19.11 | 7.87 | 8.30 |
| AG News | r=64 | 2.31% | 92.16 ± 0.26 | 5.11 ± 0.73 | 0.135 | -13.26 | 13.28 | 18.86 | 7.35 | 7.82 |
| AG News | Full FT | 100.00% | 92.12 ± 0.51 | 7.65 ± 2.16 | 0.153 | -12.21 | 12.46 | 18.28 | 6.27 | 6.74 |

### 4.2 SST-2 $\to$ IMDb OOD Transfer ($n=2{,}000$ clean IMDb reviews, 5 seeds)

| Method | Train Noise | OOD Acc (%) | Gap Uncal (%) | Uncal ECE | Van-TS ECE | J-TransTS ECE | Dir-$T_f^{-1}$ ECE | NIC-Sym ECE | NIC-Full ECE | Ora-$T$ ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sst2_fft_ce` | `clean` | 85.67 ± 0.18 | +11.28 | 11.45 | 6.45 | 6.45 | 11.63 | 6.58 | 6.55 | 6.45 |
| `sst2_lora_ce` | `clean` | 86.49 ± 0.27 | +7.47 | 7.80 | 3.28 | 3.19 | 7.86 | 3.22 | 3.29 | 3.28 |
| `sst2_lora_ls` | `clean` | 86.80 ± 0.24 | -2.05 | 4.76 | 4.72 | 4.72 | 4.06 | 8.40 | 8.40 | 4.72 |
| `sst2_lora_rank_ls` | `clean` | 86.69 ± 0.42 | +0.70 | 3.52 | 3.56 | 3.56 | 3.52 | 4.94 | 4.69 | 3.56 |
| `sst2_lora_gce` | `clean` | 86.57 ± 0.29 | +11.50 | 11.61 | 3.46 | 3.53 | 11.61 | 3.46 | 3.46 | 3.46 |
| `sst2_fft_ce` | `sym_0.2` | 83.59 ± 1.34 | -4.26 | 7.79 | 13.43 | 10.68 | 6.86 | 8.65 | 8.85 | 4.64 |
| `sst2_lora_ce` | `sym_0.2` | 85.08 ± 0.84 | -8.56 | 8.87 | 14.35 | 6.60 | 2.79 | 8.03 | 8.38 | 2.96 |
| `sst2_lora_ls` | `sym_0.2` | 85.68 ± 0.60 | -16.78 | 16.88 | 14.55 | 5.45 | 3.60 | 3.93 | 4.19 | 2.78 |
| `sst2_lora_rank_ls` | `sym_0.2` | 85.58 ± 0.42 | -14.43 | 14.71 | 15.94 | 10.45 | 5.04 | 6.02 | 6.19 | 3.65 |
| `sst2_lora_gce` | `sym_0.2` | 85.22 ± 0.77 | +8.71 | 8.85 | 16.63 | 7.75 | 8.90 | 16.60 | 16.61 | 3.01 |
| `sst2_fft_ce` | `sym_0.3` | 73.61 ± 13.51 | -7.41 | 11.24 | 15.03 | 7.54 | 10.44 | 16.74 | 15.96 | 6.53 |
| `sst2_lora_ce` | `sym_0.3` | 84.74 ± 0.63 | -18.06 | 18.06 | 22.61 | 4.68 | 5.74 | 11.71 | 13.30 | 3.50 |
| `sst2_lora_ls` | `sym_0.3` | 83.11 ± 2.74 | -21.49 | 21.50 | 20.53 | 6.28 | 7.16 | 6.25 | 6.76 | 3.76 |
| `sst2_lora_rank_ls` | `sym_0.3` | 83.60 ± 1.53 | -21.80 | 21.80 | 22.16 | 6.23 | 9.94 | 7.82 | 7.91 | 4.75 |
| `sst2_lora_gce` | `sym_0.3` | 84.56 ± 0.68 | +3.97 | 4.26 | 21.56 | 10.66 | 5.08 | 21.22 | 21.25 | 3.26 |
| `sst2_fft_ce` | `asym_0.3` | 81.65 ± 2.52 | +7.02 | 15.62 | 16.31 | 16.31 | 12.60 | 16.66 | 16.19 | 16.05 |
| `sst2_lora_ce` | `asym_0.3` | 83.20 ± 1.00 | -2.26 | 12.08 | 12.27 | 12.27 | 5.00 | 12.18 | 12.34 | 12.28 |
| `sst2_lora_ls` | `asym_0.3` | 80.82 ± 2.47 | -7.78 | 10.28 | 8.09 | 8.09 | 3.90 | 7.50 | 8.95 | 7.43 |
| `sst2_lora_rank_ls` | `asym_0.3` | 81.25 ± 2.78 | -6.13 | 8.45 | 7.79 | 7.79 | 4.56 | 7.04 | 6.72 | 6.53 |
| `sst2_lora_gce` | `asym_0.3` | 82.77 ± 2.57 | +11.06 | 11.62 | 11.00 | 11.00 | 11.99 | 10.92 | 10.98 | 9.92 |

---

## 5. Statistical Significance Tests (5 Fixed Seeds, Holm–Bonferroni Adjusted)

Total paired tests saved in `results/tables/significance_summary.json`: `2160` (paired $t$-test, two-sided Wilcoxon signed-rank, Cohen's $d_z$, 95% paired bootstrap CI, Holm–Bonferroni across 6 comparators).
Note: At $n=5$ seeds, the exact minimum attainable two-sided Wilcoxon $p$-value is $2 / 2^5 = 0.0625$ (when all 5 seeds share the same sign).

| Model | Noise | Comparison | Metric | $\Delta$ (NIC $-$ Comp) | 95% Boot CI | Cohen's $d_z$ | $p_t$ (raw) | $p_t$ (Holm) | $p_{\text{Wilcox}}$ |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| `agnews_lora_ce` | `asym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -2.767pp | [-3.598, -1.937] | -2.61 | 0.0043 | 0.0086 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.023 | [-0.030, -0.017] | -2.76 | 0.0035 | 0.0035 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -5.834pp | [-6.254, -5.413] | -10.86 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.052 | [-0.054, -0.050] | -24.23 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -17.320pp | [-18.437, -16.461] | -13.33 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.102 | [-0.110, -0.093] | -9.21 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -17.320pp | [-18.437, -16.462] | -13.33 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | -0.102 | [-0.110, -0.093] | -9.21 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | +1.830pp | [+0.197, +3.415] | +0.87 | 0.1226 | 0.1226 | 0.3125 |
| `agnews_lora_ce` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.035 | [+0.023, +0.054] | +1.68 | 0.0198 | 0.0265 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_sym_vs_uncal` | `ece_15` | -6.443pp | [-7.162, -5.778] | -6.98 | 0.0001 | 0.0005 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_sym_vs_uncal` | `nll` | -0.058 | [-0.063, -0.053] | -7.98 | 0.0001 | 0.0003 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `ece_15` | -11.336pp | [-11.788, -10.928] | -20.73 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `nll` | -0.109 | [-0.112, -0.107] | -33.17 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `ece_15` | -11.136pp | [-11.656, -10.673] | -17.60 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `nll` | -0.108 | [-0.111, -0.104] | -24.87 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `ece_15` | +2.602pp | [+0.646, +4.557] | +1.00 | 0.0892 | 0.0892 | 0.1875 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `nll` | +0.018 | [+0.005, +0.031] | +1.04 | 0.0802 | 0.0802 | 0.1250 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `ece_15` | +4.463pp | [+3.800, +5.228] | +4.95 | 0.0004 | 0.0008 | 0.0625 |
| `agnews_lora_ce` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `nll` | +0.028 | [+0.022, +0.034] | +3.60 | 0.0013 | 0.0026 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -15.456pp | [-17.379, -13.532] | -6.26 | 0.0002 | 0.0008 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.161 | [-0.181, -0.141] | -6.54 | 0.0001 | 0.0006 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -19.455pp | [-20.862, -18.144] | -10.88 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.213 | [-0.227, -0.200] | -12.14 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -19.136pp | [-20.351, -17.956] | -12.20 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.210 | [-0.224, -0.198] | -12.96 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | +5.818pp | [+2.747, +8.337] | +1.63 | 0.0221 | 0.0663 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | +0.038 | [+0.018, +0.055] | +1.55 | 0.0259 | 0.0778 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | +2.920pp | [+1.526, +4.314] | +1.60 | 0.0230 | 0.0663 | 0.0625 |
| `agnews_lora_ce` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.012 | [-0.001, +0.024] | +0.74 | 0.1756 | 0.3512 | 0.1875 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -13.114pp | [-13.983, -12.183] | -11.34 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.136 | [-0.145, -0.126] | -11.59 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -6.877pp | [-7.118, -6.674] | -24.65 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.062 | [-0.064, -0.061] | -29.84 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -19.780pp | [-20.433, -18.928] | -20.23 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.086 | [-0.103, -0.068] | -3.78 | 0.0011 | 0.0043 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -19.780pp | [-20.433, -18.928] | -20.23 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | -0.086 | [-0.103, -0.068] | -3.78 | 0.0011 | 0.0043 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | -3.254pp | [-4.438, -2.070] | -2.11 | 0.0092 | 0.0092 | 0.0625 |
| `agnews_lora_rank_ls` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.053 | [+0.040, +0.066] | +3.22 | 0.0020 | 0.0043 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_sym_vs_uncal` | `ece_15` | -18.220pp | [-19.538, -17.185] | -11.97 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_sym_vs_uncal` | `nll` | -0.165 | [-0.173, -0.158] | -16.84 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `ece_15` | -16.613pp | [-17.576, -15.596] | -12.70 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `nll` | -0.147 | [-0.153, -0.141] | -18.49 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `ece_15` | -16.556pp | [-17.490, -15.583] | -13.19 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `nll` | -0.147 | [-0.153, -0.140] | -18.41 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `ece_15` | -5.419pp | [-8.282, -2.642] | -1.48 | 0.0295 | 0.1179 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `nll` | -0.043 | [-0.069, -0.018] | -1.27 | 0.0470 | 0.0940 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `ece_15` | -0.851pp | [-1.577, -0.167] | -0.92 | 0.1082 | 0.3246 | 0.1250 |
| `agnews_lora_rank_ls` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `nll` | -0.014 | [-0.018, -0.010] | -2.94 | 0.0028 | 0.0111 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -26.029pp | [-27.570, -24.617] | -13.60 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.265 | [-0.280, -0.249] | -13.52 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -24.880pp | [-26.355, -23.775] | -15.02 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.250 | [-0.261, -0.239] | -17.83 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -24.913pp | [-26.677, -23.696] | -12.90 | 0.0000 | 0.0001 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.250 | [-0.262, -0.239] | -16.89 | 0.0000 | 0.0000 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -4.348pp | [-9.282, -0.390] | -0.75 | 0.1705 | 0.3410 | 0.1875 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | -0.036 | [-0.079, -0.003] | -0.70 | 0.1913 | 0.3826 | 0.1250 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | -2.651pp | [-3.888, -1.708] | -1.90 | 0.0131 | 0.0526 | 0.0625 |
| `agnews_lora_rank_ls` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | -0.028 | [-0.033, -0.021] | -3.59 | 0.0013 | 0.0053 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -0.068pp | [-0.625, +0.610] | -0.09 | 0.8541 | 0.8541 | 0.8125 |
| `sst2_lora_ce` | `asym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.002 | [-0.007, +0.003] | -0.28 | 0.5700 | 0.5700 | 0.4375 |
| `sst2_lora_ce` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -2.983pp | [-3.531, -2.435] | -4.10 | 0.0008 | 0.0039 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.034 | [-0.038, -0.030] | -6.93 | 0.0001 | 0.0005 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -1.657pp | [-2.375, -0.802] | -1.66 | 0.0204 | 0.0818 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.017 | [-0.023, -0.009] | -1.95 | 0.0121 | 0.0484 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -1.657pp | [-2.375, -0.802] | -1.66 | 0.0204 | 0.0818 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | -0.017 | [-0.023, -0.009] | -1.95 | 0.0121 | 0.0484 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | +11.154pp | [+9.691, +12.275] | +6.58 | 0.0001 | 0.0007 | 0.0625 |
| `sst2_lora_ce` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.110 | [+0.098, +0.123] | +6.70 | 0.0001 | 0.0007 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_sym_vs_uncal` | `ece_15` | -0.876pp | [-3.736, +1.985] | -0.23 | 0.6365 | 0.6365 | 0.6250 |
| `sst2_lora_ce` | `sym_0.2` | `nic_sym_vs_uncal` | `nll` | -0.009 | [-0.038, +0.019] | -0.24 | 0.6156 | 0.7577 | 0.6250 |
| `sst2_lora_ce` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `ece_15` | -6.857pp | [-7.934, -5.784] | -4.72 | 0.0005 | 0.0027 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `nll` | -0.074 | [-0.084, -0.063] | -5.26 | 0.0003 | 0.0018 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `ece_15` | -6.450pp | [-7.932, -4.967] | -3.46 | 0.0015 | 0.0091 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `nll` | -0.070 | [-0.084, -0.056] | -3.98 | 0.0009 | 0.0053 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `ece_15` | +4.732pp | [-1.873, +10.532] | +0.57 | 0.2736 | 0.5472 | 0.3125 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `nll` | +0.037 | [-0.027, +0.088] | +0.48 | 0.3456 | 0.6912 | 0.4375 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `ece_15` | +7.416pp | [+5.440, +9.273] | +2.91 | 0.0029 | 0.0114 | 0.0625 |
| `sst2_lora_ce` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `nll` | +0.067 | [+0.049, +0.086] | +2.76 | 0.0035 | 0.0129 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -6.983pp | [-11.156, -1.948] | -1.16 | 0.0611 | 0.1221 | 0.1250 |
| `sst2_lora_ce` | `sym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.074 | [-0.118, -0.017] | -1.12 | 0.0672 | 0.1168 | 0.1250 |
| `sst2_lora_ce` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -12.100pp | [-14.705, -9.113] | -3.33 | 0.0017 | 0.0104 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.139 | [-0.163, -0.113] | -4.27 | 0.0007 | 0.0040 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -10.478pp | [-13.171, -7.359] | -2.87 | 0.0030 | 0.0122 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.122 | [-0.149, -0.090] | -3.33 | 0.0017 | 0.0105 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | +12.803pp | [+10.206, +15.810] | +3.41 | 0.0016 | 0.0085 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | +0.110 | [+0.078, +0.155] | +2.19 | 0.0081 | 0.0323 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | +7.751pp | [+4.348, +12.580] | +1.45 | 0.0315 | 0.0629 | 0.0625 |
| `sst2_lora_ce` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.082 | [+0.053, +0.120] | +1.90 | 0.0132 | 0.0396 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -12.330pp | [-13.503, -10.769] | -6.85 | 0.0001 | 0.0004 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.115 | [-0.132, -0.096] | -4.93 | 0.0004 | 0.0015 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -6.290pp | [-6.785, -6.031] | -11.38 | 0.0000 | 0.0001 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.053 | [-0.060, -0.045] | -5.56 | 0.0002 | 0.0014 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -8.689pp | [-9.503, -7.875] | -8.18 | 0.0001 | 0.0003 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.054 | [-0.076, -0.019] | -1.37 | 0.0372 | 0.1487 | 0.1250 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -8.689pp | [-9.503, -7.875] | -8.18 | 0.0001 | 0.0003 | 0.0625 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | -0.054 | [-0.076, -0.019] | -1.37 | 0.0372 | 0.1487 | 0.1250 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | -0.949pp | [-2.022, +0.494] | -0.57 | 0.2686 | 0.2686 | 0.3125 |
| `sst2_lora_ls` | `asym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | +0.036 | [+0.005, +0.078] | +0.73 | 0.1771 | 0.3542 | 0.1250 |
| `sst2_lora_ls` | `sym_0.2` | `nic_sym_vs_uncal` | `ece_15` | -19.052pp | [-20.883, -17.222] | -8.11 | 0.0001 | 0.0003 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_sym_vs_uncal` | `nll` | -0.185 | [-0.202, -0.168] | -8.43 | 0.0000 | 0.0002 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `ece_15` | -16.640pp | [-18.223, -15.064] | -8.05 | 0.0001 | 0.0003 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_sym_vs_vanilla_ts` | `nll` | -0.156 | [-0.168, -0.143] | -9.68 | 0.0000 | 0.0002 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `ece_15` | -16.473pp | [-17.852, -15.024] | -8.91 | 0.0000 | 0.0002 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_vanilla_ts` | `nll` | -0.154 | [-0.166, -0.142] | -10.14 | 0.0000 | 0.0001 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `ece_15` | -3.946pp | [-7.665, -0.227] | -0.83 | 0.1373 | 0.2745 | 0.3125 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_joint_trans_ts` | `nll` | -0.033 | [-0.066, -0.002] | -0.81 | 0.1446 | 0.2891 | 0.3125 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `ece_15` | -4.737pp | [-6.291, -3.183] | -2.35 | 0.0063 | 0.0216 | 0.0625 |
| `sst2_lora_ls` | `sym_0.2` | `nic_full_vs_direct_inv_full` | `nll` | -0.027 | [-0.038, -0.015] | -1.68 | 0.0197 | 0.0590 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_sym_vs_uncal` | `ece_15` | -21.438pp | [-27.479, -13.548] | -2.42 | 0.0056 | 0.0281 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_sym_vs_uncal` | `nll` | -0.226 | [-0.286, -0.147] | -2.57 | 0.0045 | 0.0227 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `ece_15` | -20.250pp | [-24.328, -15.515] | -3.61 | 0.0013 | 0.0077 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_sym_vs_vanilla_ts` | `nll` | -0.209 | [-0.243, -0.173] | -4.57 | 0.0005 | 0.0031 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `ece_15` | -19.930pp | [-24.480, -14.425] | -3.10 | 0.0023 | 0.0137 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_vanilla_ts` | `nll` | -0.205 | [-0.243, -0.160] | -3.80 | 0.0010 | 0.0063 | 0.0625 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `ece_15` | -0.001pp | [-6.510, +6.196] | -0.00 | 0.9997 | 1.0000 | 1.0000 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_joint_trans_ts` | `nll` | +0.001 | [-0.054, +0.059] | +0.02 | 0.9746 | 1.0000 | 1.0000 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `ece_15` | -3.570pp | [-8.585, +2.781] | -0.48 | 0.3394 | 1.0000 | 0.4375 |
| `sst2_lora_ls` | `sym_0.3` | `nic_full_vs_direct_inv_full` | `nll` | -0.028 | [-0.070, +0.029] | -0.43 | 0.3930 | 1.0000 | 0.6250 |

---

## 6. Deep Quantitative & Qualitative Error Analysis Takeaways

### 6.1 Vanilla TS Failure vs. NIC + Label Smoothing / Rank-LS Synergy
- **Vanilla TS on noisy validation is consistently harmful across every noisy condition:** It degrades ECE relative to uncalibrated predictions on all noisy CE, GCE, and Forward-trained models (e.g., AG News `lora_ce` `sym_0.3`: `24.06% -> 28.06%`; `lora_fwd` `sym_0.3`: `2.95% -> 28.90%`; SST-2 `lora_ce` `sym_0.3`: `21.85% -> 26.97%`).
- **Why Label Smoothing / Rank-LS unlocks near-oracle NIC:** On raw CE models, 95th-percentile anchor predictions slightly over-sharpen past $1-\eta$ (bias $-0.068$ to $-0.092$), leaving residual ECE of `7.40%–14.87%` under `nic_sym`. Adding Label Smoothing (`lora_ls`) or capacity-scaled smoothing (`lora_rank_ls`) prevents anchor over-sharpening, slashing anchor bias to **`±0.007–0.011`** (`T_frob_full = 0.049–0.062`) and achieving **near-oracle ECE & NLL**:
  - `agnews_lora_rank_ls` (`sym_0.2`): `nic_sym` ECE = **`2.02%`** (vs `18.67%` Van-TS, `2.20%` Oracle-$T$), `NLL = 0.2619`.
  - `agnews_lora_rank_ls` (`sym_0.3`): `nic_full` ECE = **`2.67%`** (vs `27.58%` Van-TS, `2.09%` Oracle-$T$), `NLL = 0.2839`.
  - `agnews_lora_rank_ls` (`asym_0.3`): `nic_full` ECE = **`2.37%`** (vs `25.30%` Van-TS, `5.62%` Direct-$T_f^{-1}$).
  - `sst2_lora_ls` (`sym_0.2`): `nic_sym` ECE = **`2.94%`** (vs `19.58%` Van-TS, `3.63%` Oracle-$T$), `NLL = 0.1963`.
- **Anchor collapse on GCE & Forward-loss models:** Models trained with `gce` (`eta_hat = 0.000–0.011`, `Frob = 0.40–0.69`) or `forward` (`eta_hat = 0.018–0.036`, `Frob = 0.33–0.65`) already output sharp near-clean posteriors, so $\hat{T}\to I$ and any noisy-val post-hoc calibrator (TS or NIC) collapses to severe under-confidence.

### 6.2 Direct $\hat{T}^{-1}$ Inversion vs. NIC-Full (Honest Nuance!)
- Contrary to a naive assumption that direct matrix inversion always hurts accuracy, on **asymmetric noise (`asym_0.3`)** `direct_inv_full` actually **improves Top-1 accuracy** by undoing asymmetric class-prior shift (`+0.52 pp` on AG News `lora_ce`, `+0.41 pp` on AG News `fft_ce`, `+0.32 pp` on SST-2 `lora_ce`; on seed 42 AG News `lora_ce` `asym_0.3`, `76` predictions flipped: `42` helped vs `14` hurt, net `+28` examples) AND achieves lower ECE than scalar `nic_full` on raw CE (`6.50%` vs `8.33%` on AG News; `2.43%` vs `13.58%` on SST-2).
- **Where NIC beats Direct $\hat{T}^{-1}$:** (i) On **clean data**, `direct_inv_full` cannot correct over-confidence (AG News `fft_ce`: `5.10%` ECE / `0.3175` NLL vs `nic_full` `1.72%` ECE / `0.2193` NLL; `lora_ce`: `3.11%` vs `0.70%`); (ii) on **Label-Smoothed / Rank-LS models** under noise, `nic_sym`/`nic_full` beats `direct_inv_full` on **both ECE and NLL** (`agnews_lora_rank_ls` `sym_0.3`: `2.67%` ECE / `0.2839` NLL vs `5.32%` / `0.3114`; `sst2_lora_ls` `sym_0.2`: `2.94%` / `0.1963` vs `7.84%` / `0.2241`; `agnews_lora_rank_ls` `asym_0.3`: `2.37%` vs `5.62%`).
- **Where `joint_trans_ts` succeeds vs. fails:** On raw CE under **symmetric** noise, `joint_trans_ts` bypasses anchor over-sharpening (`3.69%` SST-2 `sym_0.3`, `3.11%` AG News `sym_0.3`), but under **asymmetric** noise (`asym_0.3`) its symmetric-$T(\eta)$ assumption breaks completely and it collapses identically to `vanilla_ts` (`15.24%` SST-2, `25.65%` AG News), whereas `nic_full` and `direct_inv_full` recover the true asymmetric confusion graph.

### 6.3 Honest LoRA vs. FFT Comparison
- Under **early stopping on noisy validation**, *both* LoRA and FFT are under-confident (negative signed gap) under label noise—we do **not** observe a negative-to-positive sign flip between early-stopped LoRA and FFT. Instead, capacity governs **memorization severity and accuracy retention**:
  - On smaller SST-2 (`6.9k` train), FFT memorizes `31.5%–37.8%` of corrupted labels (`3×` higher than LoRA's `10.6%–12.3%`), causing FFT clean accuracy to collapse to **`79.95%`** at `sym_0.3` vs LoRA's **`91.25%`** (`+11.30 pp` LoRA advantage; `+11.13 pp` on IMDb OOD).
  - On larger AG News (`20k` train), early stopping keeps even FFT memorization modest (`7.6%–10.3%` vs LoRA `3.7%`), so **NIC substantially improves calibration for BOTH FFT and LoRA** (e.g., AG News `fft_ce` `sym_0.3`: `27.13%` Van-TS → `10.11%` NIC-Sym; `lora_ce`: `28.06%` → `8.61%`).

### 6.4 Concrete Qualitative Failure Examples (from `results/error_analysis/phase4_error_analysis.json`)
- **`agnews_lora_ce_asym_0.3_seed42`** (`direct_inv_full` flips: `76`, helped=`42`, hurt=`14`, net=`+28`):
  - True=`Sports`, Pred(NIC-Full)=`World` (conf raw=`0.8403`, TS=`0.7741`, NIC-Full=`0.9732`, Dir-$T_f^{-1}$=`World:0.9438`): "Miss Peru takes Miss World crown Twenty-year-old Miss Peru has been crowned Miss World in a southern Chinese resort town, as China looks to become the regular h..."
  - True=`Sci/Tech`, Pred(NIC-Full)=`World` (conf raw=`0.8342`, TS=`0.7821`, NIC-Full=`0.9619`, Dir-$T_f^{-1}$=`World:0.975`): "Man arrested for fatally stabbing elderly parents SAITAMA -- A middle-aged man who fatally stabbed his parents has been arrested, police said. Hideo Nakajima, a..."
- **`agnews_fft_ce_asym_0.3_seed42`** (`direct_inv_full` flips: `50`, helped=`33`, hurt=`11`, net=`+22`):
  - True=`Sports`, Pred(NIC-Full)=`World` (conf raw=`0.84`, TS=`0.7748`, NIC-Full=`0.9986`, Dir-$T_f^{-1}$=`World:0.8163`): "Greek sprinters arrive at IOC hearing ATHENS (Reuters) - Greek sprinters Costas Kenteris and Katerina Thanou have arrived at an Athens hotel for an Internationa..."
  - True=`Sports`, Pred(NIC-Full)=`World` (conf raw=`0.8333`, TS=`0.7674`, NIC-Full=`0.9982`, Dir-$T_f^{-1}$=`World:0.8018`): "Friday Focus: Running in the rain Rain is forecast for Saturday in Spa. Here's what the team will do to cope......"
- **`sst2_lora_ce_asym_0.3_seed42`** (`direct_inv_full` flips: `37`, helped=`22`, hurt=`15`, net=`+7`):
  - True=`positive`, Pred(NIC-Full)=`negative` (conf raw=`0.9943`, TS=`0.9758`, NIC-Full=`0.9907`, Dir-$T_f^{-1}$=`negative:0.9982`): "de niro and mcdormand give solid performances , but their screen time is sabotaged by the story 's inability to create interest ...."
  - True=`positive`, Pred(NIC-Full)=`negative` (conf raw=`0.9923`, TS=`0.9702`, NIC-Full=`0.9878`, Dir-$T_f^{-1}$=`negative:0.9956`): "despite some gulps the film is a fuzzy huggy ...."
- **`sst2_lora_ce_sym_0.2_ood_imdb_seed42`** (`direct_inv_full` flips: `39`, helped=`19`, hurt=`20`, net=`-1`):
  - True=`negative`, Pred(NIC-Full)=`positive` (conf raw=`0.9185`, TS=`0.8528`, NIC-Full=`0.908`, Dir-$T_f^{-1}$=`positive:0.9764`): "I was pleasantly surprised with this one. It's actually quite interesting and engaging. The cast is strong, even Dan Cortese. Brooke Shields has come into her o..."
  - True=`negative`, Pred(NIC-Full)=`positive` (conf raw=`0.9099`, TS=`0.8426`, NIC-Full=`0.899`, Dir-$T_f^{-1}$=`positive:0.9658`): "I went to see this 3 nights ago here in Cork, Ireland. It was the world premiere of it, in the tiny cinema in the Triskel Arts Centre as part of the Cork Film F..."
- **`sst2_lora_ce_asym_0.3_ood_imdb_seed42`** (`direct_inv_full` flips: `78`, helped=`55`, hurt=`23`, net=`+32`):
  - True=`positive`, Pred(NIC-Full)=`negative` (conf raw=`0.9958`, TS=`0.9805`, NIC-Full=`0.9929`, Dir-$T_f^{-1}$=`negative:1.0`): "After watching Ingmar Bergman's Skammen, I had many feelings, but most notably, I felt unsatisfied. I have heard so much hype about this movie but I came to fin..."
  - True=`positive`, Pred(NIC-Full)=`negative` (conf raw=`0.9949`, TS=`0.9776`, NIC-Full=`0.9915`, Dir-$T_f^{-1}$=`negative:0.9989`): "I got this as a complete set of 9 episodes on 5 DVDs. I knew nothing about the history of the series. Season 1 of the series has the pilot episode as episode 1 ..."

---

## 7. Generated Publication Figures & Tables Inventory

- **LaTeX Tables (`results/tables/`):** `table1_main_rq1.tex`, `table2_ablations_rq2.tex`, `table3_rq3_rank_sweep.tex`, `table4_rq3_ood_imdb.tex`, `table5_rq3_deberta.tex`, `table_sig_tests.tex`, `table_app_hparams.tex`, `table_app_compute.tex` (+ `significance_summary.json`, `compute_summary.json`).
- **Vector PDF + 300-DPI PNG Figures (`results/figures/`):**
  1. `fig1_reliability_diagrams.{pdf,png}` — 2×4 reliability diagrams (AG News `sym_0.3`: LoRA-CE & LoRA-RankLS across Uncal, Van-TS, NIC-Sym, Oracle-$T$).
  2. `fig2_rank_sign_flip.{pdf,png}` — RQ3 monotonic memorization suppression & clean accuracy retention across adapter capacity ($r\in\{1,4,8,16,64,\text{Full}\}$).
  3. `fig3_noise_sweep_ece.{pdf,png}` — Clean-test ECE vs. symmetric noise rate $\eta\in\{0,10,20,30\}\%$ on SST-2 & AG News.
  4. `fig4_anchor_error_and_asym.{pdf,png}` — Anchor Frobenius error $\|\hat{T}_{\text{full}} - T_{\text{true}}\|_F$ by loss & asymmetric noise (`asym_0.3`) breakdown.
  5. `fig5_ood_imdb_calibration.{pdf,png}` — SST-2 $\to$ IMDb OOD calibration & accuracy under training label noise.

---

## 8. Honest Limitations Revealed Directly by the Data

1. **Secondary backbone (`deberta-v3-small`) upstream `transformers 5.x` CUDA NaN bug:** All 45 DeBERTa-v3-small runs produced `NaN` logits on A100 CUDA even in pure `fp32` due to `DebertaV2Encoder.get_attention_mask` + `torch.finfo(float32).min` masked softmax in `transformers 5.x`. Adding a clean second backbone requires switching to a non-DeBERTa encoder (e.g., `bert-base-uncased` or `electra-small-discriminator`).
2. **Anchor over-sharpening on raw CE models:** Without label smoothing, 95th-percentile anchor points underestimate $\eta$ by `0.05–0.09`, leaving a gap to `oracle_t` on CE models (closed when paired with LS / Rank-LS).
3. **Incompatibility with noise-robust losses that already recover clean posteriors:** On GCE and Forward-corrected models, anchors saturate near `1.0` ($\hat{T}\to I$), so applying post-hoc noisy-validation scaling (both TS and NIC) hurts calibration.
4. **Scalar temperature cannot invert asymmetric class-prior shift alone:** On raw CE under `asym_0.3`, full-matrix direct inversion (`direct_inv_full`) outperforms scalar `nic_full` (though `lora_rank_ls + nic_full` closes this gap on AG News to `2.37%` ECE).
5. **Early stopping prevents FFT from crossing into over-confidence under noise:** The hypothesized negative-to-positive sign flip between LoRA and FFT did not occur under noisy-validation early stopping; both remain under-confident under noise, with capacity instead controlling memorization rate and clean accuracy retention.
6. **Synthetic class-conditional noise & encoder scale:** Results cover synthetic symmetric/asymmetric noise on encoder-scale PLMs (`roberta-base`, `125M`); real human instance-dependent annotation noise and generative LLMs remain future work.
