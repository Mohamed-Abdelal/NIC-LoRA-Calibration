# Google Colab 1-Tab Phase 3 Runbook (G4 / A100 / L4)

All Phase 3 tuning, 5-seed training, and RQ3 experiments execute in **one single Google Colab browser tab** using local `/content/` SSD for speed and atomic JSON persistence to Google Drive. Zero model checkpoints are saved; every run is 100% resume-safe.

---

## 1. Upload the Lightweight Bundle (~0.5 MB)
1. On your laptop, ensure `dist/colab_bundle.zip` is up to date:
   ```powershell
   .\.venv\Scripts\python.exe scripts/pack_colab_bundle.py
   ```
2. In Google Drive, create the folder **`MyDrive/NIC_LoRA_Project/`**.
3. Upload **`dist/colab_bundle.zip`** into `MyDrive/NIC_LoRA_Project/colab_bundle.zip`.
4. Upload **`notebooks/run_colab.ipynb`** to Google Colab (File → Upload notebook).

---

## 2. Select GPU Runtime & Keep the Browser Tab Awake
1. In Colab: **Runtime → Change runtime type**:
   - **Primary choice:** **G4 GPU** (`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, 48 vCPUs — auto-selects **6 parallel workers**).
   - **Fallback 1:** **A100 GPU (Standard RAM — keep High-RAM OFF)** (40 GB VRAM — auto-selects **3 parallel workers**; turning High-RAM off avoids extra CU burn).
   - **Fallback 2:** **L4 GPU** (24 GB VRAM — auto-selects **2 parallel workers**).
2. **Prevent browser tab sleep (Chrome / Edge):**
   - **Chrome:** `chrome://settings/performance` → *Always keep these sites active* → Add `colab.research.google.com`.
   - **Edge:** `edge://settings/system` → *Never put these sites to sleep* → Add `colab.research.google.com`.
   - Keep laptop plugged in and prevent OS sleep while the single tab runs.

---

## 3. Two-Step Execution (`pilot` → `full_run`)
1. **Step A — Pilot (~1–2 min, `AUTO_UNASSIGN` auto-sets to `False`):**
   - Leave `STAGE = "pilot"` in **Cell 1** and click **Runtime → Run all** (or run Cells 1–4).
   - Verify Cell 2 prints your G4/A100 GPU and `CUDA torch.bfloat16 matmul smoke test PASSED`.
   - Inspect the validation-only pilot diagnostic table in Cell 4 (memorization rate, signed confidence gap sign flip between `fft_ce` and `lora_ce`, $\hat{\eta}$ accuracy, and the **measured ETA projection** for `full_run` on your attached GPU).
2. **Step B — Full Unattended Run (`AUTO_UNASSIGN` auto-sets to `True`):**
   - In **Cell 1**, change `STAGE = "full_run"`.
   - Re-run **Cell 1**, then **Cell 4** (Cells 2 and 3 are already done in the same session!).
   - `run_phase3.py` pre-caches models/datasets once on `/content/hf_cache`, runs `tune` → `train` → `rq3` across parallel workers with LPT scheduling and serial OOM retry, saves every completed JSON atomically to Drive, flushes Drive for 15s, and **automatically calls `runtime.unassign()`** immediately on finish so 0 idle Compute Units are burned.
   - **If Colab ever disconnects mid-run:** Just reconnect, run Cells 1 → 4 again with `STAGE = "full_run"`. Every valid JSON already on Drive is skipped automatically (100% resume-safe).

---

## 4. Sync Results Back to Your Laptop for Local Phase 4
1. On a **free CPU runtime** in Colab (0 GPU CUs!), run **Cell 1**, **Cell 2** (comment out the GPU abort or simply mount Drive), and **Cell 5** — OR download `MyDrive/NIC_LoRA_Project/results/` directly as a zip from Google Drive web UI.
   - *(Tip: if you run Cell 5 right after `pilot` or before unassign, `results_export.zip` is created automatically in `MyDrive/NIC_LoRA_Project/`.)*
2. Unzip `results_export.zip` into your local `results/` directory so `results/tuning/` and `results/final/` mirror Drive.
3. On your laptop (CPU-only, takes seconds), regenerate every paper table, vector figure, and error-analysis JSON:
   ```powershell
   .\.venv\Scripts\python.exe -m src.eval --results-root results/final --out results/final/aggregated_summary.json
   .\.venv\Scripts\python.exe scripts/make_tables.py --results-root results/final --tuning-root results/tuning --out-dir results/tables
   .\.venv\Scripts\python.exe scripts/make_figures.py --results-root results/final --out-dir results/figures
   ```
