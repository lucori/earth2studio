# Execution Guide: MacBook Pro (MPS) & Google Colab (T4 GPU)

This guide covers **Step 2 (MacBook Pro Apple Silicon MPS smoke run)** and **Step 4 (Google Colab T4 full $\le 1\,\text{h}$ `FCN` run)** on branch `feat/spread-calibrated-energy-risk`.

---

## Step 2 — MacBook Pro (Apple Silicon MPS) Smoke Range-Finder (~2–3 min)

Runs real pretrained global **`FCN`** (`nvidia/fourcastnet1`, 26 vars, $0.25^\circ$, 6h) cropped to **Switzerland** against real **ARCO-ERA5** truth:

```bash
# 1. Create / activate Python 3.12 virtualenv (CPU/MPS PyTorch + earth2studio deps)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
  torch numpy scipy pandas "xarray>=2023.1.0" "zarr>=3.1.3" "obstore>=0.8" "obspec>=0.1" \
  "fsspec>=2024.2.0" gcsfs h5py h5netcdf "netCDF4>=1.6.4,<1.7.3" "pyproj>=3.7.1" \
  pygrib loguru tqdm rich cftime python-dotenv pyarrow huggingface-hub s3fs \
  matplotlib pytest pytest-asyncio typing-extensions nvidia-physicsnemo
uv pip install --python .venv/bin/python --no-deps -e .

# 2. Verify all 14 unit & numerical equivalence tests (<10s)
.venv/bin/pytest --noconftest \
  test/perturbation/test_multiscale.py \
  test/models/px/test_stochastic.py \
  test/models/dx/test_energy.py \
  test/statistics/test_energy_risk.py -v

# 3. Run the 18-point wide range-finder smoke test on Apple Silicon MPS (~2-3 min)
#    Prints automatic SSR-bracketing report ([OK] vs [SHIFT UP/DOWN]) before Colab!
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python experiments/run_ablation.py \
  --model fcn --mode smoke --device mps

# 4. Regenerate the 4 publication figures from MPS FCN smoke results
.venv/bin/python experiments/plot_results.py \
  --results deliverables/results/fcn_smoke_results.json \
  --out-dir deliverables/figures
```

> **Note on `PYTORCH_ENABLE_MPS_FALLBACK=1`:** Ensures any complex FFT ops inside `AFNO` / `Brown` gracefully fall back on older macOS PyTorch MPS builds while keeping tensor math accelerated on MPS.

---

## Step 4 — Google Colab T4 (16 GB VRAM) Extensive Run ($\le 60$ min)

Open [`experiments/colab_t4_ablation.ipynb`](./colab_t4_ablation.ipynb) in Google Colab (Runtime → Change runtime type → **T4 GPU**) or run directly:

```bash
# Full coupled 72h calibration (23 configs, M=8, 2 Oct dates)
# + 6 held-out Nov-Dec 2023 winter storm/calm dates (M=20, 96h, batch_size=4)
python experiments/run_ablation.py --model fcn --mode colab_t4 --device cuda

# Regenerate all 4 publication figures (300 DPI)
python experiments/plot_results.py \
  --results deliverables/results/fcn_colab_t4_results.json \
  --out-dir deliverables/figures
```

- **Estimated Colab T4 wall-clock:** ~6–8 min calibration + ~28–34 min held-out evaluation = **~35–42 min total** (comfortably inside the 60-minute budget; ~3 GB peak VRAM at `batch_size=4`).
- If the MacBook MPS bracketing report flags `[SHIFT UP]` or `[SHIFT DOWN]` on `FCN`, adjust the M1–M4 grids in `experiments/run_ablation.py` before launching Colab T4.
