#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Spread-Calibrated Ensemble & Energy-Risk Ablation over Switzerland (ARCO-ERA5).

Compares four ensemble generation strategies plus a deterministic baseline:
  - Det : Deterministic prognostic rollout
  - M1  : Isotropic Gaussian IC perturbation (earth2studio.perturbation.Gaussian)
  - M2  : Multi-Scale Variable-Aware IC (MultiScaleVariablePerturbation)
  - M3  : Bred Vector IC (BredVector seeded by M2)
  - M4  : Bred Vector + Multi-Step Stochastic Rollout (OU AR(1) SPPT + High-k Backscatter)

Supports two prognostic backends with identical perturbation/streaming-risk code:
  1. ``--model fcn`` (default): Pretrained global FourCastNet (nvidia/fourcastnet1,
     26 vars, 0.25 deg, 6h) — target for MacBook Pro MPS (smoke) & Colab T4 (<=1h).
  2. ``--model regional_advdiff``: Zero-training Swiss-Alpine 2D semi-Lagrangian
     advection-diffusion + pressure-gradient prognostic model on the cropped
     ARCO-ERA5 tile (20 x 33), enabling sub-minute CPU full-matrix sweeps (M=20,
     96h, 6 dates) against real ARCO-ERA5 truth.

Usage
-----
  # Fast regional CPU benchmark on real ARCO-ERA5 (6 dates, M=20, 96h in ~20s)
  python experiments/run_ablation.py --model regional_advdiff --mode colab_t4

  # Live pretrained FCN end-to-end check on CPU (~3 min)
  python experiments/run_ablation.py --model fcn --mode fcn_check

  # Local MacBook Pro MPS smoke range-finder (~2-3 min on MPS)
  python experiments/run_ablation.py --model fcn --mode smoke --device mps

  # Full Google Colab T4 run (<=60 min on 16 GB T4 GPU)
  python experiments/run_ablation.py --model fcn --mode colab_t4 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import OrderedDict
from collections.abc import Generator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

from earth2studio.data import ARCO_ERA5
from earth2studio.grids import LatLonGrid
from earth2studio.models.dx import DerivedRH
from earth2studio.models.px import FCN, StochasticRolloutWrapper
from earth2studio.models.px.fcn import VARIABLES as FCN_VARIABLES
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.perturbation import (
    BredVector,
    Gaussian,
    MultiScaleVariablePerturbation,
)
from earth2studio.statistics import StreamingEnergyRiskEvaluator
from earth2studio.utils import coord_array, coord_array_like
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.type import CoordinateSystem

# Switzerland primary verification box (0.25 deg: 9 lat x 20 lon = 180 grid points)
CH_LAT_NORTH = 47.75
CH_LAT_SOUTH = 45.75
CH_LON_WEST = 5.75
CH_LON_EAST = 10.50

# Padded Swiss-Alpine tile for non-degenerate 2D FFT spectral bins in LSD (20 x 33)
ALP_LAT_NORTH = 49.00
ALP_LAT_SOUTH = 44.25
ALP_LON_WEST = 4.00
ALP_LON_EAST = 12.00

EVAL_VARIABLES = ["u100m", "v100m", "u10m", "v10m", "t2m", "msl"]
ARCO_DIRECT_VARS = [v for v in FCN_VARIABLES if v not in ("r500", "r850")]
RH_SOURCE_VARS = ["t500", "q500", "t850", "q850"]


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def crop_box(
    da: xr.DataArray, lat_north: float, lat_south: float, lon_west: float, lon_east: float
) -> xr.DataArray:
    """Crop a 0.25-deg lat-lon DataArray (lat descending, lon in [0, 360))."""
    return da.sel(lat=slice(lat_north, lat_south), lon=slice(lon_west, lon_east))


class RegionalAdvectionDiffusionPrognostic(torch.nn.Module, PrognosticMixin):
    """Zero-training Swiss-Alpine 2D semi-Lagrangian advection-diffusion prognostic
    model conforming to ``PrognosticModel``.

    Exhibits the canonical pathologies of deterministic MSE-trained NWP/ML
    models—synoptic wind advection, geostrophic pressure-gradient forcing
    (supporting flow-dependent bred-vector growth), and progressive high-
    wavenumber diffusive smoothing—enabling fast CPU ablations directly against
    real ARCO-ERA5 Switzerland truth.
    """

    def __init__(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        variables: list[str],
        climatology_mean: torch.Tensor,
        climatology_std: torch.Tensor,
        dt_hours: int = 6,
        advection_factor: float = 0.28,
        diffusion_alpha: float = 0.14,
        relaxation_beta: float = 0.05,
        pressure_coupling: float = 0.0018,
    ) -> None:
        super().__init__()
        self.variables = list(variables)
        self.dt = np.timedelta64(dt_hours, "h")
        self.dt_seconds = float(dt_hours * 3600)
        self.advection_factor = float(advection_factor)
        self.diffusion_alpha = float(diffusion_alpha)
        self.relaxation_beta = float(relaxation_beta)
        self.pressure_coupling = float(pressure_coupling)

        self.grid = LatLonGrid(lat, lon)
        self._input_coords = coord_array(
            ("batch", "lead_time", "variable", "lat", "lon"),
            {
                "lead_time": np.array([np.timedelta64(0, "h")]),
                "variable": np.array(self.variables),
            },
            dynamic=("batch",),
            grid=self.grid,
        )
        nlat, nlon = len(lat), len(lon)
        self.register_buffer("center", climatology_mean.float().reshape(1, -1, 1, 1))
        self.register_buffer("scale", climatology_std.float().reshape(1, -1, 1, 1))

        # Grid spacing in meters at mid-latitude (~46.75 N)
        lat_rad = math.radians(float(np.mean(lat)))
        self.dx_m = abs(float(lon[1] - lon[0])) * 111320.0 * math.cos(lat_rad)
        self.dy_m = abs(float(lat[1] - lat[0])) * 111320.0

        # Base normalized [-1, 1] grid for F.grid_sample (x=lon, y=lat)
        ys = torch.linspace(-1.0, 1.0, nlat)
        xs = torch.linspace(-1.0, 1.0, nlon)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("base_grid", torch.stack([gx, gy], dim=-1).unsqueeze(0))

        # 3x3 isotropic smoothing kernel (simulating MSE autoregressive blur)
        k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d).view(1, 1, 3, 3)
        self.register_buffer("smooth_kernel", k2d)

        self._idx_u100 = self.variables.index("u100m")
        self._idx_v100 = self.variables.index("v100m")
        self._idx_u10 = self.variables.index("u10m")
        self._idx_v10 = self.variables.index("v10m")
        self._idx_msl = self.variables.index("msl")

    def input_coords(self) -> CoordinateSystem:
        return self._input_coords.copy()

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        lead = np.asarray(input_coords["lead_time"])
        return coord_array_like(input_coords, {"lead_time": lead + self.dt})

    def _step_tensor(self, x: torch.Tensor) -> torch.Tensor:
        # Collapse leading dims into batch B: (B, V, H, W)
        orig_shape = x.shape
        v, h, w = orig_shape[-3], orig_shape[-2], orig_shape[-1]
        flat = x.reshape(-1, v, h, w).float()
        b = flat.shape[0]

        u_adv = flat[:, self._idx_u100]  # eastward (m/s) -> +lon
        v_adv = flat[:, self._idx_v100]  # northward (m/s) -> -row (lat is descending)

        # Semi-Lagrangian departure point in normalized [-1, 1] coordinates
        du_norm = -(self.advection_factor * u_adv * self.dt_seconds / self.dx_m) * (2.0 / max(w - 1, 1))
        dv_norm = (self.advection_factor * v_adv * self.dt_seconds / self.dy_m) * (2.0 / max(h - 1, 1))
        sample_grid = self.base_grid.expand(b, -1, -1, -1).clone()
        sample_grid[..., 0] = (sample_grid[..., 0] + du_norm).clamp(-1.0, 1.0)
        sample_grid[..., 1] = (sample_grid[..., 1] + dv_norm).clamp(-1.0, 1.0)

        advected = F.grid_sample(
            flat, sample_grid, mode="bilinear", padding_mode="border", align_corners=True
        )

        # Weak geostrophic pressure-gradient acceleration (drives nonlinear/baroclinic wind response)
        msl = advected[:, self._idx_msl : self._idx_msl + 1]
        d_msl_dx = (F.pad(msl, (1, 1, 0, 0), mode="replicate")[..., :, 2:] - F.pad(msl, (1, 1, 0, 0), mode="replicate")[..., :, :-2]) / 2.0
        d_msl_dy = (F.pad(msl, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(msl, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / 2.0
        # Northern hemisphere geostrophic balance: u_g ~ -dp/dy, v_g ~ +dp/dx (lat descending flips dy sign)
        advected = advected.clone()
        advected[:, self._idx_u100 : self._idx_u100 + 1] += self.pressure_coupling * d_msl_dy
        advected[:, self._idx_v100 : self._idx_v100 + 1] += self.pressure_coupling * d_msl_dx
        advected[:, self._idx_u10 : self._idx_u10 + 1] += 0.65 * self.pressure_coupling * d_msl_dy
        advected[:, self._idx_v10 : self._idx_v10 + 1] += 0.65 * self.pressure_coupling * d_msl_dx

        # Deterministic MSE-like spatial diffusion (progressive high-wavenumber damping)
        padded = F.pad(advected, (1, 1, 1, 1), mode="replicate")
        kernel = self.smooth_kernel.expand(v, 1, 3, 3)
        smoothed = F.conv2d(padded, kernel, groups=v)
        out = (1.0 - self.diffusion_alpha) * advected + self.diffusion_alpha * smoothed

        # Mild synoptic relaxation toward regional climatology
        out = (1.0 - self.relaxation_beta) * out + self.relaxation_beta * self.center
        return out.reshape(orig_shape).to(x.dtype)

    @torch.inference_mode()
    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, None]:
        sig = self.output_coords(x)
        t, _ = x.e2s.to_torch()
        out = from_torch(self._step_tensor(t), sig)
        out.encoding = x.encoding.copy()
        return out, None

    @torch.inference_mode()
    def step(self, y: xr.DataArray, state: None) -> tuple[xr.DataArray, None]:
        return self.initialize(y)

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        return self.initialize(x)[0]

    @torch.inference_mode()
    def create_iterator(self, x: xr.DataArray) -> Generator[xr.DataArray, None, None]:
        yield from self._default_create_iterator(x)


def fetch_fcn_ic(
    arco: ARCO_ERA5, init_time: datetime, cache_dir: Path, device: torch.device
) -> xr.DataArray:
    """Fetch a 26-variable global FCN initial condition from ARCO-ERA5 using DerivedRH."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = init_time.strftime("%Y%m%d_%H")
    cache_path = cache_dir / f"fcn_ic_{tag}.npy"

    if cache_path.exists():
        arr = np.load(cache_path)
    else:
        fetch_vars = list(dict.fromkeys(ARCO_DIRECT_VARS + RH_SOURCE_VARS))
        raw = arco([init_time], fetch_vars)
        rh_dx = DerivedRH(levels=[500, 850])
        rh = rh_dx(raw.sel(variable=RH_SOURCE_VARS))
        full = xr.concat([raw.sel(variable=ARCO_DIRECT_VARS), rh], dim="variable")
        full = full.sel(variable=FCN_VARIABLES).isel(lat=slice(0, 720))
        arr = np.asarray(full.e2s.as_numpy().values, dtype=np.float32)
        np.save(cache_path, arr)

    t = torch.from_numpy(arr[:, None, :, :, :]).to(device=device, dtype=torch.float32)
    sig = coord_array(
        ("time", "lead_time", "variable", "lat", "lon"),
        {
            "time": np.array([np.datetime64(init_time)]),
            "lead_time": np.array([np.timedelta64(0, "h")]),
            "variable": np.array(FCN_VARIABLES),
        },
        grid="latlon-0.25deg-south-pole-excluded",
    )
    return from_torch(t, sig)


def fetch_truth_sequence(
    arco: ARCO_ERA5,
    init_time: datetime,
    nsteps: int,
    cache_dir: Path,
) -> tuple[dict[int, xr.DataArray], dict[int, xr.DataArray]]:
    """Fetch Switzerland + Alpine truth sequences from ARCO-ERA5 and cache locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{init_time.strftime('%Y%m%d_%H')}_n{nsteps}"
    cache_path = cache_dir / f"truth_alp_{tag}.nc"

    if cache_path.exists():
        alp_all = xr.open_dataarray(cache_path).load()
    else:
        valid_times = [init_time + timedelta(hours=6 * k) for k in range(nsteps + 1)]
        raw = arco(valid_times, EVAL_VARIABLES)
        alp_all = crop_box(
            raw, ALP_LAT_NORTH, ALP_LAT_SOUTH, ALP_LON_WEST, ALP_LON_EAST
        ).e2s.as_numpy()
        alp_all.to_netcdf(cache_path)

    ch_truth: dict[int, xr.DataArray] = {}
    alp_truth: dict[int, xr.DataArray] = {}
    for k in range(nsteps + 1):
        lead_h = 6 * k
        slc_alp = alp_all.isel(time=[k]).assign_coords(
            time=np.array([np.datetime64(init_time)])
        )
        slc_alp = slc_alp.expand_dims(
            lead_time=np.array([np.timedelta64(lead_h, "h")])
        ).transpose("time", "lead_time", "variable", "lat", "lon")
        alp_truth[lead_h] = slc_alp
        ch_truth[lead_h] = crop_box(
            slc_alp, CH_LAT_NORTH, CH_LAT_SOUTH, CH_LON_WEST, CH_LON_EAST
        )
    return ch_truth, alp_truth


def build_perturbation_and_model(
    method: str,
    params: dict[str, Any],
    base_model: Any,
    var_scale: torch.Tensor,
    seed: int,
) -> tuple[Any | None, Any]:
    """Construct (ic_perturbation, rollout_model) for one ablation method."""
    if method == "Det":
        return None, base_model

    if method == "M1_Gaussian":
        pert = Gaussian(noise_amplitude=float(params["sigma0"]), seed=seed)
        return pert, base_model

    if method == "M2_MultiScale":
        pert = MultiScaleVariablePerturbation(
            noise_amplitude=float(params["sigma_ic"]),
            bands=((2.5, 0.75), (1.0, 0.25)),
            variable_scales=var_scale,
            centred=True,
            clip_non_negative=True,
        )
        pert.set_rng(seed, reset=True)
        return pert, base_model

    if method == "M3_BredVector":
        seed_pert = MultiScaleVariablePerturbation(
            noise_amplitude=float(params["sigma_bv"]),
            bands=((2.5, 0.75), (1.0, 0.25)),
            variable_scales=var_scale,
            centred=True,
            clip_non_negative=True,
        )
        bv = BredVector(
            model=base_model,
            noise_amplitude=1.0,
            integration_steps=int(params["k_bv"]),
            ensemble_perturb=False,
            seeding_perturbation_method=seed_pert,
        )
        bv.set_rng(seed, reset=True)
        return bv, base_model

    if method == "M4_BV_Stochastic":
        ic_amp = float(params["alpha_ic"]) * float(params["sigma_bv_base"])
        seed_pert = MultiScaleVariablePerturbation(
            noise_amplitude=ic_amp,
            bands=((2.5, 0.75), (1.0, 0.25)),
            variable_scales=var_scale,
            centred=True,
            clip_non_negative=True,
        )
        bv = BredVector(
            model=base_model,
            noise_amplitude=1.0,
            integration_steps=int(params["k_bv"]),
            ensemble_perturb=False,
            seeding_perturbation_method=seed_pert,
        )
        bv.set_rng(seed, reset=True)
        stoch = StochasticRolloutWrapper(
            model=base_model,
            mode="hybrid",
            additive_amplitude=float(params["add_amp"]),
            sppt_std=float(params["sppt_std"]),
            sppt_clip=0.50,
            decorrelation_hours=float(params.get("tau_corr", 12.0)),
            backscatter_amplitude=float(params.get("bs_amp", 0.0)),
            backscatter_cutoff_ratio=0.35,
            variable_scales=var_scale,
            clip_non_negative=True,
            seed=seed + 5003,
        )
        return bv, stoch

    raise ValueError(f"Unknown method: {method}")


@torch.inference_mode()
def run_streaming_ensemble(
    method: str,
    params: dict[str, Any],
    base_model: Any,
    var_scale: torch.Tensor,
    model_kind: str,
    init_times: list[datetime],
    ics: dict[datetime, xr.DataArray],
    truths: dict[datetime, tuple[dict[int, xr.DataArray], dict[int, xr.DataArray]]],
    n_ensemble: int,
    batch_size: int,
    nsteps: int,
    base_seed: int,
    compute_lsd: bool = True,
) -> dict[str, Any]:
    """Run an ensemble rollout streamingly, cropping immediately to Switzerland."""
    t_start = time.perf_counter()
    evaluator = StreamingEnergyRiskEvaluator(
        ensemble_dimension="ensemble",
        use_lat_weights=True,
        wind_speed_thresholds=(3.0, 10.0, 15.0),
        wind_power_thresholds=(0.1, 0.5, 0.8),
        ramp_thresholds=(0.15, 0.25, 0.35),
        frost_threshold_kelvin=273.15,
        compute_lsd=compute_lsd,
    )

    m_actual = 1 if method == "Det" else n_ensemble
    b_actual = min(m_actual, batch_size)

    for init_idx, init_time in enumerate(init_times):
        x0_base = ics[init_time]
        ch_truth, alp_truth = truths[init_time]

        ch_step_members: dict[int, list[xr.DataArray]] = {
            6 * k: [] for k in range(nsteps + 1)
        }
        alp_step_members: dict[int, list[xr.DataArray]] = {
            6 * k: [] for k in range(nsteps + 1)
        }

        for b_start in range(0, m_actual, b_actual):
            mb = min(b_actual, m_actual - b_start)
            member_ids = np.arange(b_start, b_start + mb)
            seed = base_seed + 10007 * init_idx + 131 * b_start
            pert, model = build_perturbation_and_model(
                method, params, base_model, var_scale, seed
            )

            x0_t, _ = x0_base.e2s.to_torch()
            x_mb_t = x0_t.unsqueeze(0).expand(mb, -1, -1, -1, -1, -1).clone()
            if model_kind == "fcn":
                mb_sig = coord_array(
                    ("ensemble", "time", "lead_time", "variable", "lat", "lon"),
                    {
                        "ensemble": member_ids,
                        "time": x0_base.coords["time"].values,
                        "lead_time": x0_base.coords["lead_time"].values,
                        "variable": x0_base.coords["variable"].values,
                    },
                    grid="latlon-0.25deg-south-pole-excluded",
                )
            else:
                mb_sig = coord_array(
                    ("ensemble", "time", "lead_time", "variable", "lat", "lon"),
                    {
                        "ensemble": member_ids,
                        "time": x0_base.coords["time"].values,
                        "lead_time": x0_base.coords["lead_time"].values,
                        "variable": x0_base.coords["variable"].values,
                    },
                    grid=LatLonGrid(
                        x0_base.coords["lat"].values, x0_base.coords["lon"].values
                    ),
                )
            x_ic = from_torch(x_mb_t, mb_sig)

            if pert is not None:
                x_ic = pert(x_ic)

            sel_ic = x_ic.sel(variable=EVAL_VARIABLES).e2s.as_numpy()
            ch_step_members[0].append(
                crop_box(sel_ic, CH_LAT_NORTH, CH_LAT_SOUTH, CH_LON_WEST, CH_LON_EAST)
            )
            alp_step_members[0].append(
                crop_box(sel_ic, ALP_LAT_NORTH, ALP_LAT_SOUTH, ALP_LON_WEST, ALP_LON_EAST)
            )

            iterator = model.create_iterator(x_ic)
            try:
                for step_k in range(1, nsteps + 1):
                    y_step = next(iterator)
                    lead_h = 6 * step_k
                    sel_y = y_step.sel(variable=EVAL_VARIABLES).e2s.as_numpy()
                    ch_step_members[lead_h].append(
                        crop_box(sel_y, CH_LAT_NORTH, CH_LAT_SOUTH, CH_LON_WEST, CH_LON_EAST)
                    )
                    alp_step_members[lead_h].append(
                        crop_box(sel_y, ALP_LAT_NORTH, ALP_LAT_SOUTH, ALP_LON_WEST, ALP_LON_EAST)
                    )
            finally:
                iterator.close()
            del x_ic

        rkey = init_time.strftime("%Y%m%d_%H")
        evaluator.begin_rollout(rkey)
        for step_k in range(nsteps + 1):
            lead_h = 6 * step_k
            fc_ch = (
                ch_step_members[lead_h][0]
                if len(ch_step_members[lead_h]) == 1
                else xr.concat(ch_step_members[lead_h], dim="ensemble")
            )
            fc_alp = (
                alp_step_members[lead_h][0]
                if len(alp_step_members[lead_h]) == 1
                else xr.concat(alp_step_members[lead_h], dim="ensemble")
            )
            evaluator.update(
                fc_ch,
                ch_truth[lead_h],
                rollout_key=rkey,
                lsd_forecast=fc_alp,
                lsd_truth=alp_truth[lead_h],
            )
            ch_step_members[lead_h].clear()
            alp_step_members[lead_h].clear()

    out = evaluator.compute()
    out["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    out["method"] = method
    out["params"] = params
    out["n_ensemble"] = m_actual
    out["n_inits"] = len(init_times)
    out["nsteps"] = nsteps
    return out


def summarize_metrics(result: dict[str, Any]) -> dict[str, float]:
    """Aggregate positive-lead (>0h) summary metrics for calibration & tables."""
    per_lead = result["per_lead"]
    pos_leads = [h for h in sorted(per_lead.keys()) if h > 0.0]
    if not pos_leads:
        return {}

    def _avg(key: str, var: str) -> float:
        vals = [
            per_lead[h][key][var]
            for h in pos_leads
            if key in per_lead[h] and var in per_lead[h][key]
        ]
        return float(np.mean(vals)) if vals else float("nan")

    def _avg_thresh(key: str, thresh: str) -> float:
        vals = [
            per_lead[h][key][thresh]
            for h in pos_leads
            if key in per_lead[h] and thresh in per_lead[h][key]
        ]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "crps_ws100m": _avg("crps_fair", "ws100m"),
        "crps_wp100m": _avg("crps_fair", "wp100m"),
        "crps_t2m": _avg("crps_fair", "t2m"),
        "rmse_ws100m": _avg("rmse", "ws100m"),
        "rmse_t2m": _avg("rmse", "t2m"),
        "spread_ws100m": _avg("spread", "ws100m"),
        "spread_t2m": _avg("spread", "t2m"),
        "ssr_fair_ws100m": _avg("ssr_fair", "ws100m"),
        "ssr_fair_t2m": _avg("ssr_fair", "t2m"),
        "ssr_fair_mean": 0.5 * (_avg("ssr_fair", "ws100m") + _avg("ssr_fair", "t2m")),
        "lsd_ws100m_db": _avg("lsd_db", "u100m"),
        "ws100m_brier_10": _avg_thresh("ws100m_brier", "10"),
        "ramp_abs_brier_0.15": _avg_thresh("ramp_abs_brier", "0.15"),
        "ramp_down_brier_0.15": _avg_thresh("ramp_down_brier", "0.15"),
        "frost_brier": float(
            np.mean(
                [per_lead[h]["frost_brier"] for h in pos_leads if "frost_brier" in per_lead[h]]
            )
        ),
    }


def calibration_objective(
    summary: dict[str, float],
    det_summary: dict[str, float],
    lambda_ssr: float = 0.15,
    max_rmse_degradation: float = 0.05,
) -> tuple[float, bool]:
    """Composite Fair-CRPS + SSR calibration objective with 5% RMSE stability guard."""
    c_ws = summary["crps_ws100m"] / max(det_summary["crps_ws100m"], 1e-6)
    c_t2 = summary["crps_t2m"] / max(det_summary["crps_t2m"], 1e-6)
    ssr = summary["ssr_fair_mean"]
    rmse_ratio_ws = summary["rmse_ws100m"] / max(det_summary["rmse_ws100m"], 1e-6)
    rmse_ratio_t2 = summary["rmse_t2m"] / max(det_summary["rmse_t2m"], 1e-6)
    stable = (
        math.isfinite(c_ws)
        and math.isfinite(c_t2)
        and math.isfinite(ssr)
        and rmse_ratio_ws <= (1.0 + max_rmse_degradation)
        and rmse_ratio_t2 <= (1.0 + max_rmse_degradation)
    )
    score = 0.5 * (c_ws + c_t2) + lambda_ssr * abs(ssr - 1.0)
    if not stable:
        score += 10.0
    return float(score), bool(stable)


def bracketing_status(ssrs: list[float]) -> str:
    lo, hi = min(ssrs), max(ssrs)
    if lo <= 1.0 <= hi:
        return f"[OK: brackets SSR=1.0 ({lo:.2f}..{hi:.2f})]"
    if hi < 1.0:
        return f"[SHIFT UP: all under-dispersed ({lo:.2f}..{hi:.2f})]"
    return f"[SHIFT DOWN: all over-dispersed ({lo:.2f}..{hi:.2f})]"


def run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    device = select_device(args.device)
    print(f"[INFO] Device={device}, model={args.model}, mode={args.mode}")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arco = ARCO_ERA5(cache=True, verbose=False)

    # Mode configuration profiles
    if args.mode == "fcn_check":
        calib_dates = []
        test_dates = [datetime(2023, 11, 1, 0)]
        calib_m, calib_steps = 2, 2
        test_m, test_steps = 2, 2
        batch_size = 2
        k_bv_default = 1
    elif args.mode == "smoke":
        calib_dates = [datetime(2023, 10, 20, 0)]
        test_dates = [datetime(2023, 11, 1, 0)]
        calib_m = 4
        calib_steps = 4  # 24h
        test_m = 4
        test_steps = 6  # 36h
        batch_size = 2 if (device.type == "cpu" and args.model == "fcn") else 4
        k_bv_default = 2
    else:  # colab_t4 (6 held-out dates, M=20, 96h)
        calib_dates = [datetime(2023, 10, 20, 0), datetime(2023, 10, 26, 0)]
        test_dates = [
            datetime(2023, 11, 1, 0),
            datetime(2023, 11, 3, 0),
            datetime(2023, 11, 6, 0),
            datetime(2023, 11, 9, 0),
            datetime(2023, 12, 20, 0),
            datetime(2023, 12, 22, 0),
        ]
        calib_m = 8
        calib_steps = 12  # 72h (captures multi-day error growth for M4)
        test_m = 20
        test_steps = 16  # 96h (4 days)
        batch_size = 4 if args.model == "fcn" else 20
        k_bv_default = 3

    if args.calib_steps is not None:
        calib_steps = int(args.calib_steps)

    print("[INFO] Fetching ARCO-ERA5 Switzerland/Alpine truth sequences...")
    calib_truths = {t: fetch_truth_sequence(arco, t, calib_steps, cache_dir) for t in calib_dates}
    test_truths = {t: fetch_truth_sequence(arco, t, test_steps, cache_dir) for t in test_dates}

    if args.model == "fcn":
        print("[INFO] Loading pretrained FCN (nvidia/fourcastnet1)...")
        t0 = time.perf_counter()
        base_model = FCN.load_model(FCN.load_default_package()).to(device)
        base_model.eval()
        var_scale = base_model.scale.detach().cpu().float().reshape(-1)
        print(f"[INFO] FCN loaded in {time.perf_counter() - t0:.1f}s")
        calib_ics = {t: fetch_fcn_ic(arco, t, cache_dir, device) for t in calib_dates}
        test_ics = {t: fetch_fcn_ic(arco, t, cache_dir, device) for t in test_dates}
        model_label = "FCN (nvidia/fourcastnet1, 26 vars, 0.25 deg, 6h)"
    else:
        # Compute Alpine regional climatology mean/std purely from calibration dates (zero test leakage)
        ref_pool = calib_truths if calib_truths else test_truths
        stacked = np.stack(
            [alp[h].values for (_, alp) in ref_pool.values() for h in sorted(alp.keys())],
            axis=0,
        )  # (N, 1, 1, 6, 20, 33)
        clim_mean = torch.tensor(stacked.mean(axis=(0, 1, 2, 4, 5)), dtype=torch.float32)
        clim_std = torch.tensor(stacked.std(axis=(0, 1, 2, 4, 5)), dtype=torch.float32).clamp(min=1e-3)
        sample_alp = next(iter(ref_pool.values()))[1][0]
        base_model = RegionalAdvectionDiffusionPrognostic(
            lat=sample_alp.coords["lat"].values,
            lon=sample_alp.coords["lon"].values,
            variables=EVAL_VARIABLES,
            climatology_mean=clim_mean,
            climatology_std=clim_std,
            dt_hours=6,
        ).to(device)
        var_scale = clim_std
        calib_ics = {t: calib_truths[t][1][0] for t in calib_dates}
        test_ics = {t: test_truths[t][1][0] for t in test_dates}
        model_label = "RegionalAdvectionDiffusionPrognostic (Alpine 20x33, 6 vars, 0.25 deg, 6h)"

    # Fast live FCN end-to-end verification mode (no sweep; runs Det + M4_BV_Stochastic)
    if args.mode == "fcn_check":
        print("\n=== LIVE PRETRAINED FCN END-TO-END VERIFICATION (SWITZERLAND, ARCO-ERA5) ===")
        check_methods = [
            ("Det", {}),
            (
                "M4_BV_Stochastic",
                {
                    "alpha_ic": 0.65,
                    "sigma_bv_base": 0.08,
                    "k_bv": 1,
                    "sppt_std": 0.25,
                    "add_amp": 0.02,
                    "bs_amp": 0.02,
                    "tau_corr": 12.0,
                },
            ),
        ]
        test_results: dict[str, Any] = {}
        test_summaries: dict[str, dict[str, float]] = {}
        for idx, (m_name, params) in enumerate(check_methods):
            res = run_streaming_ensemble(
                m_name, params, base_model, var_scale, args.model, test_dates,
                test_ics, test_truths, n_ensemble=test_m, batch_size=batch_size,
                nsteps=test_steps, base_seed=5000 + idx,
            )
            sm = summarize_metrics(res)
            test_results[m_name] = res
            test_summaries[m_name] = sm
            print(
                f"  [FCN CHECK] {m_name:18s}: CRPS_ws={sm['crps_ws100m']:.3f}, "
                f"CRPS_t2m={sm['crps_t2m']:.3f}, SSR_ws={sm['ssr_fair_ws100m']:.3f}, "
                f"RMSE_ws={sm['rmse_ws100m']:.3f}, LSD={sm['lsd_ws100m_db']:.2f} dB "
                f"({res['wall_seconds']}s)"
            )
        payload = {
            "metadata": {
                "mode": args.mode,
                "model_kind": args.model,
                "model": model_label,
                "device": str(device),
                "test_dates": [d.isoformat() for d in test_dates],
                "test_m": test_m,
                "test_steps": test_steps,
            },
            "test_summaries": test_summaries,
            "test_results": test_results,
        }
        out_path = out_dir / "fcn_check_results.json"
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\n[DONE] Saved live FCN verification to {out_path}")
        return payload

    # --- STAGE 1: CALIBRATION & RANGE-FINDER SWEEP ---
    print("\n=== STAGE 1: CALIBRATION & RANGE-FINDER SWEEP ===")
    det_calib = run_streaming_ensemble(
        "Det", {}, base_model, var_scale, args.model, calib_dates, calib_ics, calib_truths,
        n_ensemble=1, batch_size=1, nsteps=calib_steps, base_seed=100,
    )
    det_calib_sum = summarize_metrics(det_calib)
    print(
        f"  Det (calib): CRPS_ws={det_calib_sum['crps_ws100m']:.3f}, "
        f"CRPS_t2m={det_calib_sum['crps_t2m']:.3f}, "
        f"RMSE_ws={det_calib_sum['rmse_ws100m']:.3f} ({det_calib['wall_seconds']}s)"
    )

    calib_records: dict[str, list[dict[str, Any]]] = {}
    winners: dict[str, dict[str, Any]] = {}

    def _eval_grid(method: str, grid: list[dict[str, Any]]) -> dict[str, Any]:
        recs = []
        best_rec = None
        for idx, p in enumerate(grid):
            res = run_streaming_ensemble(
                method, p, base_model, var_scale, args.model, calib_dates, calib_ics,
                calib_truths, n_ensemble=calib_m, batch_size=batch_size,
                nsteps=calib_steps, base_seed=1000 + 17 * idx,
            )
            sm = summarize_metrics(res)
            obj, stable = calibration_objective(sm, det_calib_sum)
            rec = {
                "params": p,
                "summary": sm,
                "objective": obj,
                "stable": stable,
                "wall_seconds": res["wall_seconds"],
            }
            recs.append(rec)
            print(
                f"  {method:16s} {p} -> J={obj:.3f} (stable={stable}), "
                f"CRPS_ws={sm['crps_ws100m']:.3f}, SSR={sm['ssr_fair_mean']:.3f}, "
                f"RMSE_ws={sm['rmse_ws100m']:.3f} ({res['wall_seconds']}s)"
            )
            if best_rec is None or obj < best_rec["objective"]:
                best_rec = rec
        calib_records[method] = recs
        assert best_rec is not None
        winners[method] = best_rec["params"]
        return best_rec

    # M1: Wide Isotropic Gaussian IC sweep (shifted upward for FCN per MPS range-finder)
    m1_grid = [{"sigma0": s} for s in ([0.05, 0.5, 2.0, 6.0] if args.model == "regional_advdiff" else [0.50, 2.0, 6.0, 15.0])]
    _eval_grid("M1_Gaussian", m1_grid)

    # M2: Multi-Scale Variable-Aware IC (fraction of climatological std)
    m2_grid = [{"sigma_ic": s} for s in ([0.05, 0.20, 0.50, 1.00] if args.model == "regional_advdiff" else [0.02, 0.05, 0.09, 0.15])]
    _eval_grid("M2_MultiScale", m2_grid)

    # M3: Bred Vector IC (seeded by M2)
    m3_grid = [{"sigma_bv": s, "k_bv": k_bv_default} for s in ([0.10, 0.40, 0.85, 1.40] if args.model == "regional_advdiff" else [0.015, 0.035, 0.06, 0.12])]
    best_m3 = _eval_grid("M3_BredVector", m3_grid)
    if args.mode == "colab_t4":
        alt = {"sigma_bv": best_m3["params"]["sigma_bv"], "k_bv": 2}
        res_alt = run_streaming_ensemble(
            "M3_BredVector", alt, base_model, var_scale, args.model, calib_dates, calib_ics,
            calib_truths, n_ensemble=calib_m, batch_size=batch_size, nsteps=calib_steps, base_seed=1999,
        )
        sm_alt = summarize_metrics(res_alt)
        obj_alt, st_alt = calibration_objective(sm_alt, det_calib_sum)
        rec_alt = {"params": alt, "summary": sm_alt, "objective": obj_alt, "stable": st_alt, "wall_seconds": res_alt["wall_seconds"]}
        calib_records["M3_BredVector"].append(rec_alt)
        if obj_alt < best_m3["objective"]:
            best_m3 = rec_alt
            winners["M3_BredVector"] = alt

    sigma_bv_star = best_m3["params"]["sigma_bv"]
    k_bv_star = best_m3["params"]["k_bv"]

    # M4: Coupled IC-vs-Rollout Variance-Split Sweep (centered on MPS-verified stable ridge)
    alphas = [0.30, 0.90] if args.mode == "smoke" else [0.30, 0.60, 0.90]
    rollout_tiers = (
        [(0.15, 0.05), (0.30, 0.14), (0.45, 0.26)]
        if args.model == "regional_advdiff"
        else ([(0.08, 0.0), (0.15, 0.005), (0.24, 0.015)] if args.mode == "smoke" else [(0.08, 0.0), (0.15, 0.005), (0.24, 0.015)])
    )
    m4_grid = [
        {
            "alpha_ic": a,
            "sigma_bv_base": sigma_bv_star,
            "k_bv": k_bv_star,
            "sppt_std": sppt,
            "add_amp": add_a,
            "bs_amp": 0.0,
            "tau_corr": 12.0,
        }
        for a in alphas
        for (sppt, add_a) in rollout_tiers
    ]
    best_m4 = _eval_grid("M4_BV_Stochastic", m4_grid)

    # Backscatter sweep at winning (alpha_ic, sppt_std, add_amp)
    bs_candidates = (
        [0.06, 0.14] if args.model == "regional_advdiff" else ([0.015] if args.mode == "smoke" else [0.01, 0.025])
    )
    for bs_idx, bs_val in enumerate(bs_candidates):
        cand = dict(best_m4["params"])
        cand["bs_amp"] = bs_val
        res_bs = run_streaming_ensemble(
            "M4_BV_Stochastic", cand, base_model, var_scale, args.model, calib_dates,
            calib_ics, calib_truths, n_ensemble=calib_m, batch_size=batch_size,
            nsteps=calib_steps, base_seed=2500 + bs_idx,
        )
        sm_bs = summarize_metrics(res_bs)
        obj_bs, st_bs = calibration_objective(sm_bs, det_calib_sum)
        rec_bs = {"params": cand, "summary": sm_bs, "objective": obj_bs, "stable": st_bs, "wall_seconds": res_bs["wall_seconds"]}
        calib_records["M4_BV_Stochastic"].append(rec_bs)
        print(
            f"  M4_BV_Stochastic (bs={bs_val}) -> J={obj_bs:.3f} (stable={st_bs}), "
            f"CRPS_ws={sm_bs['crps_ws100m']:.3f}, SSR={sm_bs['ssr_fair_mean']:.3f}, "
            f"LSD={sm_bs['lsd_ws100m_db']:.3f} dB"
        )
        if obj_bs < best_m4["objective"]:
            best_m4 = rec_bs
            winners["M4_BV_Stochastic"] = cand

    bracketing_report: dict[str, str] = {}
    print("\n=== PARAMETER-SPACE BRACKETING REPORT ===")
    for m_name, recs in calib_records.items():
        ssrs = [r["summary"]["ssr_fair_mean"] for r in recs]
        status = bracketing_status(ssrs)
        bracketing_report[m_name] = status
        print(f"  {m_name:18s}: {status} | winner={winners[m_name]}")

    # --- STAGE 2: HELD-OUT EVALUATION (Frozen winners, Nov-Dec 2023) ---
    print("\n=== STAGE 2: HELD-OUT SWITZERLAND EVALUATION ===")
    test_results = {}
    test_summaries = {}

    for m_idx, method in enumerate(["Det", "M1_Gaussian", "M2_MultiScale", "M3_BredVector", "M4_BV_Stochastic"]):
        p = {} if method == "Det" else winners[method]
        res = run_streaming_ensemble(
            method, p, base_model, var_scale, args.model, test_dates, test_ics,
            test_truths, n_ensemble=test_m, batch_size=batch_size, nsteps=test_steps,
            base_seed=9000 + 37 * m_idx,
        )
        sm = summarize_metrics(res)
        test_results[method] = res
        test_summaries[method] = sm
        print(
            f"  [TEST] {method:18s}: CRPS_ws={sm['crps_ws100m']:.3f}, "
            f"CRPS_t2m={sm['crps_t2m']:.3f}, SSR_ws={sm['ssr_fair_ws100m']:.3f}, "
            f"SSR_t2m={sm['ssr_fair_t2m']:.3f}, RMSE_ws={sm['rmse_ws100m']:.3f}, "
            f"RampBrier={sm['ramp_abs_brier_0.15']:.4f}, LSD={sm['lsd_ws100m_db']:.2f} dB "
            f"({res['wall_seconds']}s)"
        )
        gc.collect()

    payload = {
        "metadata": {
            "mode": args.mode,
            "model_kind": args.model,
            "model": model_label,
            "device": str(device),
            "truth": "ARCO-ERA5 (gs://gcp-public-data-arco-era5)",
            "region_primary": {
                "name": "Switzerland",
                "lat": [CH_LAT_NORTH, CH_LAT_SOUTH],
                "lon": [CH_LON_WEST, CH_LON_EAST],
                "shape": [9, 20],
            },
            "region_lsd": {
                "name": "Swiss-Alpine Padded Tile",
                "lat": [ALP_LAT_NORTH, ALP_LAT_SOUTH],
                "lon": [ALP_LON_WEST, ALP_LON_EAST],
                "shape": [20, 33],
            },
            "calib_dates": [d.isoformat() for d in calib_dates],
            "test_dates": [d.isoformat() for d in test_dates],
            "calib_m": calib_m,
            "calib_steps": calib_steps,
            "test_m": test_m,
            "test_steps": test_steps,
        },
        "det_calib_summary": det_calib_sum,
        "calibration_records": calib_records,
        "bracketing_report": bracketing_report,
        "winners": winners,
        "test_summaries": test_summaries,
        "test_results": test_results,
    }

    out_name = f"{args.model}_{args.mode}_results.json"
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved full results to {out_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("fcn", "regional_advdiff"),
        default="fcn",
        help="Prognostic backend: pretrained global FCN or fast regional Alpine advection-diffusion.",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "colab_t4", "fcn_check"),
        default="smoke",
        help="Execution profile: fast range-finder smoke, full <=1h Colab T4, or live FCN check.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Compute device (default: auto selects cuda -> mps -> cpu).",
    )
    parser.add_argument(
        "--calib-steps",
        type=int,
        default=None,
        help="Optional override for calibration rollout steps (each step = 6h).",
    )
    parser.add_argument(
        "--cache-dir",
        default=".cache/ablation_data",
        help="Local cache directory for fetched ARCO-ERA5 ICs and Switzerland truth.",
    )
    parser.add_argument(
        "--out-dir",
        default="deliverables/results",
        help="Output directory for JSON ablation results.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_ablation(parse_args())
