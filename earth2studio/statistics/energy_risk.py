# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import xarray as xr

from earth2studio.models.dx.energy import DerivedWindPower
from earth2studio.run.work import WorkItem
from earth2studio.statistics.brier import brier_score
from earth2studio.statistics.crps import crps
from earth2studio.statistics.lsd import log_spectral_distance
from earth2studio.statistics.moments import mean
from earth2studio.statistics.rmse import skill_spread
from earth2studio.statistics.weights import lat_weight
from earth2studio.utils.cupy import from_torch


def _lead_key(lead: np.timedelta64 | int | float) -> int:
    """Normalize a lead time to integer hours (or nanoseconds if sub-hourly)."""
    if isinstance(lead, np.timedelta64):
        return int(np.asarray(lead, dtype="timedelta64[ns]").astype(np.int64))
    return int(round(float(lead) * 3.6e12))


def _strip_single_lead(da: xr.DataArray) -> tuple[xr.DataArray, int]:
    """Ensure ``lead_time`` has length 1 and drop it, returning ``(da, lead_ns)``."""
    if "lead_time" not in da.dims:
        return da, 0
    if da.sizes["lead_time"] != 1:
        raise ValueError(
            f"StreamingEnergyRiskEvaluator expects 1 lead_time per update, got {da.sizes['lead_time']}"
        )
    lt_ns = _lead_key(da.coords["lead_time"].values[0])
    return da.isel(lead_time=0, drop=True), lt_ns


def _ensure_time_dim(da: xr.DataArray) -> xr.DataArray:
    if "time" in da.dims:
        return da
    return da.expand_dims(time=np.array([np.datetime64("1970-01-01T00:00:00")]))


def _lat_weights_2d(da: xr.DataArray, device: torch.device) -> torch.Tensor:
    lat_t = torch.tensor(
        np.asarray(da.coords["lat"].values, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    w_lat = lat_weight(lat_t)
    return w_lat[:, None].expand(da.sizes["lat"], da.sizes["lon"]).contiguous()


def _tensor_nbytes(da: xr.DataArray | None) -> int:
    if da is None:
        return 0
    t, _ = da.e2s.to_torch()
    return int(t.numel() * t.element_size())


@dataclass
class _LeadAccumulators:
    """Per-lead-time O(1)-memory running accumulators composing earth2studio primitives."""

    crps_fair_mean: mean
    crps_emp_mean: mean
    skill_spread_mean: mean
    lsd_metric: log_spectral_distance | None = None
    ws_brier_mean: mean | None = None
    wp_brier_mean: mean | None = None
    ramp_abs_brier_mean: mean | None = None
    ramp_down_brier_mean: mean | None = None
    frost_brier_mean: mean | None = None
    ws_exceed_fc_mean: mean | None = None
    ws_exceed_obs_mean: mean | None = None
    ramp_down_fc_mean: mean | None = None
    ramp_down_obs_mean: mean | None = None
    n_samples: int = 0
    ensemble_size: int = 0
    latest_crps_fair: xr.DataArray | None = None
    latest_crps_emp: xr.DataArray | None = None
    latest_skill_spread: xr.DataArray | None = None
    latest_lsd: xr.DataArray | None = None
    latest_ws_brier: xr.DataArray | None = None
    latest_wp_brier: xr.DataArray | None = None
    latest_ramp_abs_brier: xr.DataArray | None = None
    latest_ramp_down_brier: xr.DataArray | None = None
    latest_frost_brier: xr.DataArray | None = None
    latest_ws_exceed_fc: xr.DataArray | None = None
    latest_ws_exceed_obs: xr.DataArray | None = None
    latest_ramp_down_fc: xr.DataArray | None = None
    latest_ramp_down_obs: xr.DataArray | None = None


class StreamingEnergyRiskEvaluator:
    """Streaming ensemble verification and energy tail-risk evaluator.

    Processes forecast/truth pairs **one lead step at a time** so host/GPU
    memory stays :math:`O(1)` in both rollout length :math:`L` and number of
    initialization times :math:`N_{\\text{init}}`. Strictly composes existing
    ``earth2studio.statistics`` primitives (``crps``, ``skill_spread``,
    ``brier_score``, ``log_spectral_distance``, ``mean``, ``lat_weight``) and
    :class:`~earth2studio.models.dx.energy.DerivedWindPower` without
    reimplementing standard scoring math.

    Computed metrics per lead time:

    - **Fair CRPS** (``crps(fair=True)``) and **Empirical CRPS** (``fair=False``)
    - **Ensemble-mean RMSE**, **Ensemble Spread**, raw **Spread-Skill Ratio**,
      and Fortin et al. (2014) finite-ensemble corrected
      :math:`\\text{SSR}_{\\text{fair}} = \\sqrt{\\frac{M+1}{M}} \\cdot \\text{SSR}_{\\text{raw}}`
    - **Log-Spectral Distance (LSD, dB)** measuring high-wavenumber blur
    - **Wind-speed & wind-power threshold exceedance Brier scores** and
      calibration probabilities (e.g., cut-in / rated / storm wind)
    - **Streaming wind-power ramp exceedance** :math:`P(|\\Delta P| \\ge \\rho)`
      and **down-ramp tail risk** :math:`P(\\Delta P \\le -\\rho)` by caching
      only the immediately preceding step's wind-power field :math:`P_{k-1}`
    - **Cold-snap / frost risk** :math:`P(T_{2\\text{m}} \\le T_{\\text{frost}})`

    Parameters
    ----------
    ensemble_dimension : str, optional
        Name of the ensemble dimension in forecasts, by default ``"ensemble"``.
    use_lat_weights : bool, optional
        Weight spatial averages by :func:`~earth2studio.statistics.lat_weight`,
        by default True.
    wind_speed_thresholds : Sequence[float], optional
        100 m wind-speed exceedance thresholds (m/s), by default
        ``(3.0, 10.0, 15.0)``.
    wind_power_thresholds : Sequence[float], optional
        Normalized wind-power capacity-factor exceedance thresholds in
        ``[0, 1]``, by default ``(0.1, 0.5, 0.8)``.
    ramp_thresholds : Sequence[float], optional
        Single-step wind-power ramp magnitude thresholds (fraction of rated
        capacity), by default ``(0.15, 0.25, 0.35)``.
    frost_threshold_kelvin : float, optional
        2 m temperature frost threshold in Kelvin, by default 273.15 (0 C).
    compute_lsd : bool, optional
        Compute radially averaged 2D Log-Spectral Distance (dB), by default True.
    wind_power_dx : DerivedWindPower | None, optional
        Optional custom :class:`DerivedWindPower` instance for deriving
        ``ws100m`` and ``wp100m`` when only ``(u100m, v100m)`` are supplied.
    """

    def __init__(
        self,
        ensemble_dimension: str = "ensemble",
        use_lat_weights: bool = True,
        wind_speed_thresholds: Sequence[float] = (3.0, 10.0, 15.0),
        wind_power_thresholds: Sequence[float] = (0.1, 0.5, 0.8),
        ramp_thresholds: Sequence[float] = (0.15, 0.25, 0.35),
        frost_threshold_kelvin: float = 273.15,
        compute_lsd: bool = True,
        wind_power_dx: DerivedWindPower | None = None,
    ) -> None:
        self.ensemble_dimension = ensemble_dimension
        self.use_lat_weights = bool(use_lat_weights)
        self.wind_speed_thresholds = tuple(float(t) for t in wind_speed_thresholds)
        self.wind_power_thresholds = tuple(float(t) for t in wind_power_thresholds)
        self.ramp_thresholds = tuple(float(t) for t in ramp_thresholds)
        self.frost_threshold_kelvin = float(frost_threshold_kelvin)
        self.compute_lsd = bool(compute_lsd)
        self._wind_power_dx = wind_power_dx

        self._accumulators: dict[int, _LeadAccumulators] = {}
        # Single-frame previous wind-power cache keyed by rollout/stream key
        self._prev_wp_fc: dict[str, xr.DataArray] = {}
        self._prev_wp_obs: dict[str, xr.DataArray] = {}
        self._peak_cache_bytes: int = 0

    def reset(self) -> None:
        """Clear all running accumulators and previous-frame ramp caches."""
        self._accumulators.clear()
        self._prev_wp_fc.clear()
        self._prev_wp_obs.clear()
        self._peak_cache_bytes = 0

    def begin_rollout(self, rollout_key: str = "default") -> None:
        """Clear the single-step previous wind-power cache for ``rollout_key``."""
        self._prev_wp_fc.pop(rollout_key, None)
        self._prev_wp_obs.pop(rollout_key, None)

    @property
    def peak_cache_bytes(self) -> int:
        """Peak bytes held in the evaluator's spatial ramp cache."""
        return self._peak_cache_bytes

    def _get_acc(self, lead_ns: int) -> _LeadAccumulators:
        if lead_ns not in self._accumulators:
            self._accumulators[lead_ns] = _LeadAccumulators(
                crps_fair_mean=mean(["time"], batch_update=True),
                crps_emp_mean=mean(["time"], batch_update=True),
                skill_spread_mean=mean(["time"], batch_update=True),
                lsd_metric=(
                    log_spectral_distance(
                        reduction_dimensions=[self.ensemble_dimension, "time"],
                        ensemble_dimension=self.ensemble_dimension,
                        batch_update=True,
                    )
                    if self.compute_lsd
                    else None
                ),
            )
        return self._accumulators[lead_ns]

    def _ensure_energy_vars(self, da: xr.DataArray) -> xr.DataArray:
        """Augment ``da`` with ``ws100m`` and ``wp100m`` via DerivedWindPower if needed."""
        if "variable" not in da.dims:
            return da
        existing = set(str(v) for v in da.coords["variable"].values)
        if "ws100m" in existing and "wp100m" in existing:
            return da
        if not {"u100m", "v100m"}.issubset(existing):
            return da

        dx = self._wind_power_dx
        if dx is None:
            from earth2studio.grids import LatLonGrid

            grid = LatLonGrid(da.coords["lat"].values, da.coords["lon"].values)
            dx = DerivedWindPower(grid=grid)
        uv = da.sel(variable=["u100m", "v100m"])
        derived = dx(uv)
        # Drop any already-present derived variables before concatenating
        add_vars = [v for v in derived.coords["variable"].values if str(v) not in existing]
        if not add_vars:
            return da
        derived = derived.sel(variable=add_vars)
        # Concatenate in Torch on the input device to preserve backend
        a_t, _ = da.e2s.to_torch()
        b_t, _ = derived.e2s.to_torch()
        var_axis = da.dims.index("variable")
        cat_t = torch.cat([a_t, b_t.to(a_t.device, a_t.dtype)], dim=var_axis)
        new_vars = np.concatenate(
            [da.coords["variable"].values, derived.coords["variable"].values]
        )
        new_coords = {k: v.values for k, v in da.coords.items() if k != "variable"}
        new_coords["variable"] = new_vars
        from collections import OrderedDict

        sig = OrderedDict((d, new_coords[d]) for d in da.dims)
        return from_torch(cat_t, sig)

    @torch.inference_mode()
    def update(
        self,
        forecast: xr.DataArray,
        truth: xr.DataArray,
        rollout_key: str = "default",
        lsd_forecast: xr.DataArray | None = None,
        lsd_truth: xr.DataArray | None = None,
    ) -> None:
        """Ingest one lead step of ensemble forecast and matching truth.

        Parameters
        ----------
        forecast : xr.DataArray
            Ensemble forecast with dimensions including ``ensemble``, ``lat``,
            ``lon`` (and optional single-element ``lead_time``, ``time``,
            ``variable``).
        truth : xr.DataArray
            Verification array with the same dimensions as ``forecast`` except
            ``ensemble``.
        rollout_key : str, optional
            Identifier separating independent rollouts for single-step ramp
            caching, by default ``"default"``.
        lsd_forecast : xr.DataArray | None, optional
            Optional padded-domain forecast used solely for 2D FFT LSD (useful
            when the primary evaluation box is very small, e.g., Switzerland).
        lsd_truth : xr.DataArray | None, optional
            Optional padded-domain truth paired with ``lsd_forecast``.
        """
        fc, lead_ns = _strip_single_lead(forecast)
        obs, _ = _strip_single_lead(truth)
        fc = _ensure_time_dim(fc)
        obs = _ensure_time_dim(obs)

        # Derive ws100m and wp100m on the fly via DerivedWindPower (reusing DerivedWS)
        fc = self._ensure_energy_vars(fc)
        obs = self._ensure_energy_vars(obs)

        if self.ensemble_dimension not in fc.dims:
            raise ValueError(
                f"Forecast must contain ensemble dimension {self.ensemble_dimension!r}"
            )

        ens_size = fc.sizes[self.ensemble_dimension]
        acc = self._get_acc(lead_ns)
        acc.ensemble_size = ens_size
        acc.n_samples += fc.sizes["time"]

        fc_t, _ = fc.e2s.to_torch()
        weights_2d = _lat_weights_2d(fc, fc_t.device) if self.use_lat_weights else None

        # 1. CRPS (fair & empirical) via earth2studio.statistics.crps
        crps_fair_op = crps(
            ensemble_dimension=self.ensemble_dimension,
            reduction_dimensions=["lat", "lon"],
            weights=weights_2d,
            fair=(ens_size >= 2),
        )
        crps_emp_op = crps(
            ensemble_dimension=self.ensemble_dimension,
            reduction_dimensions=["lat", "lon"],
            weights=weights_2d,
            fair=False,
        )
        acc.latest_crps_fair = acc.crps_fair_mean(crps_fair_op(fc, obs))
        acc.latest_crps_emp = acc.crps_emp_mean(crps_emp_op(fc, obs))

        # 2. Skill (MSE) and Spread (Variance) via earth2studio.statistics.skill_spread
        ss_op = skill_spread(
            ensemble_dimension=self.ensemble_dimension,
            reduction_dimensions=["lat", "lon"],
            reduction_weights=weights_2d,
        )
        acc.latest_skill_spread = acc.skill_spread_mean(ss_op(fc, obs))

        # 3. Log-Spectral Distance (blur metric) via earth2studio.statistics.log_spectral_distance
        if acc.lsd_metric is not None:
            l_fc = (
                _ensure_time_dim(_strip_single_lead(lsd_forecast)[0])
                if lsd_forecast is not None
                else fc
            )
            l_obs = (
                _ensure_time_dim(_strip_single_lead(lsd_truth)[0])
                if lsd_truth is not None
                else obs
            )
            if l_fc.sizes["lat"] >= 4 and l_fc.sizes["lon"] >= 4:
                acc.latest_lsd = acc.lsd_metric(l_fc, l_obs)

        # 4. Energy threshold exceedance Brier scores & calibration probabilities
        if "variable" in fc.dims:
            var_set = set(str(v) for v in fc.coords["variable"].values)

            if "ws100m" in var_set and self.wind_speed_thresholds:
                ws_fc = fc.sel(variable="ws100m", drop=True)
                ws_obs = obs.sel(variable="ws100m", drop=True)
                bs_ws = brier_score(
                    reduction_dimensions=["lat", "lon"],
                    thresholds=self.wind_speed_thresholds,
                    ensemble_dimension=self.ensemble_dimension,
                )
                if acc.ws_brier_mean is None:
                    acc.ws_brier_mean = mean(["time"], batch_update=True)
                    acc.ws_exceed_fc_mean = mean(["time", "lat", "lon"], batch_update=True)
                    acc.ws_exceed_obs_mean = mean(["time", "lat", "lon"], batch_update=True)
                acc.latest_ws_brier = acc.ws_brier_mean(bs_ws(ws_fc, ws_obs))

                # Track mean exceedance probability vs realized base rate
                ws_fc_t, _ = ws_fc.e2s.to_torch()
                ws_obs_t, _ = ws_obs.e2s.to_torch()
                edim = ws_fc.dims.index(self.ensemble_dimension)
                p_fc = bs_ws._exceedance_probability(ws_fc_t, edim)
                p_obs = bs_ws._exceedance_probability(ws_obs_t, None)
                from earth2studio.statistics.utils import _output_signature

                sig = _output_signature(
                    ws_obs, add={"threshold": np.asarray(self.wind_speed_thresholds, dtype=np.float32)}
                )
                acc.latest_ws_exceed_fc = acc.ws_exceed_fc_mean(from_torch(p_fc, sig))
                acc.latest_ws_exceed_obs = acc.ws_exceed_obs_mean(from_torch(p_obs, sig))

            if "wp100m" in var_set:
                wp_fc = fc.sel(variable="wp100m", drop=True)
                wp_obs = obs.sel(variable="wp100m", drop=True)

                if self.wind_power_thresholds:
                    bs_wp = brier_score(
                        reduction_dimensions=["lat", "lon"],
                        thresholds=self.wind_power_thresholds,
                        ensemble_dimension=self.ensemble_dimension,
                    )
                    if acc.wp_brier_mean is None:
                        acc.wp_brier_mean = mean(["time"], batch_update=True)
                    acc.latest_wp_brier = acc.wp_brier_mean(bs_wp(wp_fc, wp_obs))

                # 5. Streaming wind-power ramp exceedance using O(1) 1-frame cache
                if rollout_key in self._prev_wp_fc and self.ramp_thresholds:
                    prev_fc = self._prev_wp_fc[rollout_key]
                    prev_obs = self._prev_wp_obs[rollout_key]
                    if prev_fc.shape == wp_fc.shape and prev_obs.shape == wp_obs.shape:
                        fc_now, _ = wp_fc.e2s.to_torch()
                        fc_prev, _ = prev_fc.e2s.to_torch()
                        obs_now, _ = wp_obs.e2s.to_torch()
                        obs_prev, _ = prev_obs.e2s.to_torch()

                        delta_fc = fc_now - fc_prev.to(fc_now.device, fc_now.dtype)
                        delta_obs = obs_now - obs_prev.to(obs_now.device, obs_now.dtype)

                        abs_fc_da = from_torch(torch.abs(delta_fc), wp_fc)
                        abs_obs_da = from_torch(torch.abs(delta_obs), wp_obs)
                        # Down-ramp: -(P_k - P_{k-1}) >= rho  <=>  P_k - P_{k-1} <= -rho
                        down_fc_da = from_torch(-delta_fc, wp_fc)
                        down_obs_da = from_torch(-delta_obs, wp_obs)

                        bs_ramp = brier_score(
                            reduction_dimensions=["lat", "lon"],
                            thresholds=self.ramp_thresholds,
                            ensemble_dimension=self.ensemble_dimension,
                        )
                        if acc.ramp_abs_brier_mean is None:
                            acc.ramp_abs_brier_mean = mean(["time"], batch_update=True)
                            acc.ramp_down_brier_mean = mean(["time"], batch_update=True)
                            acc.ramp_down_fc_mean = mean(["time", "lat", "lon"], batch_update=True)
                            acc.ramp_down_obs_mean = mean(["time", "lat", "lon"], batch_update=True)
                        acc.latest_ramp_abs_brier = acc.ramp_abs_brier_mean(
                            bs_ramp(abs_fc_da, abs_obs_da)
                        )
                        acc.latest_ramp_down_brier = acc.ramp_down_brier_mean(
                            bs_ramp(down_fc_da, down_obs_da)
                        )

                        edim = down_fc_da.dims.index(self.ensemble_dimension)
                        p_down_fc = bs_ramp._exceedance_probability(
                            down_fc_da.e2s.to_torch()[0], edim
                        )
                        p_down_obs = bs_ramp._exceedance_probability(
                            down_obs_da.e2s.to_torch()[0], None
                        )
                        from earth2studio.statistics.utils import _output_signature

                        sig_r = _output_signature(
                            wp_obs,
                            add={"threshold": np.asarray(self.ramp_thresholds, dtype=np.float32)},
                        )
                        acc.latest_ramp_down_fc = acc.ramp_down_fc_mean(
                            from_torch(p_down_fc, sig_r)
                        )
                        acc.latest_ramp_down_obs = acc.ramp_down_obs_mean(
                            from_torch(p_down_obs, sig_r)
                        )

                # Overwrite single previous frame -> O(1) memory in rollout length
                self._prev_wp_fc[rollout_key] = wp_fc
                self._prev_wp_obs[rollout_key] = wp_obs
                current_bytes = sum(
                    _tensor_nbytes(v) for v in self._prev_wp_fc.values()
                ) + sum(_tensor_nbytes(v) for v in self._prev_wp_obs.values())
                self._peak_cache_bytes = max(self._peak_cache_bytes, current_bytes)

            if "t2m" in var_set:
                # Frost event: t2m <= T_frost  <=>  -t2m >= -T_frost
                t_fc = fc.sel(variable="t2m", drop=True)
                t_obs = obs.sel(variable="t2m", drop=True)
                neg_fc = from_torch(-t_fc.e2s.to_torch()[0], t_fc)
                neg_obs = from_torch(-t_obs.e2s.to_torch()[0], t_obs)
                bs_frost = brier_score(
                    reduction_dimensions=["lat", "lon"],
                    thresholds=[-self.frost_threshold_kelvin],
                    ensemble_dimension=self.ensemble_dimension,
                )
                if acc.frost_brier_mean is None:
                    acc.frost_brier_mean = mean(["time"], batch_update=True)
                acc.latest_frost_brier = acc.frost_brier_mean(bs_frost(neg_fc, neg_obs))

    def compute(self) -> dict[str, Any]:
        """Finalize and return structured per-lead and summary metrics."""
        leads_ns = sorted(self._accumulators.keys())
        per_lead: dict[float, dict[str, Any]] = {}

        for lt_ns in leads_ns:
            acc = self._accumulators[lt_ns]
            lead_h = round(lt_ns / 3.6e12, 4)
            entry: dict[str, Any] = {
                "lead_hours": lead_h,
                "n_samples": acc.n_samples,
                "ensemble_size": acc.ensemble_size,
            }

            if acc.latest_crps_fair is not None:
                entry["crps_fair"] = _to_var_dict(acc.latest_crps_fair)
            if acc.latest_crps_emp is not None:
                entry["crps_empirical"] = _to_var_dict(acc.latest_crps_emp)

            if acc.latest_skill_spread is not None:
                ss = acc.latest_skill_spread.e2s.as_numpy()
                mse_arr = ss.sel(metric="mse")
                var_arr = ss.sel(metric="variance")
                rmse_vals = np.sqrt(np.maximum(mse_arr.values, 0.0))
                spread_vals = np.sqrt(np.maximum(var_arr.values, 0.0))
                m = max(acc.ensemble_size, 1)
                fortin_factor = math.sqrt((m + 1.0) / m) if m >= 2 else 1.0
                ssr_raw = np.divide(
                    spread_vals,
                    rmse_vals,
                    out=np.zeros_like(spread_vals),
                    where=rmse_vals > 1e-12,
                )
                ssr_fair = ssr_raw * fortin_factor
                entry["rmse"] = _array_to_var_dict(rmse_vals, mse_arr)
                entry["spread"] = _array_to_var_dict(spread_vals, var_arr)
                entry["ssr_raw"] = _array_to_var_dict(ssr_raw, mse_arr)
                entry["ssr_fair"] = _array_to_var_dict(ssr_fair, mse_arr)

            if acc.latest_lsd is not None:
                entry["lsd_db"] = _to_var_dict(acc.latest_lsd)
            if acc.latest_ws_brier is not None:
                entry["ws100m_brier"] = _to_threshold_dict(acc.latest_ws_brier)
            if acc.latest_ws_exceed_fc is not None and acc.latest_ws_exceed_obs is not None:
                entry["ws100m_exceed_prob_fc"] = _to_threshold_dict(acc.latest_ws_exceed_fc)
                entry["ws100m_exceed_rate_obs"] = _to_threshold_dict(acc.latest_ws_exceed_obs)
            if acc.latest_wp_brier is not None:
                entry["wp100m_brier"] = _to_threshold_dict(acc.latest_wp_brier)
            if acc.latest_ramp_abs_brier is not None:
                entry["ramp_abs_brier"] = _to_threshold_dict(acc.latest_ramp_abs_brier)
            if acc.latest_ramp_down_brier is not None:
                entry["ramp_down_brier"] = _to_threshold_dict(acc.latest_ramp_down_brier)
            if acc.latest_ramp_down_fc is not None and acc.latest_ramp_down_obs is not None:
                entry["ramp_down_prob_fc"] = _to_threshold_dict(acc.latest_ramp_down_fc)
                entry["ramp_down_rate_obs"] = _to_threshold_dict(acc.latest_ramp_down_obs)
            if acc.latest_frost_brier is not None:
                vals = acc.latest_frost_brier.e2s.as_numpy().values
                entry["frost_brier"] = float(np.asarray(vals).reshape(-1)[0])

            per_lead[lead_h] = entry

        return {
            "per_lead": per_lead,
            "peak_cache_bytes": self._peak_cache_bytes,
            "leads_hours": [round(ns / 3.6e12, 4) for ns in leads_ns],
        }


def _to_var_dict(da: xr.DataArray) -> dict[str, float]:
    arr = da.e2s.as_numpy()
    if "variable" in arr.dims:
        return {
            str(v): float(arr.sel(variable=v).values)
            for v in arr.coords["variable"].values
        }
    return {"value": float(np.asarray(arr.values).reshape(-1)[0])}


def _array_to_var_dict(values: np.ndarray, template: xr.DataArray) -> dict[str, float]:
    if "variable" in template.dims:
        return {
            str(v): float(values[i])
            for i, v in enumerate(template.coords["variable"].values)
        }
    return {"value": float(np.asarray(values).reshape(-1)[0])}


def _to_threshold_dict(da: xr.DataArray) -> dict[str, float]:
    arr = da.e2s.as_numpy()
    return {
        f"{float(t):g}": float(arr.sel(threshold=t).values)
        for t in arr.coords["threshold"].values
    }


class EnergyRiskScorer:
    """Adapter connecting :class:`StreamingEnergyRiskEvaluator` to
    :class:`~earth2studio.run.Pipeline`'s :class:`~earth2studio.run.Scorer`
    protocol for online streaming evaluation without storing full rollouts.

    Parameters
    ----------
    truth_fetcher : Callable[[WorkItem, xr.DataArray], xr.DataArray]
        Callable returning the verification truth DataArray aligned to the
        forecast's ``(time, lead_time, variable, lat, lon)`` coordinates.
    evaluator : StreamingEnergyRiskEvaluator | None, optional
        Evaluator instance to drive; creates a default instance if None.
    stream_name : str, optional
        Stream name to score (typically ``"forecast"``), by default ``"forecast"``.
    """

    def __init__(
        self,
        truth_fetcher: Callable[[WorkItem, xr.DataArray], xr.DataArray],
        evaluator: StreamingEnergyRiskEvaluator | None = None,
        stream_name: str = "forecast",
    ) -> None:
        self.truth_fetcher = truth_fetcher
        self.evaluator = (
            evaluator if evaluator is not None else StreamingEnergyRiskEvaluator()
        )
        self.stream_name = stream_name
        self._active_key: str = "default"

    def begin_item(self, item: WorkItem) -> None:
        self._active_key = f"{item.time}_{item.member_ids}"
        self.evaluator.begin_rollout(self._active_key)

    def update(self, item: WorkItem, stream: str, x: Any) -> None:
        if stream != self.stream_name or not isinstance(x, xr.DataArray):
            return
        truth = self.truth_fetcher(item, x)
        self.evaluator.update(x, truth, rollout_key=self._active_key)

    def finish_item(self, item: WorkItem) -> None:
        self.evaluator.begin_rollout(self._active_key)
