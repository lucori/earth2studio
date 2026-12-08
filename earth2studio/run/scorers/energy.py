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

"""Streaming ensemble skill and wind-power ramp risk scoring."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import xarray as xr
from loguru import logger

from earth2studio.data.base import DataSource
from earth2studio.models.dx.wind_power import (
    PowerCurveConfig,
    capacity_factor,
    hub_height_wind_speed,
)
from earth2studio.run.work import WorkItem
from earth2studio.statistics import brier_score, crps, mean, rmse, variance
from earth2studio.statistics.weights import lat_weight

_HOUR = np.timedelta64(1, "h")


@dataclass(frozen=True)
class Region:
    """Latitude-longitude box; longitudes may cross the prime meridian.

    Parameters
    ----------
    lat_min, lat_max : float
        Latitude bounds in degrees north, inclusive
    lon_min, lon_max : float
        Longitude bounds in degrees east within [-180, 180), inclusive
    """

    lat_min: float = 45.0
    lat_max: float = 58.0
    lon_min: float = -5.0
    lon_max: float = 15.0

    def crop(self, x: xr.DataArray) -> xr.DataArray:
        """Select the box from ``x``, returning longitudes in [-180, 180) ascending.

        Parameters
        ----------
        x : xr.DataArray
            Field with ``lat`` and ``lon`` dimensions, any array backend

        Returns
        -------
        xr.DataArray
            The box, as a NumPy-backed array on the host
        """
        lat = np.asarray(x["lat"].values, dtype=float)
        lon = (np.asarray(x["lon"].values, dtype=float) + 180.0) % 360.0 - 180.0
        ilat = np.nonzero((lat >= self.lat_min) & (lat <= self.lat_max))[0]
        ilon = np.nonzero((lon >= self.lon_min) & (lon <= self.lon_max))[0]
        ilon = ilon[np.argsort(lon[ilon])]
        if ilat.size == 0 or ilon.size == 0:
            raise ValueError(f"{self} does not intersect the field's grid")
        tensor, _ = x.e2s.to_torch()
        lat_axis, lon_axis = x.get_axis_num("lat"), x.get_axis_num("lon")
        tensor = tensor.index_select(
            lat_axis, torch.as_tensor(ilat, device=tensor.device)
        )
        tensor = tensor.index_select(
            lon_axis, torch.as_tensor(ilon, device=tensor.device)
        )
        coords = {d: np.asarray(x[d].values) for d in x.dims}
        coords["lat"], coords["lon"] = lat[ilat], lon[ilon]
        return xr.DataArray(
            tensor.detach().float().cpu().numpy(), dims=x.dims, coords=coords
        )


class EnergyRiskScorer:
    """Score an ensemble rollout chunk by chunk against truth, without storing it.

    Implements the :class:`~earth2studio.run.pipeline.Scorer` protocol. For every
    lead time it crops the forecast to ``region``, moves that region to the host,
    and accumulates per initial time and lead time:

    - fair CRPS, ensemble variance (spread squared) and squared error of the
      ensemble mean for ``variables``, all area-weighted by ``cos(lat)``;
    - wind-power ramp events ``|CF(t) - CF(t - ramp_window)| >= threshold``: the
      area-mean Brier score per grid cell, a running per-cell Brier map, and the
      ensemble probability and outcome for the equal-weighted regional
      portfolio of capacity factors.

    The only fields kept between leads are capacity factors inside the ramp window
    (one previous lead for a 6 h model), so memory does not grow with rollout
    length. Every metric reuses :mod:`earth2studio.statistics`.

    Truth comes from ``truth``, a data source returning ``z500``, ``t2m``,
    ``u100m`` and ``v100m`` at valid times; truth wind speed and capacity factor
    use the same functions as :class:`~earth2studio.models.dx.WindPowerCF`.

    Parameters
    ----------
    truth : DataSource
        Verifying analysis, e.g. ARCO ERA5 or a regional cache of it
    nensemble : int
        Members per work item; every item must hold the whole ensemble
    region : Region, optional
        Scoring box, by default the European wind belt (45-58 N, 5 W-15 E)
    variables : Sequence[str], optional
        Variables scored with CRPS and spread/skill, by default
        ("z500", "t2m", "ws100m")
    cell_thresholds : Sequence[float], optional
        Per-cell ramp thresholds on ``|delta CF|``, by default (0.3,)
    portfolio_thresholds : Sequence[float], optional
        Portfolio ramp thresholds on ``|delta CF|``, by default (0.1, 0.2, 0.3)
    ramp_window : np.timedelta64, optional
        Ramp duration, by default 6 hours
    power_curve : PowerCurveConfig, optional
        Power curve used for truth capacity factors, by default PowerCurveConfig()
    map_times : Sequence[np.datetime64], optional
        Initial times whose per-lead exceedance probability maps are kept for case
        studies, by default ()
    forecast_stream : str, optional
        Stream holding the prognostic fields, by default "forecast"
    energy_stream : str, optional
        Stream holding ``ws100m`` and ``cf``, by default "energy"
    """

    def __init__(
        self,
        truth: DataSource,
        nensemble: int,
        region: Region = Region(),
        variables: Sequence[str] = ("z500", "t2m", "ws100m"),
        cell_thresholds: Sequence[float] = (0.3,),
        portfolio_thresholds: Sequence[float] = (0.1, 0.2, 0.3),
        ramp_window: np.timedelta64 = np.timedelta64(6, "h"),
        power_curve: PowerCurveConfig = PowerCurveConfig(),
        map_times: Sequence[np.datetime64] = (),
        forecast_stream: str = "forecast",
        energy_stream: str = "energy",
    ) -> None:
        if nensemble < 2:
            raise ValueError("EnergyRiskScorer needs at least two members")
        self.truth = truth
        self.nensemble = nensemble
        self.region = region
        self.variables = tuple(variables)
        self.cell_thresholds = np.asarray(cell_thresholds, dtype=np.float32)
        self.portfolio_thresholds = np.asarray(portfolio_thresholds, dtype=np.float32)
        self.ramp_window = np.timedelta64(ramp_window, "s")
        self.power_curve = power_curve
        self.map_times = {np.datetime64(t, "s") for t in map_times}
        self.streams = (forecast_stream, energy_stream)
        self.energy_stream = energy_stream

        # Per (initial time, lead hours) rows, all scalars.
        self._skill: dict[tuple, dict[str, float]] = {}
        self._cell_brier: dict[tuple, np.ndarray] = {}
        self._portfolio: dict[tuple, dict[str, np.ndarray]] = {}
        self._maps: dict[tuple, dict[str, np.ndarray]] = {}
        self._brier_map: brier_score | None = None
        self._brier_map_value: xr.DataArray | None = None
        # Rolling buffers for the current item.
        self._cf_window: dict[np.timedelta64, tuple[xr.DataArray, xr.DataArray]] = {}
        self._truth_cache: tuple[np.datetime64, xr.DataArray] | None = None
        self.peak_state_bytes = 0
        self.naive_bytes = 0
        self._item_leads = 0

    # -- Scorer protocol ------------------------------------------------------

    def begin_item(self, item: WorkItem) -> None:
        """Start scoring one initial time with the whole ensemble.

        Parameters
        ----------
        item : WorkItem
            Work item with ``nensemble`` members
        """
        if len(item.member_ids) != self.nensemble:
            raise ValueError(
                f"EnergyRiskScorer needs all {self.nensemble} members in one work "
                f"item (member_batch={self.nensemble}); got {len(item.member_ids)}"
            )
        self._cf_window = {}
        self._item_leads = 0

    def update(self, item: WorkItem, stream: str, x: xr.DataArray) -> None:
        """Score one lead time of one stream, then drop it.

        Parameters
        ----------
        item : WorkItem
            Work item being scored
        stream : str
            Stream name; streams other than the forecast and energy streams are
            ignored
        x : xr.DataArray
            One lead time of all members, with ``ensemble``, ``time``,
            ``lead_time``, ``variable``, ``lat`` and ``lon`` dimensions
        """
        if stream not in self.streams or not isinstance(x, xr.DataArray):
            return
        if "ensemble" not in x.dims or x.sizes["ensemble"] != self.nensemble:
            raise ValueError(f"Expected {self.nensemble} members on 'ensemble'")
        if x.sizes["time"] != 1 or x.sizes["lead_time"] != 1:
            raise ValueError("Expected one initial time and one lead time per update")
        fc = self.region.crop(x)
        time = np.datetime64(fc["time"].values[0], "s")
        lead = np.timedelta64(fc["lead_time"].values[0], "s")
        obs = self._truth(time + lead, fc)

        scored = [v for v in self.variables if v in fc["variable"].values]
        if scored:
            self._score_skill(
                time, lead, fc.sel(variable=scored), obs.sel(variable=scored)
            )
        if stream == self.energy_stream and "cf" in fc["variable"].values:
            self._score_ramps(
                time,
                lead,
                fc.sel(variable="cf", drop=True),
                obs.sel(variable="cf", drop=True),
            )
            self._item_leads += 1
            self.naive_bytes = max(
                self.naive_bytes,
                self._item_leads
                * self.nensemble
                * (len(self.variables) + 1)
                * fc.sizes["lat"]
                * fc.sizes["lon"]
                * 4,
            )
        self.peak_state_bytes = max(self.peak_state_bytes, self.state_bytes())

    def finish_item(self, item: WorkItem) -> None:
        """Release the item's rolling buffers.

        Parameters
        ----------
        item : WorkItem
            Work item that finished
        """
        self._cf_window = {}
        self._truth_cache = None

    # -- scoring --------------------------------------------------------------

    def _truth(self, valid: np.datetime64, like: xr.DataArray) -> xr.DataArray:
        """Truth on the forecast's region grid with ``ws100m`` and ``cf`` added."""
        if self._truth_cache is not None and self._truth_cache[0] == valid:
            return self._truth_cache[1]
        raw = self.truth(time=[valid], variable=["z500", "t2m", "u100m", "v100m"])
        raw = self.region.crop(raw).isel(time=0)
        if not (
            np.allclose(raw["lat"].values, like["lat"].values)
            and np.allclose(raw["lon"].values, like["lon"].values)
        ):
            raise ValueError("Truth and forecast grids differ inside the region")
        u = torch.as_tensor(raw.sel(variable="u100m").values)
        v = torch.as_tensor(raw.sel(variable="v100m").values)
        ws = hub_height_wind_speed(u, v, self.power_curve)
        cf = capacity_factor(ws, self.power_curve)
        derived = xr.DataArray(
            torch.stack([ws, cf]).numpy(),
            dims=("variable", "lat", "lon"),
            coords={"variable": ["ws100m", "cf"]},
        )
        obs = xr.concat(
            [raw.sel(variable=["z500", "t2m"]).drop_vars(["lat", "lon"]), derived],
            dim="variable",
        )
        # Same leading coordinates as the forecast, without the ensemble.
        obs = obs.expand_dims(
            time=like["time"].values, lead_time=like["lead_time"].values
        ).assign_coords(lat=like["lat"].values, lon=like["lon"].values)
        self._truth_cache = (valid, obs)
        return obs

    def _weights(self, x: xr.DataArray) -> np.ndarray:
        w = lat_weight(np.asarray(x["lat"].values, dtype=np.float64))
        return np.repeat(w[:, None], x.sizes["lon"], axis=1)

    def _score_skill(
        self,
        time: np.datetime64,
        lead: np.timedelta64,
        fc: xr.DataArray,
        obs: xr.DataArray,
    ) -> None:
        w = self._weights(fc)
        area = ["lat", "lon"]
        c = crps("ensemble", area, weights=w, fair=True)(fc, obs)
        spread2 = mean(area, weights=w)(variance(["ensemble"])(fc))
        mse = rmse(area, weights=w)(mean(["ensemble"])(fc), obs) ** 2
        row = self._skill.setdefault((time, lead), {})
        for name, value in (("crps", c), ("spread2", spread2), ("mse", mse)):
            for var in fc["variable"].values:
                row[f"{name}/{var}"] = float(value.sel(variable=var).values.squeeze())

    def _score_ramps(
        self,
        time: np.datetime64,
        lead: np.timedelta64,
        cf: xr.DataArray,
        cf_obs: xr.DataArray,
    ) -> None:
        # Keep only the capacity factors still inside the ramp window.
        self._cf_window = {
            k: v for k, v in self._cf_window.items() if lead - k <= self.ramp_window
        }
        self._cf_window[lead] = (cf, cf_obs)
        portfolio = self._portfolio.setdefault((time, lead), {})
        portfolio["cf"] = cf.mean(["lat", "lon"]).values.reshape(-1)
        portfolio["cf_obs"] = np.asarray(cf_obs.mean(["lat", "lon"]).values.squeeze())
        previous = self._cf_window.get(lead - self.ramp_window)
        if previous is None:
            return
        cf_prev, cf_obs_prev = previous
        drop = ["time", "lead_time"]
        dcf = abs(cf - cf_prev.drop_vars(drop).assign_coords(cf.coords))
        dcf_obs = abs(cf_obs - cf_obs_prev.drop_vars(drop).assign_coords(cf_obs.coords))

        cell = brier_score(["lat", "lon"], self.cell_thresholds, "ensemble")(
            dcf, dcf_obs
        )
        self._cell_brier[(time, lead)] = cell.values.reshape(-1)
        if self._brier_map is None:
            self._brier_map = brier_score(
                ["time", "lead_time"],
                self.cell_thresholds,
                "ensemble",
                batch_update=True,
            )
        self._brier_map_value = self._brier_map(dcf, dcf_obs)

        # Equal-weighted portfolio: ramps of the regional mean capacity factor.
        p_now, p_prev = (
            portfolio["cf"],
            self._portfolio[(time, lead - self.ramp_window)]["cf"],
        )
        o_now, o_prev = (
            portfolio["cf_obs"],
            self._portfolio[(time, lead - self.ramp_window)]["cf_obs"],
        )
        dport = np.abs(p_now - p_prev)[:, None]
        portfolio["prob"] = (dport >= self.portfolio_thresholds).mean(axis=0)
        portfolio["obs"] = (np.abs(o_now - o_prev) >= self.portfolio_thresholds).astype(
            np.float32
        )
        if time in self.map_times:
            exceed = (dcf.values[..., None] >= self.cell_thresholds).mean(axis=0)
            self._maps[(time, lead)] = {
                "prob": exceed.reshape(*exceed.shape[-3:]),
                "obs": (dcf_obs.values[..., None] >= self.cell_thresholds).reshape(
                    *exceed.shape[-3:]
                ),
                "lat": cf["lat"].values,
                "lon": cf["lon"].values,
            }

    # -- results --------------------------------------------------------------

    def state_bytes(self) -> int:
        """Bytes held in fields between leads (rolling buffers and maps).

        Returns
        -------
        int
            Size of the rolling capacity-factor window, the running Brier map
            and stored case-study maps
        """
        n = sum(a.nbytes + b.nbytes for a, b in self._cf_window.values())
        if self._brier_map is not None and self._brier_map.mean.sum is not None:
            n += int(np.prod(self._brier_map.mean.sum.shape)) * 8
        n += sum(m["prob"].nbytes + m["obs"].nbytes for m in self._maps.values())
        return n

    def results(self) -> xr.Dataset:
        """Assemble every score accumulated so far.

        Returns
        -------
        xr.Dataset
            ``crps``, ``spread2`` and ``mse`` over (time, lead_time, variable);
            ``ramp_brier_cell`` over (time, lead_time, threshold);
            ``portfolio_cf`` over (time, lead_time, ensemble) and
            ``portfolio_cf_obs`` over (time, lead_time); ``portfolio_prob`` and
            ``portfolio_obs`` over (time, lead_time, portfolio_threshold);
            ``brier_map`` over (threshold, lat, lon); case-study ``prob_map`` and
            ``obs_map`` when ``map_times`` is set. NaN marks leads without a
            ramp (the first ``ramp_window``).
        """
        keys = set(self._skill) | set(self._portfolio)
        times = np.array(sorted({k[0] for k in keys}), dtype="datetime64[s]")
        leads = np.array(sorted({k[1] for k in keys}), dtype="timedelta64[s]")
        it = {t: i for i, t in enumerate(times)}
        il = {ld: i for i, ld in enumerate(leads)}
        coords = {"time": times, "lead_time": leads}

        def grid(*extra: int) -> np.ndarray:
            return np.full((len(times), len(leads), *extra), np.nan, dtype=np.float64)

        ds = xr.Dataset(coords=coords)
        variables = list(self.variables)
        for name in ("crps", "spread2", "mse"):
            arr = grid(len(variables))
            for (t, ld), row in self._skill.items():
                for j, var in enumerate(variables):
                    arr[it[t], il[ld], j] = row.get(f"{name}/{var}", np.nan)
            ds[name] = (("time", "lead_time", "variable"), arr)
        ds = ds.assign_coords(variable=variables)

        cell = grid(len(self.cell_thresholds))
        for (t, ld), v in self._cell_brier.items():
            cell[it[t], il[ld]] = v
        ds["ramp_brier_cell"] = (("time", "lead_time", "threshold"), cell)

        pcf, pobs_cf = grid(self.nensemble), grid()
        prob, obs = grid(len(self.portfolio_thresholds)), grid(
            len(self.portfolio_thresholds)
        )
        for (t, ld), row in self._portfolio.items():
            pcf[it[t], il[ld]] = row["cf"]
            pobs_cf[it[t], il[ld]] = row["cf_obs"]
            if "prob" in row:
                prob[it[t], il[ld]], obs[it[t], il[ld]] = row["prob"], row["obs"]
        ds["portfolio_cf"] = (("time", "lead_time", "ensemble"), pcf)
        ds["portfolio_cf_obs"] = (("time", "lead_time"), pobs_cf)
        ds["portfolio_prob"] = (("time", "lead_time", "portfolio_threshold"), prob)
        ds["portfolio_obs"] = (("time", "lead_time", "portfolio_threshold"), obs)
        ds = ds.assign_coords(
            threshold=self.cell_thresholds,
            portfolio_threshold=self.portfolio_thresholds,
            ensemble=np.arange(self.nensemble),
        )

        if self._brier_map_value is not None:
            bmap = self._brier_map_value.transpose("threshold", "lat", "lon")
            ds["brier_map"] = (("threshold", "lat", "lon"), bmap.values)
            ds = ds.assign_coords(lat=bmap["lat"].values, lon=bmap["lon"].values)
        if self._maps:
            map_times = np.array(
                sorted({k[0] for k in self._maps}), dtype="datetime64[s]"
            )
            shape = next(iter(self._maps.values()))["prob"].shape
            pm = np.full((len(map_times), len(leads), *shape), np.nan, dtype=np.float32)
            om = np.full_like(pm, np.nan)
            mt = {t: i for i, t in enumerate(map_times)}
            for (t, ld), m in self._maps.items():
                pm[mt[t], il[ld]] = m["prob"]
                om[mt[t], il[ld]] = m["obs"]
            dims = ("map_time", "lead_time", "lat", "lon", "threshold")
            ds["prob_map"] = (dims, pm)
            ds["obs_map"] = (dims, om)
            ds = ds.assign_coords(map_time=map_times)
        ds.attrs.update(
            nensemble=self.nensemble,
            peak_state_bytes=self.peak_state_bytes,
            naive_bytes_per_item=self.naive_bytes,
            region=str(self.region),
        )
        logger.info(
            f"EnergyRiskScorer peak state {self.peak_state_bytes / 1e6:.2f} MB vs "
            f"{self.naive_bytes / 1e6:.2f} MB to hold one item's rollout"
        )
        return ds


def spread_skill(ds: xr.Dataset) -> xr.DataArray:
    """Spread/skill ratio per lead time and variable, pooled over initial times.

    ``SSR = sqrt((M + 1) / M * mean(spread2)) / sqrt(mean(mse))``, the standard
    finite-ensemble form; 1 means calibrated spread.

    Parameters
    ----------
    ds : xr.Dataset
        Output of :meth:`EnergyRiskScorer.results`

    Returns
    -------
    xr.DataArray
        Spread/skill ratio over (lead_time, variable)
    """
    m = ds.attrs["nensemble"]
    return np.sqrt((m + 1) / m * ds["spread2"].mean("time")) / np.sqrt(
        ds["mse"].mean("time")
    )


def portfolio_brier(ds: xr.Dataset) -> pd.DataFrame:
    """Portfolio ramp Brier score, skill against the sample base rate, and counts.

    Parameters
    ----------
    ds : xr.Dataset
        Output of :meth:`EnergyRiskScorer.results`

    Returns
    -------
    pd.DataFrame
        One row per portfolio threshold with ``brier``, ``brier_climatology``,
        ``bss``, ``observed_events``, ``forecast_mean_prob`` and ``n``
    """
    rows = []
    for thr in ds["portfolio_threshold"].values:
        p = ds["portfolio_prob"].sel(portfolio_threshold=thr).values.reshape(-1)
        o = ds["portfolio_obs"].sel(portfolio_threshold=thr).values.reshape(-1)
        keep = ~np.isnan(p)
        p, o = p[keep], o[keep]
        bs = float(np.mean((p - o) ** 2))
        base = float(o.mean())
        bs_clim = base * (1 - base)
        rows.append(
            dict(
                threshold=float(thr),
                brier=bs,
                brier_climatology=bs_clim,
                bss=1 - bs / bs_clim if bs_clim > 0 else np.nan,
                observed_events=int(o.sum()),
                forecast_mean_prob=float(p.mean()),
                n=int(keep.sum()),
            )
        )
    return pd.DataFrame(rows)
