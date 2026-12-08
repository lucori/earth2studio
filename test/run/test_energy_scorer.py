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

from collections import OrderedDict

import numpy as np
import pytest
import torch
import xarray as xr

from earth2studio.models.dx import WindPowerCF
from earth2studio.models.dx.wind_power import capacity_factor
from earth2studio.run.scorers import (
    EnergyRiskScorer,
    Region,
    portfolio_brier,
    spread_skill,
)
from earth2studio.run.work import WorkItem
from earth2studio.statistics import brier_score, crps, mean, rmse, variance
from earth2studio.statistics.weights import lat_weight

T0 = np.datetime64("2020-02-06T00:00", "s")
H6 = np.timedelta64(6, "h")
# A grid crossing the prime meridian, stored with longitudes in [0, 360).
LAT = np.arange(60.0, 39.0, -1.0)
LON = np.concatenate([np.arange(350.0, 360.0), np.arange(0.0, 21.0)])
M, NLEAD = 5, 5
LEADS = np.array([i * H6 for i in range(NLEAD)], dtype="timedelta64[ns]")


class _Truth:
    """Truth source over the grid, keyed by valid time."""

    def __init__(self, fields: dict[np.datetime64, np.ndarray]):
        self.fields = fields

    def __call__(self, time, variable):
        data = np.stack([self.fields[np.datetime64(t, "s")] for t in time])
        names = ["z500", "t2m", "u100m", "v100m"]
        data = data[:, [names.index(v) for v in variable]]
        return xr.DataArray(
            data,
            dims=("time", "variable", "lat", "lon"),
            coords={
                "time": np.asarray(time),
                "variable": list(variable),
                "lat": LAT,
                "lon": LON,
            },
        )


def _field(data, variables, lead):
    return xr.DataArray(
        data[:, None, None],
        dims=("ensemble", "time", "lead_time", "variable", "lat", "lon"),
        coords={
            "ensemble": np.arange(M),
            "time": [T0],
            "lead_time": [lead],
            "variable": variables,
            "lat": LAT,
            "lon": LON,
        },
    )


def _synthetic(seed=0):
    """Forecast streams per lead and truth (z500, t2m, u100m, v100m) per valid time."""
    g = np.random.default_rng(seed)
    shape = (len(LAT), len(LON))
    truth, forecast, energy = {}, [], []
    for lead in LEADS:
        z = g.normal(5500, 50, shape)
        t = g.normal(280, 3, shape)
        u = g.normal(6, 4, shape)
        v = g.normal(2, 4, shape)
        truth[T0 + np.timedelta64(lead, "s")] = np.stack([z, t, u, v])
        fz = z + g.normal(0, 30, (M, *shape))
        ft = t + g.normal(0, 2, (M, *shape))
        ws = np.sqrt(u**2 + v**2) + g.normal(0, 3, (M, *shape))
        ws = np.abs(ws)
        cf = capacity_factor(torch.as_tensor(ws)).numpy()
        forecast.append(_field(np.stack([fz, ft], 1), ["z500", "t2m"], lead))
        energy.append(_field(np.stack([ws, cf], 1), ["ws100m", "cf"], lead))
    return _Truth(truth), forecast, energy


def _stream(scorer, forecast, energy):
    item = WorkItem(T0, LEADS[-1], tuple(range(M)))
    scorer.begin_item(item)
    for f, e in zip(forecast, energy):
        scorer.update(item, "forecast", f)
        scorer.update(item, "energy", e)
    scorer.finish_item(item)
    return scorer.results()


def test_region_crop_wraps_meridian():
    x = xr.DataArray(
        np.zeros((len(LAT), len(LON))),
        dims=("lat", "lon"),
        coords={"lat": LAT, "lon": LON},
    )
    out = Region().crop(x)
    assert out["lon"].values.tolist() == list(range(-5, 16))
    assert out["lat"].values.tolist() == list(range(58, 44, -1))


def test_streaming_equals_batch():
    truth, forecast, energy = _synthetic()
    ds = _stream(EnergyRiskScorer(truth, nensemble=M), forecast, energy)

    # Batch reference: build the whole [ensemble, lead, variable, lat, lon] rollout.
    region = Region()
    fc = region.crop(
        xr.concat(
            [xr.concat([f, e], "variable") for f, e in zip(forecast, energy)],
            "lead_time",
        )
    )
    obs_raw = [
        truth([T0 + np.timedelta64(ld, "s")], ["z500", "t2m", "u100m", "v100m"])
        for ld in LEADS
    ]
    obs = region.crop(xr.concat(obs_raw, "time").rename(time="lead_time"))
    ws = np.sqrt(obs.sel(variable="u100m") ** 2 + obs.sel(variable="v100m") ** 2)
    cf = xr.DataArray(
        capacity_factor(torch.as_tensor(ws.values)).numpy(), coords=ws.coords
    )
    obs = xr.concat(
        [
            obs.sel(variable=["z500", "t2m"]),
            ws.expand_dims(variable=["ws100m"]),
            cf.expand_dims(variable=["cf"]),
        ],
        "variable",
    ).transpose("lead_time", "variable", "lat", "lon")
    obs = obs.assign_coords(lead_time=LEADS).expand_dims(time=[T0])

    w = np.repeat(lat_weight(fc["lat"].values)[:, None], fc.sizes["lon"], 1)
    variables = ["z500", "t2m", "ws100m"]
    f3, o3 = fc.sel(variable=variables), obs.sel(variable=variables)
    ref_crps = crps("ensemble", ["lat", "lon"], weights=w, fair=True)(f3, o3)
    ref_spread2 = mean(["lat", "lon"], weights=w)(variance(["ensemble"])(f3))
    ref_mse = rmse(["lat", "lon"], weights=w)(mean(["ensemble"])(f3), o3) ** 2
    for name, ref in (("crps", ref_crps), ("spread2", ref_spread2), ("mse", ref_mse)):
        got = ds[name].sel(variable=variables).values
        np.testing.assert_allclose(
            got, ref.transpose("time", "lead_time", "variable").values, rtol=1e-5
        )

    # Ramps: 6 h differences along the full lead axis.
    cff, cfo = fc.sel(variable="cf", drop=True), obs.sel(variable="cf", drop=True)
    dcf = abs(
        cff.isel(lead_time=slice(1, None)) - cff.isel(lead_time=slice(None, -1)).values
    )
    dcfo = abs(
        cfo.isel(lead_time=slice(1, None)) - cfo.isel(lead_time=slice(None, -1)).values
    )
    ref_cell = brier_score(["lat", "lon"], [0.3], "ensemble")(dcf, dcfo)
    np.testing.assert_allclose(
        ds["ramp_brier_cell"].values[0, 1:, :],
        ref_cell.values.reshape(NLEAD - 1, 1),
        rtol=1e-5,
    )
    assert np.isnan(ds["ramp_brier_cell"].values[0, 0]).all()
    ref_map = brier_score(["time", "lead_time"], [0.3], "ensemble")(dcf, dcfo)
    np.testing.assert_allclose(
        ds["brier_map"].values,
        ref_map.transpose("threshold", "lat", "lon").values,
        rtol=1e-5,
    )

    port = cff.mean(["lat", "lon"]).values.reshape(M, NLEAD)
    port_obs = cfo.mean(["lat", "lon"]).values.reshape(NLEAD)
    np.testing.assert_allclose(ds["portfolio_cf"].values[0].T, port, rtol=1e-6)
    thr = ds["portfolio_threshold"].values
    prob = (np.abs(np.diff(port, axis=1))[..., None] >= thr).mean(0)
    np.testing.assert_allclose(ds["portfolio_prob"].values[0, 1:], prob)
    np.testing.assert_array_equal(
        ds["portfolio_obs"].values[0, 1:], np.abs(np.diff(port_obs))[:, None] >= thr
    )


def test_memory_is_constant_in_leads():
    truth, forecast, energy = _synthetic()
    scorer = EnergyRiskScorer(truth, nensemble=M)
    item = WorkItem(T0, LEADS[-1], tuple(range(M)))
    scorer.begin_item(item)
    sizes = []
    for f, e in zip(forecast, energy):
        scorer.update(item, "forecast", f)
        scorer.update(item, "energy", e)
        sizes.append(scorer.state_bytes())
    # Window holds the current and previous lead only, after the first ramp.
    assert len(scorer._cf_window) == 2
    assert sizes[1] == sizes[-1]
    assert scorer.naive_bytes > scorer.peak_state_bytes


def test_synthetic_ramp_detected():
    _, forecast, energy = _synthetic()
    up = []
    for i, e in enumerate(energy):
        data = e.values.copy()
        data[:, :, :, 1] = 0.0 if i < 2 else 1.0  # every member ramps 0 -> 1 at +12 h
        up.append(e.copy(data=data))
    fields = {}
    for i, lead in enumerate(LEADS):
        wind = 0.0 if i < 2 else 15.0  # truth ramps too: CF 0 -> 1
        fields[T0 + np.timedelta64(lead, "s")] = np.stack(
            [np.full((len(LAT), len(LON)), v) for v in (5500.0, 280.0, wind, 0.0)]
        )
    ds = _stream(EnergyRiskScorer(_Truth(fields), nensemble=M), forecast, up)
    ramp = ds.sel(lead_time=np.timedelta64(12, "h"))
    assert ramp["portfolio_prob"].values.squeeze().tolist() == [1.0, 1.0, 1.0]
    assert ramp["portfolio_obs"].values.squeeze().tolist() == [1.0, 1.0, 1.0]
    assert ramp["ramp_brier_cell"].values.squeeze() == pytest.approx(0.0)
    table = portfolio_brier(ds)
    assert (table["observed_events"] == 1).all()


def test_spread_skill_and_member_check():
    truth, forecast, energy = _synthetic()
    ds = _stream(EnergyRiskScorer(truth, nensemble=M), forecast, energy)
    ssr = spread_skill(ds)
    assert set(ssr.dims) == {"lead_time", "variable"}
    assert np.isfinite(ssr.values).all()
    scorer = EnergyRiskScorer(truth, nensemble=M)
    with pytest.raises(ValueError):
        scorer.begin_item(WorkItem(T0, LEADS[-1], (0, 1)))


def test_pipeline_end_to_end():
    pytest.importorskip("torch_harmonics")
    from earth2studio.data import Random
    from earth2studio.grids import LatLonGrid
    from earth2studio.models.px import Persistence, StochasticRollout
    from earth2studio.perturbation import Gaussian
    from earth2studio.run.pipeline import Pipeline
    from earth2studio.run.runner import PrognosticRunner
    from earth2studio.run.work import work_items

    domain = OrderedDict(
        lat=np.linspace(90, -90, 32), lon=np.linspace(0, 360, 64, endpoint=False)
    )
    variables = ["z500", "t2m", "u100m", "v100m"]
    runner = PrognosticRunner(
        StochasticRollout(Persistence(variables, domain)),
        Random(domain),
        diagnostics={
            "energy": WindPowerCF(grid=LatLonGrid(domain["lat"], domain["lon"]))
        },
        perturbation=Gaussian(0.1),
    )
    scorer = EnergyRiskScorer(Random(domain), nensemble=4)
    Pipeline(runner, scorer=scorer, device="cpu").run(
        work_items([T0], np.timedelta64(24, "h"), members=4, member_batch=4)
    )
    ds = scorer.results()
    assert ds.sizes["lead_time"] == 5
    assert np.isfinite(ds["crps"].values).all()
    assert np.isfinite(ds["ramp_brier_cell"].values[:, 1:]).all()
