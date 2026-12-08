# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict

import numpy as np
import pytest
import torch
import xarray as xr

from earth2studio.grids import LatLonGrid
from earth2studio.models.px import (
    Persistence,
    PrognosticModel,
    StochasticRolloutWrapper,
    VariableStepPrognostic,
    plan_min_step_decomposition,
)
from earth2studio.utils.cupy import from_torch


def _make_grid_and_state(ens: int = 4, nlat: int = 12, nlon: int = 16):
    lat = np.linspace(48.0, 45.0, nlat)
    lon = np.linspace(5.0, 11.0, nlon)
    grid = LatLonGrid(lat, lon)
    variables = ["u100m", "v100m", "t2m", "q850"]
    coords = OrderedDict(
        {
            "ensemble": np.arange(ens),
            "lead_time": np.array([np.timedelta64(0, "h")]),
            "variable": np.array(variables),
            "lat": lat,
            "lon": lon,
        }
    )
    rng = torch.Generator().manual_seed(11)
    data = torch.randn((ens, 1, len(variables), nlat, nlon), generator=rng)
    data[:, :, 2] = 280.0 + 3.0 * data[:, :, 2]
    data[:, :, 3] = 0.005 + 0.001 * torch.abs(data[:, :, 3])
    return grid, variables, from_torch(data, coords)


@pytest.mark.parametrize("mode", ["hybrid", "sppt", "additive"])
def test_stochastic_rollout_wrapper_modes_and_reproducibility(mode: str) -> None:
    grid, variables, x0 = _make_grid_and_state(ens=4)
    base = Persistence(variable=variables, domain_coords=grid, dt=np.timedelta64(6, "h"))

    w1 = StochasticRolloutWrapper(
        base,
        mode=mode,
        additive_amplitude=0.05,
        sppt_std=0.25,
        backscatter_amplitude=0.02,
        decorrelation_hours=12.0,
        seed=42,
    )
    w2 = StochasticRolloutWrapper(
        base,
        mode=mode,
        additive_amplitude=0.05,
        sppt_std=0.25,
        backscatter_amplitude=0.02,
        decorrelation_hours=12.0,
        seed=42,
    )
    assert isinstance(w1, PrognosticModel)
    assert w1.stochastic is True

    it1 = w1.create_iterator(x0)
    it2 = w2.create_iterator(x0)
    steps1 = [next(it1) for _ in range(3)]
    steps2 = [next(it2) for _ in range(3)]

    for k, (a, b) in enumerate(zip(steps1, steps2), start=1):
        assert a.shape == x0.shape
        assert a.coords["lead_time"].values[0] == np.timedelta64(6 * k, "h")
        np.testing.assert_allclose(a.values, b.values, atol=1e-6)
        # Non-negative moisture variable preserved
        assert float(a.sel(variable="q850").values.min()) >= 0.0

    # Ensemble members should remain dispersed across rollout steps
    if mode != "sppt":
        assert float(steps1[-1].sel(variable="u100m").values.std(axis=0).mean()) > 0.0


def test_plan_min_step_decomposition() -> None:
    assert plan_min_step_decomposition(0, [24, 6, 1]) == []
    assert plan_min_step_decomposition(54, [24, 6]) == [24, 24, 6]
    assert plan_min_step_decomposition(30, [24, 6, 3]) == [24, 6]
    assert plan_min_step_decomposition(18, [24, 6]) == [6, 6, 6]
    with pytest.raises(ValueError):
        plan_min_step_decomposition(5, [24, 6])


class _LinearDriftModel(Persistence):
    """Test prognostic model adding a constant hourly drift per step."""

    def __init__(self, variable, domain_coords, dt_hours: int, rate: float = 1.0):
        super().__init__(
            variable=variable,
            domain_coords=domain_coords,
            dt=np.timedelta64(dt_hours, "h"),
        )
        self._dt_hours = dt_hours
        self._rate = rate
        self.call_count = 0

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        self.call_count += 1
        y = super().__call__(x)
        t, _ = y.e2s.to_torch()
        return from_torch(t + self._rate * self._dt_hours, y)


@pytest.mark.parametrize("interp", ["linear", "hermite"])
def test_variable_step_prognostic_schedule_and_exact_interpolation(interp: str) -> None:
    grid, variables, x0 = _make_grid_and_state(ens=2, nlat=8, nlon=8)
    m24 = _LinearDriftModel(variables, grid, dt_hours=24, rate=0.5)
    m6 = _LinearDriftModel(variables, grid, dt_hours=6, rate=0.5)

    vstep = VariableStepPrognostic({24: m24, 6: m6}, interpolation=interp)
    schedule = [0, 3, 6, 12, 24, 30, 54]
    outputs = list(vstep.rollout_schedule(x0, schedule))

    assert len(outputs) == len(schedule)
    # Exact linear drift x(h) = x0 + 0.5 * h must be recovered at every fractional & anchor lead
    for h, out in zip(schedule, outputs):
        assert out.coords["lead_time"].values[0] == np.timedelta64(h, "h")
        np.testing.assert_allclose(out.values, x0.values + 0.5 * h, atol=1e-4)

    # DP uses 24h model when jumping 30->54h, minimizing 6h steps
    assert m24.call_count >= 1
