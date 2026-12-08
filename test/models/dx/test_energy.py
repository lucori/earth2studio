# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict

import numpy as np
import pytest
import torch

from earth2studio.grids import LatLonGrid
from earth2studio.models.dx import DerivedWindPower, DerivedWS
from earth2studio.utils.cupy import from_torch


def test_derived_wind_power_curve_and_derived_ws_equivalence() -> None:
    lat = np.linspace(47.75, 45.75, 9)
    lon = np.linspace(5.75, 10.50, 20)
    grid = LatLonGrid(lat, lon)

    dx = DerivedWindPower(
        grid=grid,
        cut_in=3.0,
        rated=12.0,
        cut_out=25.0,
        smooth_cutout_width=2.0,
        include_ws10m=True,
        include_hdd=True,
    )
    ws_ref = DerivedWS(levels=["100m", "10m"], grid=grid)

    # Construct known wind speeds along lon axis: [0, 2, 3, 7.5, 12, 18, 23, 24, 25, 28]
    target_ws = np.linspace(0.0, 28.0, 20, dtype=np.float32)
    u100 = np.tile(target_ws, (9, 1))
    v100 = np.zeros_like(u100)
    u10 = 0.6 * u100
    v10 = 0.8 * u100
    t2m = np.full((9, 20), 271.15, dtype=np.float32)  # -2 C -> HDD = 20 K

    data = np.stack([u100, v100, u10, v10, t2m], axis=0)[None, ...]
    coords = OrderedDict(
        {
            "batch": np.arange(1),
            "variable": np.array(["u100m", "v100m", "u10m", "v10m", "t2m"]),
            "lat": lat,
            "lon": lon,
        }
    )
    x = from_torch(torch.from_numpy(data), coords)
    out = dx(x)

    assert list(out.coords["variable"].values) == ["ws100m", "wp100m", "ws10m", "hdd"]

    # Exact agreement with earth2studio DerivedWS
    ref_out = ws_ref(x.sel(variable=["u100m", "v100m", "u10m", "v10m"]))
    np.testing.assert_allclose(
        out.sel(variable="ws100m").values,
        ref_out.sel(variable="ws100m").values,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        out.sel(variable="ws10m").values,
        ref_out.sel(variable="ws10m").values,
        atol=1e-6,
    )

    # Power curve boundary checks
    ws_vals = out.sel(variable="ws100m").values[0, 0]
    wp_vals = out.sel(variable="wp100m").values[0, 0]
    assert np.all(wp_vals >= 0.0) and np.all(wp_vals <= 1.0)
    assert np.all(wp_vals[ws_vals <= 3.0] == 0.0)
    assert np.allclose(wp_vals[(ws_vals >= 12.0) & (ws_vals <= 23.0)], 1.0)
    assert np.all(wp_vals[ws_vals >= 25.0] == 0.0)
    # Smooth storm cutout taper between 23 and 25 m/s
    taper_mask = (ws_vals > 23.0) & (ws_vals < 25.0)
    if np.any(taper_mask):
        assert np.all((wp_vals[taper_mask] > 0.0) & (wp_vals[taper_mask] < 1.0))

    # HDD = 291.15 - 271.15 = 20.0 K
    np.testing.assert_allclose(out.sel(variable="hdd").values, 20.0, atol=1e-5)


def test_derived_wind_power_invalid_params() -> None:
    with pytest.raises(ValueError):
        DerivedWindPower(cut_in=12.0, rated=10.0, cut_out=25.0)
    with pytest.raises(ValueError):
        DerivedWindPower(cut_in=3.0, rated=12.0, cut_out=25.0, smooth_cutout_width=15.0)
