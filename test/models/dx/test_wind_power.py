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

import numpy as np
import pytest
import torch

from earth2studio.grids import LatLonGrid
from earth2studio.models.conformance import check_diagnostic_contract
from earth2studio.models.dx import PowerCurveConfig, WindPowerCF
from earth2studio.models.dx.wind_power import capacity_factor, hub_height_wind_speed
from earth2studio.utils import coord_array
from earth2studio.utils.cupy import from_torch


def _grid():
    return LatLonGrid(np.array([50.0, 51.0]), np.array([0.0, 1.0, 2.0]))


@pytest.mark.parametrize(
    "ws,expected",
    [
        (0.0, 0.0),
        (2.9, 0.0),
        (3.0, 0.0),
        (7.5, (7.5**3 - 27.0) / (12.0**3 - 27.0)),
        (12.0, 1.0),
        (20.0, 1.0),
        (24.99, 1.0),
        (25.0, 0.0),
        (30.0, 0.0),
    ],
)
def test_capacity_factor_curve(ws, expected):
    out = capacity_factor(torch.tensor([ws], dtype=torch.float64))
    assert out.item() == pytest.approx(expected, abs=1e-12)


def test_capacity_factor_monotone_and_nan():
    ws = torch.linspace(0, 24.9, 500)
    cf = capacity_factor(ws)
    assert (cf >= 0).all() and (cf <= 1).all()
    assert (cf.diff() >= 0).all()
    assert torch.isnan(capacity_factor(torch.tensor([float("nan")]))).all()


def test_power_law_fallback():
    u, v = torch.tensor([3.0]), torch.tensor([4.0])
    assert hub_height_wind_speed(u, v).item() == pytest.approx(5.0)
    expected = 5.0 * 10.0**0.143
    assert hub_height_wind_speed(u, v, from_reference_height=True).item() == (
        pytest.approx(expected)
    )


def test_config_validation():
    with pytest.raises(ValueError):
        PowerCurveConfig(cut_in=12.0, rated=3.0)


@pytest.mark.parametrize("use_10m", [False, True])
def test_wind_power_cf_diagnostic(use_10m):
    model = WindPowerCF(use_10m=use_10m, grid=_grid())
    declared = model.input_coords()
    names = list(declared.coords["variable"].values)
    assert names == (["u10m", "v10m"] if use_10m else ["u100m", "v100m"])

    signature = coord_array(
        ("time", "variable", "lat", "lon"),
        {
            "time": np.array(["2020-02-09"], dtype="datetime64[ns]"),
            "variable": np.asarray(names),
        },
        grid=_grid(),
    )
    tensor = torch.zeros(signature.shape)
    tensor[:, 0] = 6.0  # u
    tensor[:, 1] = 8.0  # v -> |w| = 10 m/s
    out = model(from_torch(tensor, signature))
    assert list(out.coords["variable"].values) == ["ws100m", "cf"]
    result, _ = out.e2s.to_torch()
    ws = 10.0 * (10.0**0.143 if use_10m else 1.0)
    assert torch.allclose(result[:, 0], torch.full_like(result[:, 0], ws))
    assert torch.allclose(
        result[:, 1], capacity_factor(torch.full_like(result[:, 1], ws))
    )


def test_wind_power_cf_conformance():
    assert check_diagnostic_contract(WindPowerCF(grid=_grid())) == [
        "D10: model does not declare itself stochastic"
    ]
