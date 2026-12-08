# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict

import numpy as np
import pytest
import torch

from earth2studio.perturbation import (
    BredVector,
    MultiScaleVariablePerturbation,
    Perturbation,
)
from earth2studio.utils.cupy import from_torch


def _make_sample(ens: int = 6, nlat: int = 16, nlon: int = 24) -> tuple:
    variables = np.array(["u100m", "v100m", "t2m", "q850", "msl"])
    coords = OrderedDict(
        {
            "ensemble": np.arange(ens),
            "time": np.array([np.datetime64("2023-11-01T00:00:00")]),
            "lead_time": np.array([np.timedelta64(0, "h")]),
            "variable": variables,
            "lat": np.linspace(48.0, 45.0, nlat),
            "lon": np.linspace(5.0, 11.0, nlon),
        }
    )
    rng = torch.Generator().manual_seed(0)
    data = torch.randn((ens, 1, 1, len(variables), nlat, nlon), generator=rng)
    # Give each variable realistic distinct physical scales
    scales = torch.tensor([5.0, 4.0, 6.0, 0.002, 900.0]).view(1, 1, 1, 5, 1, 1)
    offsets = torch.tensor([2.0, -1.0, 280.0, 0.004, 101300.0]).view(1, 1, 1, 5, 1, 1)
    data = data * scales + offsets
    # Broadcast identical IC across ensemble members
    data = data[:1].expand_as(data).clone()
    return from_torch(data, coords), scales.squeeze()


def test_multiscale_protocol_and_reproducibility() -> None:
    x, scales = _make_sample(ens=4)
    p1 = MultiScaleVariablePerturbation(
        noise_amplitude=0.1, variable_scales=scales, centred=True
    )
    p2 = MultiScaleVariablePerturbation(
        noise_amplitude=0.1, variable_scales=scales, centred=True
    )
    assert isinstance(p1, Perturbation)
    p1.set_rng(123, reset=True)
    p2.set_rng(123, reset=True)

    y1 = p1(x)
    y2 = p2(x)
    assert y1.dims == x.dims
    assert y1.shape == x.shape
    np.testing.assert_allclose(y1.values, y2.values, atol=1e-6)
    assert not np.allclose(y1.values, x.values)


def test_multiscale_antithetic_zero_mean_and_variable_scaling() -> None:
    x, scales = _make_sample(ens=6)
    pert = MultiScaleVariablePerturbation(
        noise_amplitude=0.1,
        variable_scales=scales,
        centred=True,
        clip_non_negative=False,
    )
    pert.set_rng(42)
    y = pert(x)
    dx = y.values - x.values

    # Antithetic pairing guarantees exact zero mean across ensemble
    np.testing.assert_allclose(dx.mean(axis=0), 0.0, atol=1e-4)

    # Check per-variable perturbation std matches 0.1 * scales
    var_stds = dx.std(axis=(0, 1, 2, 4, 5))
    expected = 0.1 * scales.numpy()
    np.testing.assert_allclose(var_stds, expected, rtol=0.15)


def test_multiscale_non_negative_clipping_and_bv_composition() -> None:
    x, scales = _make_sample(ens=4)
    pert = MultiScaleVariablePerturbation(
        noise_amplitude=2.0,
        variable_scales={"q850": 0.01},
        scale_by_spatial_std=True,
        centred=True,
        clip_non_negative=True,
    )
    pert.set_rng(7)
    y = pert(x)
    # q850 must remain strictly non-negative
    assert float(y.sel(variable="q850").values.min()) >= 0.0

    # Composes seamlessly inside earth2studio.perturbation.BredVector
    class LinearDecayModel:
        def __call__(self, arr):
            return arr * 0.95

    bv = BredVector(
        model=LinearDecayModel(),
        noise_amplitude=1.0,
        integration_steps=2,
        seeding_perturbation_method=pert,
    )
    bv.set_rng(7)
    y_bv = bv(x)
    assert y_bv.shape == x.shape
    assert not np.allclose(y_bv.values, x.values)


def test_multiscale_validation_errors() -> None:
    with pytest.raises(ValueError):
        MultiScaleVariablePerturbation(noise_amplitude=-0.1)
    with pytest.raises(ValueError):
        MultiScaleVariablePerturbation(bands=())
