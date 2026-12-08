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

from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.px import Persistence
from earth2studio.models.px.chunked import MemberChunked
from earth2studio.models.px.stochastic_rollout import StochasticRollout
from earth2studio.utils import coord_array
from earth2studio.utils.cupy import from_torch

pytest.importorskip("torch_harmonics")

VARIABLES = ["u100m", "v100m", "t2m"]
NLAT, NLON = 16, 32
DOMAIN = OrderedDict(
    lat=np.linspace(90, -90, NLAT), lon=np.linspace(0, 360, NLON, endpoint=False)
)


class _Drift(Persistence):
    """Persistence plus one per step, so the tendency is exactly one."""

    @staticmethod
    def _plus_one(out: xr.DataArray) -> xr.DataArray:
        tensor, _ = out.e2s.to_torch()
        return from_torch(tensor + 1.0, out, name=out.name)

    def _forward(self, x: xr.DataArray) -> xr.DataArray:
        return self._plus_one(super()._forward(x))

    def step(self, y: xr.DataArray, state: None) -> tuple[xr.DataArray, None]:
        out, state = super().step(y, state)
        return self._plus_one(out), state


def _model(**kwargs):
    return StochasticRollout(_Drift(VARIABLES, DOMAIN), **kwargs)


def _x(nmember=3):
    signature = coord_array(
        ("ensemble", "time", "lead_time", "variable", "lat", "lon"),
        {
            "ensemble": np.arange(nmember),
            "time": np.array(["2020-02-06"], dtype="datetime64[ns]"),
            "lead_time": np.array([np.timedelta64(0, "h")]),
            "variable": np.array(VARIABLES),
            **DOMAIN,
        },
    )
    return from_torch(torch.randn(signature.shape, dtype=torch.float32), signature)


def _rollout(model, x, nsteps=4):
    iterator = model.create_iterator(x)
    out = [next(iterator) for _ in range(nsteps)]
    iterator.close()
    return [o.e2s.to_torch()[0].clone() for o in out]


def _tendency(model, x, nsteps=4):
    """Per-step tendency divided by the inner model's tendency (= 1 + r_v)."""
    states = [x.e2s.to_torch()[0]] + _rollout(model, x, nsteps)
    return [b - a for a, b in zip(states[:-1], states[1:])]


def test_amp_zero_is_inner_model():
    x = _x()
    plain = _rollout(_Drift(VARIABLES, DOMAIN), x)
    wrapped = _rollout(_model(amp=0.0), x)
    for a, b in zip(plain, wrapped):
        assert torch.equal(a, b)


def test_seed_reproduces_and_members_differ():
    x = _x()
    a, b, c = _model(), _model(), _model()
    a.set_rng(7)
    b.set_rng(7)
    c.set_rng(8)
    ra, rb, rc = _rollout(a, x), _rollout(b, x), _rollout(c, x)
    assert all(torch.equal(p, q) for p, q in zip(ra, rb))
    assert not torch.equal(ra[-1], rc[-1])
    # Each member draws its own pattern.
    tend = _tendency(a, x)[0]
    assert not torch.allclose(tend[0], tend[1])


def test_tendency_multiplier_bounded_and_variable_aware():
    # By default every variable shares one fully weighted pattern.
    for tend in _tendency(_model(amp=5.0), _x()):  # saturate the clip
        assert tend.min() >= 0.0 - 1e-6  # 1 + r_v >= 0: no sign flips
        assert tend.max() <= 2.0 + 1e-6
        r_t2m = tend[..., VARIABLES.index("t2m"), :, :] - 1.0
        r_u = tend[..., VARIABLES.index("u100m"), :, :] - 1.0
        assert torch.allclose(r_t2m, r_u, atol=1e-5)
    # per_variable_amplitude scales one variable's share of the same pattern.
    model = _model(amp=5.0, per_variable_amplitude={"t2m": 0.3})
    for tend in _tendency(model, _x()):
        r_t2m = tend[..., VARIABLES.index("t2m"), :, :] - 1.0
        r_u = tend[..., VARIABLES.index("u100m"), :, :] - 1.0
        assert torch.allclose(r_t2m, 0.3 * r_u, atol=1e-5)
        assert r_t2m.abs().max() <= 0.3 + 1e-6


def test_pattern_statistics():
    # One fast scale: grid-point std near sigma and lag-1 correlation near phi.
    model = _model(scales=[(1.0e6, 24.0, 0.2)], per_variable_amplitude={})
    x = _x(nmember=64)
    r = torch.stack([t[..., 0, :, :] - 1.0 for t in _tendency(model, x, 6)])
    assert r.std().item() == pytest.approx(0.2, rel=0.35)
    lag1 = torch.corrcoef(torch.stack([r[:-1].flatten(), r[1:].flatten()]))[0, 1]
    assert lag1.item() == pytest.approx(np.exp(-6 / 24), abs=0.1)


def test_step_is_pure():
    model = _model()
    y, state = model.initialize(_x())
    a, _ = model.step(y, state)
    b, _ = model.step(y, state)
    assert torch.equal(a.e2s.to_torch()[0], b.e2s.to_torch()[0])


def test_validation():
    with pytest.raises(ValueError):
        _model(amp=-1.0)
    with pytest.raises(ValueError):
        _model(per_variable_amplitude={"z500": 0.5})
    with pytest.raises(ValueError):
        _model(per_variable_amplitude={"t2m": 1.5})


def test_conformance():
    # P21 (checkpoint serialization) is skipped by the checker for every
    # wrapper without component-specific checkpoint tests; nothing is violated.
    assert check_prognostic_contract(_model()) == [
        "P21: checkpoint serialization requires component-specific tests"
    ]


@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_member_chunked_matches_unchunked(chunk_size):
    x = _x(nmember=5)
    plain = _rollout(_Drift(VARIABLES, DOMAIN), x)
    chunked = _rollout(MemberChunked(_Drift(VARIABLES, DOMAIN), chunk_size), x)
    for a, b in zip(plain, chunked):
        assert torch.equal(a, b)
    # The recipe's stack: SPPT outside, chunked forward passes inside.
    a, b = _model(), StochasticRollout(MemberChunked(_Drift(VARIABLES, DOMAIN), 2))
    a.set_rng(3)
    b.set_rng(3)
    for p, q in zip(_rollout(a, x), _rollout(b, x)):
        assert torch.allclose(p, q)


def test_member_chunked_conformance():
    model = MemberChunked(_Drift(VARIABLES, DOMAIN), 2)
    assert check_prognostic_contract(model) == [
        "P14: model does not declare itself stochastic",
        "P21: checkpoint serialization requires component-specific tests",
    ]
    with pytest.raises(ValueError):
        MemberChunked(_Drift(VARIABLES, DOMAIN), 0)
