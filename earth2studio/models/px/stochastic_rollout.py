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

from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import xarray as xr

from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.models.utils import fork_rng
from earth2studio.perturbation.gaussian import CorrelatedSphericalField
from earth2studio.utils import handshake_dim
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.type import CoordinateSystem

#: ECMWF-style SPPT scales: (length scale in m, time scale in h, grid-point std).
DEFAULT_SPPT_SCALES: tuple[tuple[float, float, float], ...] = (
    (5.0e5, 6.0, 0.52),
    (1.0e6, 72.0, 0.18),
    (2.0e6, 720.0, 0.06),
)

#: The 6 h t2m tendency is dominated by the deterministic diurnal cycle, so SPPT
#: scales it down rather than amplifying solar heating and cooling.
DEFAULT_PER_VARIABLE_AMPLITUDE: dict[str, float] = {"t2m": 0.3}

# CorrelatedSphericalField builds its spectral variance for a fixed 6 h step.
_FIELD_DT_HOURS = 6.0


@dataclass
class StochasticRolloutState:
    """Continuation state of a :class:`StochasticRollout`.

    Attributes
    ----------
    inner : Any
        State of the wrapped prognostic model
    coeffs : torch.Tensor
        Complex spherical-harmonic coefficients of the SPPT pattern, shaped
        ``[scale, pattern, l, m]``, one pattern per leading index of the state
    rng : torch.Tensor
        Generator state for the next noise draw
    """

    inner: Any
    coeffs: torch.Tensor
    rng: torch.Tensor


class StochasticRollout(torch.nn.Module, PrognosticMixin):
    """Multi-scale stochastically perturbed tendencies (SPPT) around any prognostic.

    Every step multiplies the wrapped model's tendency by a random pattern,

    ``y' = x + (1 + r_v) * (M(x) - x)``,

    where ``x`` is the state the step started from, ``M(x)`` the wrapped model's
    forecast and ``r_v = a_v * clip(amp * sum_k r_k, -1, 1)``. Each ``r_k`` is a
    spherical Gaussian random field with Matern spatial covariance (length scale
    ``L_k``) that evolves as an AR(1) process in time with
    ``phi_k = exp(-dt / tau_k)``, using the spectral covariance of
    :class:`~earth2studio.perturbation.gaussian.CorrelatedSphericalField`.

    The pattern is shared by all variables, which keeps the perturbed tendency
    multivariate-consistent; ``per_variable_amplitude`` scales it per variable
    (``a_v`` in [0, 1]). Clipping keeps ``1 + r_v`` non-negative, so a tendency
    never changes sign. The noise is proportional to the tendency, so the
    perturbation vanishes where the model predicts no change.

    Each leading index of the state (ensemble member, time) draws its own
    pattern from one isolated generator seeded with :meth:`set_rng`; the
    generator state and AR(1) coefficients travel in the rollout state, so
    ``step`` is pure and replays exactly.

    Parameters
    ----------
    model : PrognosticModel
        Single-input, unforced prognostic model producing one lead time per step,
        on a regular lat-lon grid with ``N`` or ``N+1`` latitudes and ``2N``
        longitudes
    amp : float, optional
        Global multiplier of the pattern; ``0`` reproduces ``model`` exactly,
        by default 1.0
    scales : Sequence[tuple[float, float, float]], optional
        ``(length scale m, time scale h, std)`` of each pattern component, by
        default :data:`DEFAULT_SPPT_SCALES`
    per_variable_amplitude : Mapping[str, float] | None, optional
        Amplitude ``a_v`` in [0, 1] per variable; unlisted variables use 1. None
        applies :data:`DEFAULT_PER_VARIABLE_AMPLITUDE` to the variables the model
        has, by default None
    nonnegative : Sequence[str], optional
        Variables floored at zero after perturbation (e.g. humidity), by default ()
    seed : int, optional
        Seed used until :meth:`set_rng` is called, by default 0
    """

    stochastic = True

    def __init__(
        self,
        model: PrognosticModel,
        amp: float = 1.0,
        scales: Sequence[tuple[float, float, float]] = DEFAULT_SPPT_SCALES,
        per_variable_amplitude: Mapping[str, float] | None = None,
        nonnegative: Sequence[str] = (),
        seed: int = 0,
    ) -> None:
        super().__init__()
        if amp < 0:
            raise ValueError("amp must be non-negative")
        if not scales:
            raise ValueError("Pass at least one SPPT scale")
        input_coords = model.input_coords()
        if isinstance(input_coords, tuple) or model.forcing_coords() is not None:
            raise ValueError("StochasticRollout wraps single-input unforced models")
        handshake_dim(input_coords, "lat", -2)
        handshake_dim(input_coords, "lon", -1)
        handshake_dim(input_coords, "variable", -3)
        handshake_dim(input_coords, "lead_time", -4)
        output_coords = model.output_coords(input_coords)
        if output_coords.sizes["lead_time"] != 1:
            raise ValueError("StochasticRollout needs one output lead time per step")

        self.model = model
        self.amp = float(amp)
        self.seed = seed
        self._seed: int | None = None

        # Physical step length sets the AR(1) memory, so any time step works.
        dt = (
            output_coords["lead_time"].values[-1] - input_coords["lead_time"].values[-1]
        )
        self.dt_hours = float(dt / np.timedelta64(1, "h"))
        if self.dt_hours <= 0:
            raise ValueError("Model must step forward in time")

        nlat, nlon = input_coords.sizes["lat"], input_coords.sizes["lon"]
        self._nlat = 2 * (nlat // 2)
        if nlon != 2 * self._nlat:
            raise ValueError("Lat/lon aspect ratio must be N:2N or N+1:2N")
        self._odd_lat = nlat % 2 == 1

        variables = [str(v) for v in input_coords["variable"].values]
        if per_variable_amplitude is None:
            per_variable_amplitude = {
                k: v
                for k, v in DEFAULT_PER_VARIABLE_AMPLITUDE.items()
                if k in variables
            }
        unknown = set(per_variable_amplitude) - set(variables)
        if unknown:
            raise ValueError(f"Unknown variables in per_variable_amplitude: {unknown}")
        if any(not 0.0 <= a <= 1.0 for a in per_variable_amplitude.values()):
            raise ValueError("per_variable_amplitude values must lie in [0, 1]")
        missing = set(nonnegative) - set(variables)
        if missing:
            raise ValueError(f"Unknown variables in nonnegative: {missing}")
        self.per_variable_amplitude = dict(per_variable_amplitude)
        self.nonnegative = tuple(nonnegative)
        self.register_buffer(
            "_variable_amp",
            torch.tensor([per_variable_amplitude.get(v, 1.0) for v in variables]),
        )
        self.register_buffer(
            "_nonnegative_mask", torch.tensor([v in nonnegative for v in variables])
        )

        # Reuse the SPPT spectral covariance of CorrelatedSphericalField. Its
        # constructor samples from the global RNG, so isolate it.
        with fork_rng(0):
            fields = [
                CorrelatedSphericalField(self._nlat, length, tau, sigma, N=1)
                for length, tau, sigma in scales
            ]
        phis, sigmas = [], []
        for field, (_, tau, _) in zip(fields, scales):
            phi_field = np.exp(-_FIELD_DT_HOURS / tau)
            phi = np.exp(-self.dt_hours / tau)
            # Keep the stationary grid-point variance at the model's step.
            rescale = np.sqrt((1 - phi**2) / (1 - phi_field**2))
            sigmas.append(field.sigma_n * rescale)
            phis.append(phi)
        # Every scale shares the grid, so one inverse SHT serves them all.
        self.isht: torch.nn.Module = fields[0].isht
        self.register_buffer("_sigma_n", torch.stack(sigmas).to(torch.complex64))
        self.register_buffer("_phi", torch.tensor(phis, dtype=torch.float32))

    def __str__(self) -> str:
        return f"sppt_{self.model}"

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed the isolated noise stream.

        Parameters
        ----------
        seed : int
            Seed for the noise draws
        reset : bool, optional
            Reset an existing stream, by default True. If False, an already
            seeded stream is kept.
        """
        if reset or self._seed is None:
            self._seed = seed

    def input_coords(self) -> CoordinateSystem:
        """Input coordinate system of the wrapped model.

        Returns
        -------
        CoordinateSystem
            The wrapped model's input signature
        """
        return self.model.input_coords()

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the wrapped model.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate signature or DataArray

        Returns
        -------
        CoordinateSystem
            The wrapped model's output signature
        """
        return self.model.output_coords(input_coords)

    def default_sources(self) -> Any:
        """Recommend the wrapped model's sources.

        Returns
        -------
        Any
            The wrapped model's recommended sources
        """
        return self.model.default_sources()

    # -- noise ---------------------------------------------------------------

    def _generator(
        self, device: torch.device, rng: torch.Tensor | None
    ) -> torch.Generator:
        generator = torch.Generator(device=device)
        if rng is None:
            generator.manual_seed(self.seed if self._seed is None else self._seed)
        else:
            generator.set_state(rng)
        return generator

    def _draw(self, generator: torch.Generator, npattern: int) -> torch.Tensor:
        shape = (self._sigma_n.shape[0], npattern, *self._sigma_n.shape[1:])
        device = self._sigma_n.device
        real = torch.randn(shape, generator=generator, device=device)
        imag = torch.randn(shape, generator=generator, device=device)
        return torch.complex(real, imag)

    def _pattern(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Clipped grid-point pattern ``clip(amp * sum_k r_k, -1, 1)``."""
        # The inverse SHT is linear, so sum the scales before one transform.
        r = self.isht(coeffs.sum(dim=0)) * 4 * np.pi
        if self._odd_lat:
            r = torch.cat([r, r[..., -1:, :]], dim=-2)
        return (self.amp * r).clamp(-1.0, 1.0)

    def _perturb(
        self, x: xr.DataArray, y: xr.DataArray, coeffs: torch.Tensor
    ) -> xr.DataArray:
        """Apply ``y' = x + (1 + r_v) (y - x)`` with one pattern per leading index."""
        if self.amp == 0.0:
            return y
        x_t, _ = x.e2s.to_torch()
        y_t, _ = y.e2s.to_torch()
        lead = y_t.shape[:-4]
        # [*lead, lead_time=1, H, W]: one pattern per leading index.
        r = self._pattern(coeffs).to(y_t.dtype).reshape(*lead, 1, *y_t.shape[-2:])
        # Work variable by variable in place: peak memory is one extra state
        # (the tendency), never a [*lead, variable, H, W] multiplier.
        out = y_t - x_t
        for v, amp in enumerate(self._variable_amp.tolist()):
            if amp != 0.0:
                out[..., v, :, :].mul_(1.0 + amp * r)
        out.add_(x_t)
        for v in torch.nonzero(self._nonnegative_mask).flatten().tolist():
            out[..., v, :, :].clamp_(min=0.0)
        return from_torch(out, y, name=y.name)

    # -- rollout -------------------------------------------------------------

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Perturbed first forecast without iterator hooks.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Returns
        -------
        xr.DataArray
            First perturbed forecast
        """
        return self.initialize(x)[0]

    @torch.inference_mode()
    def initialize(
        self, x: xr.DataArray
    ) -> tuple[xr.DataArray, StochasticRolloutState]:
        """Compute the first perturbed forecast and draw stationary patterns.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Returns
        -------
        tuple[xr.DataArray, StochasticRolloutState]
            First perturbed forecast and the continuation state
        """
        y, inner = self.model.initialize(x)
        npattern = int(np.prod(y.shape[:-4], dtype=int))
        generator = self._generator(self._sigma_n.device, None)
        # Draw coefficients from the AR(1) stationary distribution.
        stationary = self._sigma_n / torch.sqrt(1 - self._phi**2).reshape(-1, 1, 1)
        coeffs = stationary.unsqueeze(1) * self._draw(generator, npattern)
        y = self._perturb(x.isel(lead_time=slice(-1, None)), y, coeffs)
        return y, StochasticRolloutState(inner, coeffs, generator.get_state())

    @torch.inference_mode()
    def step(
        self, y: xr.DataArray, state: StochasticRolloutState
    ) -> tuple[xr.DataArray, StochasticRolloutState]:
        """Advance one perturbed step without modifying ``y`` or ``state``.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast
        state : StochasticRolloutState
            State returned by ``initialize`` or the preceding ``step``

        Returns
        -------
        tuple[xr.DataArray, StochasticRolloutState]
            Next perturbed forecast and state
        """
        if not isinstance(state, StochasticRolloutState):
            raise ValueError("state must come from StochasticRollout")
        y_next, inner = self.model.step(y, state=state.inner)
        generator = self._generator(self._sigma_n.device, state.rng)
        phi = self._phi.reshape(-1, 1, 1, 1)
        noise = self._draw(generator, state.coeffs.shape[1])
        coeffs = phi * state.coeffs + self._sigma_n.unsqueeze(1) * noise
        y_next = self._perturb(y, y_next, coeffs)
        return y_next, StochasticRolloutState(inner, coeffs, generator.get_state())

    def create_iterator(self, x: xr.DataArray) -> Generator[xr.DataArray, None, None]:
        """Yield perturbed forecasts, starting with initialization's prediction.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Yields
        ------
        xr.DataArray
            Perturbed forecasts. The rear hook runs before every yield and the
            front hook before each subsequent step.
        """
        return self._default_create_iterator(x)
