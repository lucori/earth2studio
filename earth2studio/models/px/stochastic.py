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
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
import xarray as xr

from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.models.utils import fork_rng, step_interval
from earth2studio.perturbation.base import Perturbation
from earth2studio.perturbation.multiscale import (
    _NON_NEGATIVE_PREFIXES,
    MultiScaleVariablePerturbation,
)
from earth2studio.utils import coord_array_like
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.type import CoordinateSystem


@dataclass
class _StochasticRolloutState:
    """Serializable continuation state for :class:`StochasticRolloutWrapper`."""

    base_state: Any
    ar1_field: torch.Tensor
    prev_lead_ns: int
    step_index: int
    rng_states: dict[str, torch.Tensor]


def _lead_ns(x: xr.DataArray) -> int:
    return int(
        np.asarray(x.coords["lead_time"].values[-1], dtype="timedelta64[ns]").astype(
            np.int64
        )
    )


def _highpass_backscatter(
    noise: torch.Tensor, cutoff_ratio: float
) -> torch.Tensor:
    """Extract radially high-pass filtered 2D spatial field normalized to unit std."""
    h, w = noise.shape[-2], noise.shape[-1]
    fy = torch.fft.fftfreq(h, device=noise.device).reshape(-1, 1)
    fx = torch.fft.rfftfreq(w, device=noise.device).reshape(1, -1)
    radius = torch.sqrt(fy**2 + fx**2)
    r_max = float(radius.max().item()) if radius.numel() > 0 else 1.0
    cutoff = max(0.0, min(1.0, cutoff_ratio)) * r_max
    # Smooth cosine-squared transition to avoid Gibbs ringing
    transition = torch.clamp((radius - cutoff) / max(0.15 * r_max, 1e-6), 0.0, 1.0)
    mask = torch.sin(0.5 * math.pi * transition) ** 2
    spec = torch.fft.rfft2(noise.float()) * mask
    hp = torch.fft.irfft2(spec, s=(h, w))
    std = hp.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    return (hp / std).to(noise.dtype)


class StochasticRolloutWrapper(torch.nn.Module, PrognosticMixin):
    """Wrap any deterministic :class:`PrognosticModel` with multi-step stochastic
    perturbations and spectral energy backscatter to prevent ensemble collapse
    and autoregressive smoothing.

    Implements continuous-time Ornstein-Uhlenbeck / AR(1) temporal correlation
    whose autocorrelation scales cleanly with arbitrary step sizes ``dt``:

    .. math::

        \\phi(\\Delta t) = \\exp(-\\Delta t / \\tau_{\\text{corr}}), \\qquad
        \\varepsilon_k = \\phi(\\Delta t)\\,\\varepsilon_{k-1}
        + \\sqrt{1 - \\phi(\\Delta t)^2}\\,\\eta_k

    Three physical coupling modes are supported:

    - ``"additive"``: adds per-variable scaled spatially correlated perturbations
      at each rollout step.
    - ``"sppt"``: ECMWF-style Stochastically Perturbed Parametrization Tendencies,
      multiplying the single-step model tendency ``(y_hat - x_prev)`` by
      ``(1 + clip(sppt_std * eps_k, -sppt_clip, sppt_clip))``.
    - ``"hybrid"``: combines SPPT tendency perturbations with additive stochastic
      backscatter (including optional high-wavenumber radial Fourier backscatter
      to restore small-scale energy damped by MSE-trained autoregressive models).

    Parameters
    ----------
    model : PrognosticModel
        Underlying deterministic or stochastic prognostic model to wrap.
    mode : {"hybrid", "sppt", "additive"}, optional
        Stochastic coupling mode, by default ``"hybrid"``.
    additive_amplitude : float, optional
        Dimensionless scale for additive state perturbations (scaled by
        ``variable_scales`` or spatial standard deviation), by default 0.04.
    sppt_std : float, optional
        Standard deviation of the multiplicative SPPT tendency factor, by default
        0.20.
    sppt_clip : float, optional
        Maximum absolute deviation of the SPPT multiplier around 1.0 so
        ``(1 + alpha)`` stays in ``[1 - sppt_clip, 1 + sppt_clip]``, by default
        0.5.
    decorrelation_hours : float, optional
        Temporal decorrelation scale :math:`\\tau_{\\text{corr}}` in hours for
        the continuous-time AR(1) noise process, by default 12.0.
    backscatter_amplitude : float, optional
        Dimensionless amplitude of radial high-wavenumber Fourier backscatter
        injected to counteract autoregressive MSE blur, by default 0.025.
    backscatter_cutoff_ratio : float, optional
        Normalized radial wavenumber threshold in ``[0, 1]`` above which
        backscatter energy is injected, by default 0.35.
    innovation_perturbation : Perturbation | None, optional
        Spatial noise generator used for unit-variance innovations
        :math:`\\eta_k`. Defaults to a multi-scale
        :class:`~earth2studio.perturbation.MultiScaleVariablePerturbation`
        composing :class:`~earth2studio.perturbation.Brown`.
    variable_scales : Mapping[str, float] | None, optional
        Explicit physical scale per variable name (in native units). Variables
        not listed use their per-step spatial standard deviation. By default None.
    clip_non_negative : bool, optional
        Clamp moisture/wind-speed/power variables to ``>= 0``, by default True.
    seed : int | None, optional
        Optional initial RNG seed, by default None.
    """

    stochastic: bool = True

    def __init__(
        self,
        model: PrognosticModel,
        mode: Literal["hybrid", "sppt", "additive"] = "hybrid",
        additive_amplitude: float = 0.04,
        sppt_std: float = 0.20,
        sppt_clip: float = 0.50,
        decorrelation_hours: float = 12.0,
        backscatter_amplitude: float = 0.025,
        backscatter_cutoff_ratio: float = 0.35,
        innovation_perturbation: Perturbation | None = None,
        variable_scales: Mapping[str, float] | torch.Tensor | np.ndarray | None = None,
        clip_non_negative: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("hybrid", "sppt", "additive"):
            raise ValueError(
                f"mode must be one of 'hybrid', 'sppt', 'additive', got {mode!r}"
            )
        if decorrelation_hours <= 0.0:
            raise ValueError("decorrelation_hours must be strictly positive")

        self.model = model
        self.mode = mode
        self.additive_amplitude = float(additive_amplitude)
        self.sppt_std = float(sppt_std)
        self.sppt_clip = float(sppt_clip)
        self.decorrelation_hours = float(decorrelation_hours)
        self.backscatter_amplitude = float(backscatter_amplitude)
        self.backscatter_cutoff_ratio = float(backscatter_cutoff_ratio)
        if isinstance(variable_scales, Mapping):
            self.variable_scales: dict[str, float] | torch.Tensor | None = dict(
                variable_scales
            )
        elif isinstance(variable_scales, (torch.Tensor, np.ndarray)):
            self.variable_scales = torch.as_tensor(
                variable_scales, dtype=torch.float32
            ).reshape(-1)
        else:
            self.variable_scales = None
        self.clip_non_negative = bool(clip_non_negative)

        self.innovation_perturbation: Perturbation = (
            innovation_perturbation
            if innovation_perturbation is not None
            else MultiScaleVariablePerturbation(
                noise_amplitude=1.0,
                bands=((2.5, 0.70), (1.0, 0.30)),
                scale_by_spatial_std=False,
                centred=True,
                clip_non_negative=False,
            )
        )
        self._seed: int | None = seed
        self._rng_states: dict[str, torch.Tensor] = {}
        if seed is not None:
            self.set_rng(seed, reset=True)

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed the stochastic rollout stream and underlying perturbation."""
        if reset or self._seed is None:
            self._seed = seed
            self._rng_states = {}
        set_rng = getattr(self.innovation_perturbation, "set_rng", None)
        if callable(set_rng):
            set_rng(seed + 7919, reset=reset)
        base_set_rng = getattr(self.model, "set_rng", None)
        if callable(base_set_rng):
            base_set_rng(seed, reset=reset)

    def input_coords(self) -> CoordinateSystem | tuple[CoordinateSystem, ...]:
        return self.model.input_coords()

    def forcing_coords(self) -> CoordinateSystem | tuple[CoordinateSystem, ...] | None:
        return self.model.forcing_coords()

    def output_coords(
        self, *input_coords: CoordinateSystem
    ) -> CoordinateSystem | tuple[CoordinateSystem, ...]:
        return self.model.output_coords(*input_coords)

    def default_sources(self) -> Any:
        return self.model.default_sources()

    def _variable_scale_tensor(
        self, y: xr.DataArray, tensor: torch.Tensor
    ) -> torch.Tensor:
        if "variable" not in y.dims:
            return tensor.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6).to(
                tensor.dtype
            )
        var_axis = y.dims.index("variable")
        var_names = [str(v).split(":", 1)[0] for v in y.coords["variable"].values]

        if isinstance(self.variable_scales, torch.Tensor):
            if self.variable_scales.numel() != len(var_names):
                raise ValueError(
                    f"variable_scales tensor has {self.variable_scales.numel()} entries, "
                    f"expected {len(var_names)}"
                )
            shape = [1] * tensor.ndim
            shape[var_axis] = len(var_names)
            return self.variable_scales.to(
                device=tensor.device, dtype=tensor.dtype
            ).reshape(shape)

        spatial_std = tensor.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        reduce_dims = tuple(d for d in range(tensor.ndim - 2) if d != var_axis)
        if reduce_dims:
            spatial_std = spatial_std.mean(dim=reduce_dims, keepdim=True)
        scales = spatial_std.to(tensor.dtype)

        if isinstance(self.variable_scales, dict):
            scales = scales.clone()
            for idx, name in enumerate(var_names):
                if name in self.variable_scales:
                    slc = [slice(None)] * tensor.ndim
                    slc[var_axis] = idx
                    scales[tuple(slc)] = float(self.variable_scales[name])
        return scales

    def _clip_non_negative(
        self, y: xr.DataArray, tensor: torch.Tensor
    ) -> torch.Tensor:
        if not self.clip_non_negative or "variable" not in y.dims:
            return tensor
        var_axis = y.dims.index("variable")
        var_names = [str(v).split(":", 1)[0] for v in y.coords["variable"].values]
        clip_indices = [
            idx
            for idx, name in enumerate(var_names)
            if any(name.startswith(prefix) for prefix in _NON_NEGATIVE_PREFIXES)
        ]
        if not clip_indices:
            return tensor
        out = tensor.clone()
        for idx in clip_indices:
            slc = [slice(None)] * tensor.ndim
            slc[var_axis] = idx
            out[tuple(slc)] = torch.clamp(out[tuple(slc)], min=0.0)
        return out

    def _draw_innovation(
        self,
        template: xr.DataArray,
        device: torch.device,
        dtype: torch.dtype,
        rng_states: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        zeros = from_torch(torch.zeros(template.shape, dtype=dtype, device=device), template)
        with fork_rng(self._seed, device, rng_states):
            eta, _ = self.innovation_perturbation(zeros).e2s.to_torch()
        std = eta.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return (eta.float() / std).to(dtype)

    def _apply_stochastic_step(
        self,
        x_prev: xr.DataArray,
        y_hat: xr.DataArray,
        prev_ar1: torch.Tensor | None,
        dt_hours: float,
        rng_states: dict[str, torch.Tensor],
    ) -> tuple[xr.DataArray, torch.Tensor]:
        y_t, _ = y_hat.e2s.to_torch()
        x_prev_t, _ = x_prev.e2s.to_torch()
        # Align lead_time slice if x_prev carries history frames
        if x_prev_t.shape != y_t.shape and "lead_time" in x_prev.dims:
            lt_axis = x_prev.dims.index("lead_time")
            slc = [slice(None)] * x_prev_t.ndim
            slc[lt_axis] = slice(-y_t.shape[lt_axis], None)
            x_prev_t = x_prev_t[tuple(slc)]

        eta = self._draw_innovation(y_hat, y_t.device, y_t.dtype, rng_states)
        phi = math.exp(-max(dt_hours, 1e-6) / self.decorrelation_hours)
        if prev_ar1 is None or prev_ar1.shape != eta.shape:
            ar1 = eta
        else:
            ar1 = phi * prev_ar1.to(y_t.device, y_t.dtype) + math.sqrt(
                max(0.0, 1.0 - phi * phi)
            ) * eta

        # Continuous-time Wiener scaling for additive/backscatter terms
        dt_scale = math.sqrt(max(dt_hours, 1e-6) / 6.0)
        scales = self._variable_scale_tensor(y_hat, y_t)

        if self.mode == "sppt":
            tendency = y_t - x_prev_t
            alpha = torch.clamp(self.sppt_std * ar1, -self.sppt_clip, self.sppt_clip)
            y_out = x_prev_t + (1.0 + alpha) * tendency
        elif self.mode == "additive":
            y_out = y_t + (self.additive_amplitude * dt_scale) * scales * ar1
        else:
            # Hybrid: SPPT tendency perturbation + additive OU state noise
            tendency = y_t - x_prev_t
            alpha = torch.clamp(self.sppt_std * ar1, -self.sppt_clip, self.sppt_clip)
            y_out = x_prev_t + (1.0 + alpha) * tendency
            if self.additive_amplitude > 0.0:
                y_out = y_out + (self.additive_amplitude * dt_scale) * scales * ar1

        if self.backscatter_amplitude > 0.0:
            hp = _highpass_backscatter(eta, self.backscatter_cutoff_ratio)
            y_out = y_out + (self.backscatter_amplitude * dt_scale) * scales * hp

        y_out = self._clip_non_negative(y_hat, y_out)
        out_da = from_torch(y_out, y_hat)
        out_da.encoding = y_hat.encoding.copy()
        return out_da, ar1

    @torch.inference_mode()
    def initialize(
        self, x: xr.DataArray
    ) -> tuple[xr.DataArray, _StochasticRolloutState]:
        y_hat, base_state = self.model.initialize(x)
        y_hat_da = cast(xr.DataArray, y_hat)
        rng_states = {k: v.clone() for k, v in self._rng_states.items()}
        prev_ns = _lead_ns(x)
        curr_ns = _lead_ns(y_hat_da)
        dt_hours = max((curr_ns - prev_ns) / 3.6e12, 1e-3)
        y_stoch, ar1 = self._apply_stochastic_step(
            x, y_hat_da, None, dt_hours, rng_states
        )
        state = _StochasticRolloutState(
            base_state=base_state,
            ar1_field=ar1,
            prev_lead_ns=curr_ns,
            step_index=1,
            rng_states=rng_states,
        )
        return y_stoch, state

    @torch.inference_mode()
    def step(
        self, y: xr.DataArray, state: _StochasticRolloutState
    ) -> tuple[xr.DataArray, _StochasticRolloutState]:
        y_hat, next_base_state = self.model.step(y, state=state.base_state)
        y_hat_da = cast(xr.DataArray, y_hat)
        rng_states = {k: v.clone() for k, v in state.rng_states.items()}
        curr_ns = _lead_ns(y_hat_da)
        dt_hours = max((curr_ns - state.prev_lead_ns) / 3.6e12, 1e-3)
        y_stoch, ar1 = self._apply_stochastic_step(
            y, y_hat_da, state.ar1_field, dt_hours, rng_states
        )
        next_state = _StochasticRolloutState(
            base_state=next_base_state,
            ar1_field=ar1,
            prev_lead_ns=curr_ns,
            step_index=state.step_index + 1,
            rng_states=rng_states,
        )
        return y_stoch, next_state

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        return cast(xr.DataArray, self._default_call(x))

    @torch.inference_mode()
    def create_iterator(
        self, x: xr.DataArray
    ) -> Generator[xr.DataArray, None, None]:
        yield from cast(
            Generator[xr.DataArray, None, None],
            self._default_create_iterator(x),
        )


def plan_min_step_decomposition(
    target_hours: int, available_steps_hours: Sequence[int]
) -> list[int]:
    """Compute a minimum-step decomposition of ``target_hours`` using native model
    cadences (exact coin-change DP), minimizing autoregressive compositions.

    Parameters
    ----------
    target_hours : int
        Target lead time in hours (must be >= 0).
    available_steps_hours : Sequence[int]
        Positive integer step sizes (in hours) available in the model bank.

    Returns
    -------
    list[int]
        Ordered list of step sizes (largest first) summing to ``target_hours``.

    Raises
    ------
    ValueError
        If ``target_hours`` cannot be decomposed by ``available_steps_hours``.
    """
    if target_hours < 0:
        raise ValueError(f"target_hours must be non-negative, got {target_hours}")
    if target_hours == 0:
        return []
    steps = sorted({int(s) for s in available_steps_hours if int(s) > 0}, reverse=True)
    if not steps:
        raise ValueError("available_steps_hours must contain at least one positive step")

    inf = target_hours + 1
    dp = [inf] * (target_hours + 1)
    choice = [-1] * (target_hours + 1)
    dp[0] = 0
    for h in range(1, target_hours + 1):
        for s in steps:
            if s <= h and dp[h - s] + 1 < dp[h]:
                dp[h] = dp[h - s] + 1
                choice[h] = s
    if dp[target_hours] >= inf:
        raise ValueError(
            f"Target lead {target_hours}h cannot be decomposed using steps {steps}"
        )
    plan: list[int] = []
    cur = target_hours
    while cur > 0:
        s = choice[cur]
        plan.append(s)
        cur -= s
    return sorted(plan, reverse=True)


class VariableStepPrognostic(torch.nn.Module):
    """Any-:math:`\\Delta t` / variable step-size rollout engine composing a bank
    of multi-cadence :class:`PrognosticModel` instances with optional continuous
    temporal interpolation.

    Minimizes autoregressive error accumulation by taking the fewest possible
    native steps (e.g., 24h coarse steps + 6h fine steps as in Pangu-Weather),
    and emits states at arbitrary non-uniform lead times (e.g., hourly day-ahead
    for EPEX/EEX intraday trading, 6-hourly for days 2-3, daily for days 4-10)
    via cubic Hermite, linear, or pluggable learned interpolation.

    Parameters
    ----------
    models : Mapping[int | np.timedelta64, PrognosticModel]
        Mapping from native step size (hours or ``np.timedelta64``) to a
        single-slot :class:`PrognosticModel`.
    interpolation : {"linear", "hermite"}, optional
        Temporal interpolation scheme for fractional lead times between native
        anchor knots, by default ``"linear"``.
    interpolator : Callable[[xr.DataArray, xr.DataArray, float], xr.DataArray] | None, optional
        Optional custom interpolator ``fn(state_a, state_b, alpha) -> state``
        (e.g., wrapping a learned model such as ``InterpModAFNO``). Overrides
        ``interpolation`` when set. By default None.
    """

    def __init__(
        self,
        models: Mapping[int | np.timedelta64, PrognosticModel],
        interpolation: Literal["linear", "hermite"] = "linear",
        interpolator: (
            Callable[[xr.DataArray, xr.DataArray, float], xr.DataArray] | None
        ) = None,
    ) -> None:
        super().__init__()
        if not models:
            raise ValueError("models bank must be non-empty")
        if interpolation not in ("linear", "hermite"):
            raise ValueError(
                f"interpolation must be 'linear' or 'hermite', got {interpolation!r}"
            )
        self.models: dict[int, PrognosticModel] = {}
        for key, model in models.items():
            if isinstance(key, np.timedelta64):
                hours = int(key / np.timedelta64(1, "h"))
            else:
                hours = int(key)
            if hours <= 0:
                raise ValueError(f"Model cadence must be positive hours, got {key!r}")
            self.models[hours] = model
        self.cadences: tuple[int, ...] = tuple(sorted(self.models.keys(), reverse=True))
        self.min_cadence: int = self.cadences[-1]
        self.interpolation = interpolation
        self.interpolator = interpolator

    def to(self, device: Any) -> VariableStepPrognostic:  # type: ignore[override]
        super().to(device)
        for hours in self.models:
            self.models[hours] = self.models[hours].to(device)
        return self

    def set_rng(self, seed: int, reset: bool = True) -> None:
        for idx, hours in enumerate(self.cadences):
            fn = getattr(self.models[hours], "set_rng", None)
            if callable(fn):
                fn(seed + 4099 * idx, reset=reset)

    def _interpolate_pair(
        self,
        a: xr.DataArray,
        b: xr.DataArray,
        target_lead: np.timedelta64,
        alpha: float,
        prev_a: xr.DataArray | None = None,
        next_b: xr.DataArray | None = None,
    ) -> xr.DataArray:
        if self.interpolator is not None:
            out = self.interpolator(a, b, alpha)
            return out.assign_coords(lead_time=np.array([target_lead]))

        a_t, _ = a.e2s.to_torch()
        b_t, _ = b.e2s.to_torch()
        t = float(alpha)

        if self.interpolation == "hermite" and (prev_a is not None or next_b is not None):
            # Catmull-Rom tangent estimation for C1 temporal smoothness
            m0 = (
                0.5 * (b_t - prev_a.e2s.to_torch()[0])
                if prev_a is not None
                else (b_t - a_t)
            )
            m1 = (
                0.5 * (next_b.e2s.to_torch()[0] - a_t)
                if next_b is not None
                else (b_t - a_t)
            )
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            interp_t = h00 * a_t + h10 * m0 + h01 * b_t + h11 * m1
        else:
            interp_t = (1.0 - t) * a_t + t * b_t

        sig = coord_array_like(a, {"lead_time": np.array([target_lead])})
        out = from_torch(interp_t, sig)
        out.encoding = a.encoding.copy()
        return out

    @torch.inference_mode()
    def rollout_schedule(
        self,
        x0: xr.DataArray,
        target_leads: Sequence[int | float | np.timedelta64],
    ) -> Generator[xr.DataArray, None, None]:
        """Stream forecasts at an arbitrary ordered sequence of lead times.

        Only the minimal set of native anchor knots needed to bracket
        ``target_leads`` is stepped forward, using minimum-step decomposition
        over the multi-cadence model bank; intermediate non-anchor leads are
        interpolated on-the-fly so memory stays O(1) in rollout length.

        Parameters
        ----------
        x0 : xr.DataArray
            Initial condition at ``lead_time = 0h``.
        target_leads : Sequence[int | float | np.timedelta64]
            Monotonically non-decreasing requested lead times (in hours if
            numeric, or ``np.timedelta64``).

        Yields
        ------
        xr.DataArray
            Forecast at each requested lead time in ``target_leads``.
        """
        leads_ns: list[int] = []
        for lt in target_leads:
            if isinstance(lt, np.timedelta64):
                ns = int(np.asarray(lt, dtype="timedelta64[ns]").astype(np.int64))
            else:
                ns = int(round(float(lt) * 3.6e12))
            if ns < 0:
                raise ValueError(f"Lead times must be non-negative, got {lt!r}")
            leads_ns.append(ns)
        if leads_ns != sorted(leads_ns):
            raise ValueError("target_leads must be monotonically non-decreasing")
        if not leads_ns:
            return

        # Determine anchor knots on multiples of min_cadence that bracket targets
        step_ns = int(self.min_cadence * 3.6e12)
        needed_anchors_h: set[int] = {0}
        for ns in leads_ns:
            lo_h = (ns // step_ns) * self.min_cadence
            hi_h = ((ns + step_ns - 1) // step_ns) * self.min_cadence
            needed_anchors_h.add(lo_h)
            needed_anchors_h.add(hi_h)
        max_anchor_h = max(needed_anchors_h)

        # Build greedy transition path of anchors covering all needed_anchors_h
        anchors: dict[int, xr.DataArray] = {0: x0.isel(lead_time=[-1])}
        sorted_needed = sorted(needed_anchors_h)
        current_h = 0
        current_state = anchors[0]

        for target_h in sorted_needed:
            if target_h == current_h:
                continue
            delta_h = target_h - current_h
            plan = plan_min_step_decomposition(delta_h, self.cadences)
            for s in plan:
                model_s = self.models[s]
                next_state = cast(xr.DataArray, model_s(current_state))
                # Ensure exact lead_time accumulation
                next_lead = np.timedelta64(current_h + s, "h")
                next_state = next_state.assign_coords(lead_time=np.array([next_lead]))
                current_h += s
                current_state = next_state
                anchors[current_h] = current_state

        anchor_hours = sorted(anchors.keys())
        for ns in leads_ns:
            target_td = np.timedelta64(ns, "ns")
            exact_h = ns / 3.6e12
            if abs(exact_h - round(exact_h)) < 1e-9 and int(round(exact_h)) in anchors:
                yield anchors[int(round(exact_h))]
                continue

            # Find bracketing anchors [h_lo, h_hi]
            idx = int(np.searchsorted(anchor_hours, exact_h, side="right")) - 1
            idx = max(0, min(idx, len(anchor_hours) - 2))
            h_lo = anchor_hours[idx]
            h_hi = anchor_hours[idx + 1]
            alpha = (exact_h - h_lo) / float(h_hi - h_lo)
            prev_a = anchors[anchor_hours[idx - 1]] if idx > 0 else None
            next_b = (
                anchors[anchor_hours[idx + 2]]
                if idx + 2 < len(anchor_hours)
                else None
            )
            yield self._interpolate_pair(
                anchors[h_lo],
                anchors[h_hi],
                target_td,
                alpha,
                prev_a=prev_a,
                next_b=next_b,
            )
