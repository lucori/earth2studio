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
from collections.abc import Mapping, Sequence

import numpy as np
import torch
import xarray as xr

from earth2studio.perturbation.brown import Brown
from earth2studio.utils import handshake_dim
from earth2studio.utils.cupy import from_torch

_NON_NEGATIVE_PREFIXES: tuple[str, ...] = ("q", "tcwv", "r", "tp", "ws", "wp")


class MultiScaleVariablePerturbation:
    """Multi-scale, variable-aware spatially correlated perturbation.

    Composes :class:`~earth2studio.perturbation.Brown` spectral noise across
    multiple wavenumber reddening exponents (e.g., synoptic and mesoscale bands),
    scales amplitudes per physical variable (either from explicit climatological
    scales such as ``FCN.scale`` or adaptive per-variable spatial standard
    deviation), optionally pairs members antithetically (``+dx`` / ``-dx``) for
    a zero-mean initial-condition perturbation, and enforces physical
    non-negativity on moisture/speed variables.

    Conforms to :class:`~earth2studio.perturbation.Perturbation` and works both
    directly in ensemble workflows and as a seeding perturbation inside
    :class:`~earth2studio.perturbation.BredVector` or
    :class:`~earth2studio.models.px.StochasticRolloutWrapper`.

    Parameters
    ----------
    noise_amplitude : float, optional
        Global dimensionless amplitude multiplier, by default 0.05.
    bands : Sequence[tuple[float, float]], optional
        Sequence of ``(reddening, weight)`` pairs passed to internal
        :class:`~earth2studio.perturbation.Brown` generators. Weights are
        L2-normalized so total unit variance is preserved across bands.
        By default ``((2.5, 0.75), (1.0, 0.25))`` (synoptic + mesoscale).
    variable_scales : Mapping[str, float] | torch.Tensor | np.ndarray | None, optional
        Explicit physical scale per variable name (e.g., ``{"u100m": 1.2}``) or
        a per-variable tensor/array (such as ``FCN.scale``). Variables not
        present in a mapping fall back to spatial standard deviation when
        ``scale_by_spatial_std=True``, or ``1.0`` otherwise. By default None.
    scale_by_spatial_std : bool, optional
        If True, scale variables not listed in ``variable_scales`` by their
        per-variable spatial standard deviation over ``(lat, lon)``. By default True.
    centred : bool, optional
        If True and an ensemble/batch dimension with size >= 2 is present,
        apply antithetic ``(+dx, -dx)`` pairs so the ensemble mean is preserved.
        By default True.
    ensemble_dim : str, optional
        Name of the ensemble dimension used for antithetic pairing, by default
        ``"ensemble"``.
    clip_non_negative : bool, optional
        If True, clamp non-negative physical variables (humidity, precipitation,
        wind speed/power) at 0 after perturbation. By default True.
    """

    def __init__(
        self,
        noise_amplitude: float = 0.05,
        bands: Sequence[tuple[float, float]] = ((2.5, 0.75), (1.0, 0.25)),
        variable_scales: Mapping[str, float] | torch.Tensor | np.ndarray | None = None,
        scale_by_spatial_std: bool = True,
        centred: bool = True,
        ensemble_dim: str = "ensemble",
        clip_non_negative: bool = True,
    ) -> None:
        if noise_amplitude < 0.0:
            raise ValueError(
                f"noise_amplitude must be non-negative, got {noise_amplitude}"
            )
        if not bands:
            raise ValueError("bands must contain at least one (reddening, weight) pair")

        weights = [float(w) for _, w in bands]
        norm = math.sqrt(sum(w * w for w in weights))
        if norm <= 0.0:
            raise ValueError("Band weights must have positive L2 norm")

        self.noise_amplitude = float(noise_amplitude)
        self.bands = tuple((float(r), float(w) / norm) for r, w in bands)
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
        self.scale_by_spatial_std = bool(scale_by_spatial_std)
        self.centred = bool(centred)
        self.ensemble_dim = ensemble_dim
        self.clip_non_negative = bool(clip_non_negative)

        # Reuse earth2studio.perturbation.Brown primitives for spectral noise
        self._generators: list[Brown] = [
            Brown(noise_amplitude=1.0, reddening=r) for r, _ in self.bands
        ]
        self._seed: int | None = None

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed internal spectral noise streams deterministically."""
        if reset or self._seed is None:
            self._seed = seed
        for idx, gen in enumerate(self._generators):
            gen.set_rng(seed + 1009 * (idx + 1), reset=reset)

    def _compute_variable_scales(
        self, x: xr.DataArray, tensor: torch.Tensor
    ) -> torch.Tensor:
        """Build a broadcastable per-variable scale tensor."""
        if "variable" not in x.dims:
            if self.scale_by_spatial_std:
                std = tensor.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
                return std.to(tensor.dtype)
            return torch.ones(1, dtype=tensor.dtype, device=tensor.device)

        var_axis = x.dims.index("variable")
        var_names = [str(v).split(":", 1)[0] for v in x.coords["variable"].values]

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

        if self.scale_by_spatial_std:
            spatial_std = (
                tensor.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            )
            reduce_dims = tuple(
                d
                for d in range(tensor.ndim - 2)
                if d != var_axis
            )
            if reduce_dims:
                spatial_std = spatial_std.mean(dim=reduce_dims, keepdim=True)
            scales = spatial_std.to(tensor.dtype)
        else:
            shape = [1] * tensor.ndim
            shape[var_axis] = len(var_names)
            scales = torch.ones(shape, dtype=tensor.dtype, device=tensor.device)

        if isinstance(self.variable_scales, dict):
            scales = scales.clone()
            for idx, name in enumerate(var_names):
                if name in self.variable_scales:
                    slc = [slice(None)] * tensor.ndim
                    slc[var_axis] = idx
                    scales[tuple(slc)] = float(self.variable_scales[name])

        return scales

    def _clip_non_negative(
        self, x: xr.DataArray, tensor: torch.Tensor
    ) -> torch.Tensor:
        if not self.clip_non_negative or "variable" not in x.dims:
            return tensor
        var_axis = x.dims.index("variable")
        var_names = [str(v).split(":", 1)[0] for v in x.coords["variable"].values]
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

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Apply multi-scale variable-aware perturbation to ``x``."""
        handshake_dim(x, required_dim="lat", required_index=-2)
        handshake_dim(x, required_dim="lon", required_index=-1)

        tensor, _ = x.e2s.to_torch()
        if self.noise_amplitude == 0.0:
            return from_torch(tensor.clone(), x)

        # Determine whether antithetic pairing applies along ensemble_dim
        pair_axis: int | None = None
        if self.centred and self.ensemble_dim in x.dims:
            ens_size = x.sizes[self.ensemble_dim]
            if ens_size >= 2:
                pair_axis = x.dims.index(self.ensemble_dim)

        if pair_axis is not None:
            ens_size = tensor.shape[pair_axis]
            n_pairs = ens_size // 2
            n_draws = n_pairs + (ens_size % 2)
            draw_da = x.isel({self.ensemble_dim: slice(0, n_draws)})
            zeros_da = from_torch(
                torch.zeros(
                    draw_da.shape, dtype=tensor.dtype, device=tensor.device
                ),
                draw_da,
            )
            half_noise = torch.zeros(
                draw_da.shape, dtype=tensor.dtype, device=tensor.device
            )
            for gen, (_, weight) in zip(self._generators, self.bands):
                band_sample, _ = gen(zeros_da).e2s.to_torch()
                half_noise = half_noise + weight * band_sample

            # Normalize realized spatial std per sample to unit variance
            sample_std = (
                half_noise.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            )
            half_noise = (half_noise.float() / sample_std).to(tensor.dtype)

            # Assemble antithetic pairs (+d, -d) along pair_axis
            noise = torch.empty_like(tensor)
            for k in range(n_pairs):
                src = [slice(None)] * tensor.ndim
                src[pair_axis] = k
                pos = [slice(None)] * tensor.ndim
                pos[pair_axis] = 2 * k
                neg = [slice(None)] * tensor.ndim
                neg[pair_axis] = 2 * k + 1
                val = half_noise[tuple(src)]
                noise[tuple(pos)] = val
                noise[tuple(neg)] = -val
            if ens_size % 2 == 1:
                last_src = [slice(None)] * tensor.ndim
                last_src[pair_axis] = n_pairs
                last_dst = [slice(None)] * tensor.ndim
                last_dst[pair_axis] = ens_size - 1
                # Keep odd trailing member zero-mean spatially
                rem = half_noise[tuple(last_src)]
                noise[tuple(last_dst)] = rem - rem.mean(dim=(-2, -1), keepdim=True)
        else:
            zeros_da = from_torch(torch.zeros_like(tensor), x)
            noise = torch.zeros_like(tensor)
            for gen, (_, weight) in zip(self._generators, self.bands):
                band_sample, _ = gen(zeros_da).e2s.to_torch()
                noise = noise + weight * band_sample
            sample_std = (
                noise.float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            )
            noise = (noise.float() / sample_std).to(tensor.dtype)

        scales = self._compute_variable_scales(x, tensor)
        perturbed = tensor + self.noise_amplitude * scales * noise
        perturbed = self._clip_non_negative(x, perturbed)
        return from_torch(perturbed, x)
