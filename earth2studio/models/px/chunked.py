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

from collections.abc import Generator
from typing import Any

import torch
import xarray as xr

from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.utils.type import CoordinateSystem


class MemberChunked(torch.nn.Module, PrognosticMixin):
    """Run a prognostic model on slices of the leading dimension.

    Activation memory of a forward pass grows with the number of states it
    processes at once. This wrapper advances the leading dimension (usually
    ``ensemble``) ``chunk_size`` states at a time and concatenates the results,
    so a whole ensemble can stay in one work item, e.g. for scorers that need
    every member at each lead time, while peak activation memory scales with
    ``chunk_size`` instead. Outputs equal the unchunked model's.

    Parameters
    ----------
    model : PrognosticModel
        Single-input, unforced prognostic model
    chunk_size : int
        States advanced per forward pass along the leading dimension
    """

    def __init__(self, model: PrognosticModel, chunk_size: int) -> None:
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        input_coords = model.input_coords()
        if isinstance(input_coords, tuple) or model.forcing_coords() is not None:
            raise ValueError("MemberChunked wraps single-input unforced models")
        self.model = model
        self.chunk_size = chunk_size
        self.stochastic = bool(getattr(model, "stochastic", False))

    def __str__(self) -> str:
        return f"chunked_{self.model}"

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed the wrapped model when it is stochastic.

        Parameters
        ----------
        seed : int
            Seed for the wrapped model
        reset : bool, optional
            Reset an existing stream, by default True
        """
        set_rng = getattr(self.model, "set_rng", None)
        if callable(set_rng):
            set_rng(seed, reset=reset)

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

    def _chunks(self, x: xr.DataArray) -> list[xr.DataArray]:
        dim = x.dims[0]
        n = x.sizes[dim]
        return [
            x.isel({dim: slice(i, i + self.chunk_size)})
            for i in range(0, n, self.chunk_size)
        ]

    @staticmethod
    def _join(parts: list[xr.DataArray]) -> xr.DataArray:
        if len(parts) == 1:
            return parts[0]
        out = xr.concat(parts, dim=parts[0].dims[0], combine_attrs="override")
        out.encoding = parts[0].encoding.copy()
        return out

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """First forecast without iterator hooks.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Returns
        -------
        xr.DataArray
            First forecast
        """
        return self.initialize(x)[0]

    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, list[Any]]:
        """Initialize each chunk and join the first forecasts.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Returns
        -------
        tuple[xr.DataArray, list[Any]]
            First forecast and the wrapped model's state per chunk
        """
        outs = [self.model.initialize(part) for part in self._chunks(x)]
        return self._join([y for y, _ in outs]), [s for _, s in outs]

    def step(self, y: xr.DataArray, state: list[Any]) -> tuple[xr.DataArray, list[Any]]:
        """Advance each chunk one step and join the forecasts.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast
        state : list[Any]
            Per-chunk states from ``initialize`` or the preceding ``step``

        Returns
        -------
        tuple[xr.DataArray, list[Any]]
            Next forecast and per-chunk states
        """
        parts = self._chunks(y)
        if not isinstance(state, list) or len(state) != len(parts):
            raise ValueError("state must hold one entry per chunk")
        outs = [self.model.step(p, state=s) for p, s in zip(parts, state)]
        return self._join([y for y, _ in outs]), [s for _, s in outs]

    def create_iterator(self, x: xr.DataArray) -> Generator[xr.DataArray, None, None]:
        """Yield forecasts, starting with initialization's prediction.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``

        Yields
        ------
        xr.DataArray
            Forecasts. The rear hook runs before every yield and the front hook
            before each subsequent step.
        """
        return self._default_create_iterator(x)
