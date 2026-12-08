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

import torch

from earth2studio.grids import GridDefinition
from earth2studio.models.dx.derived import DerivedWS, _DerivedDiagnostic


class DerivedWindPower(_DerivedDiagnostic):
    """Derive hub-height wind speed, normalized IEC wind-power capacity factor,
    and optional 10 m wind speed / heating degree-day proxy on the fly.

    Reuses :class:`~earth2studio.models.dx.derived.DerivedWS` for vector wind
    speed magnitude and maps 100 m wind speed through a standard cubic IEC
    Class-II/III turbine power curve:

    - :math:`w < v_{\\text{in}}`: :math:`P = 0`
    - :math:`v_{\\text{in}} \\le w < v_{\\text{rated}}`:
      :math:`P = (w^3 - v_{\\text{in}}^3) / (v_{\\text{rated}}^3 - v_{\\text{in}}^3)`
    - :math:`v_{\\text{rated}} \\le w \\le v_{\\text{out}} - \\delta`: :math:`P = 1`
    - :math:`v_{\\text{out}} - \\delta < w < v_{\\text{out}}`: smooth linear
      fleet cut-out ramp to :math:`0` (representing spatially aggregated wind
      parks); hard cut-out when ``smooth_cutout_width == 0.0``
    - :math:`w \\ge v_{\\text{out}}`: :math:`P = 0`

    Parameters
    ----------
    grid : str | GridDefinition, optional
        Spatial grid configured before coordinate planning, by default
        ``"latlon-0.25deg"``.
    cut_in : float, optional
        Turbine cut-in wind speed in m/s, by default 3.0.
    rated : float, optional
        Turbine rated wind speed in m/s, by default 12.0.
    cut_out : float, optional
        Turbine storm cut-out wind speed in m/s, by default 25.0.
    smooth_cutout_width : float, optional
        Width (m/s) of the linear storm-cutout taper below ``cut_out`` to model
        spatially aggregated fleets; set 0.0 for hard cut-out, by default 2.0.
    include_ws10m : bool, optional
        Also compute ``ws10m`` from ``(u10m, v10m)``, by default False.
    include_hdd : bool, optional
        Also compute heating degree-day proxy ``hdd = max(0, t_base - t2m)``
        in K from ``t2m``, by default False.
    hdd_base_kelvin : float, optional
        Base temperature for HDD in Kelvin (default 291.15 K = 18 C).
    """

    def __init__(
        self,
        grid: str | GridDefinition = "latlon-0.25deg",
        cut_in: float = 3.0,
        rated: float = 12.0,
        cut_out: float = 25.0,
        smooth_cutout_width: float = 2.0,
        include_ws10m: bool = False,
        include_hdd: bool = False,
        hdd_base_kelvin: float = 291.15,
    ) -> None:
        super().__init__(grid)
        if not (0.0 <= cut_in < rated < cut_out):
            raise ValueError(
                f"Require 0 <= cut_in < rated < cut_out, got {(cut_in, rated, cut_out)}"
            )
        if smooth_cutout_width < 0.0 or (cut_out - smooth_cutout_width) < rated:
            raise ValueError(
                "smooth_cutout_width must be >= 0 and keep (cut_out - width) >= rated"
            )

        self.cut_in = float(cut_in)
        self.rated = float(rated)
        self.cut_out = float(cut_out)
        self.smooth_cutout_width = float(smooth_cutout_width)
        self.include_ws10m = bool(include_ws10m)
        self.include_hdd = bool(include_hdd)
        self.hdd_base_kelvin = float(hdd_base_kelvin)

        ws_levels: list[int | str] = ["100m"]
        if self.include_ws10m:
            ws_levels.append("10m")
        # Delegate wind-speed calculation to earth2studio's DerivedWS primitive
        self._derived_ws = DerivedWS(levels=ws_levels, grid=grid)

        self.in_variables: list[str] = list(self._derived_ws.in_variables)
        if self.include_hdd:
            self.in_variables.append("t2m")

        self.out_variables: list[str] = ["ws100m", "wp100m"]
        if self.include_ws10m:
            self.out_variables.append("ws10m")
        if self.include_hdd:
            self.out_variables.append("hdd")

    def wind_speed_to_power(self, ws: torch.Tensor) -> torch.Tensor:
        """Map 100 m wind speed (m/s) to normalized capacity factor in ``[0, 1]``."""
        w = ws.float()
        denom = (self.rated**3) - (self.cut_in**3)
        cubic = ((w**3) - (self.cut_in**3)) / denom
        power = torch.where(
            (w >= self.cut_in) & (w < self.rated),
            cubic,
            torch.zeros_like(w),
        )
        taper_start = self.cut_out - self.smooth_cutout_width
        power = torch.where(
            (w >= self.rated) & (w <= taper_start),
            torch.ones_like(w),
            power,
        )
        if self.smooth_cutout_width > 0.0:
            taper = (self.cut_out - w) / self.smooth_cutout_width
            power = torch.where(
                (w > taper_start) & (w < self.cut_out),
                taper,
                power,
            )
        return torch.clamp(power, 0.0, 1.0).to(ws.dtype)

    def _compute(self, x: torch.Tensor) -> torch.Tensor:
        n_ws_in = len(self._derived_ws.in_variables)
        ws_all = self._derived_ws._compute(x[..., :n_ws_in, :, :])
        ws100m = ws_all[..., 0:1, :, :]
        wp100m = self.wind_speed_to_power(ws100m)

        outputs = [ws100m, wp100m]
        if self.include_ws10m:
            outputs.append(ws_all[..., 1:2, :, :])
        if self.include_hdd:
            t2m = x[..., n_ws_in : n_ws_in + 1, :, :]
            hdd = torch.clamp(self.hdd_base_kelvin - t2m, min=0.0)
            outputs.append(hdd)
        return torch.cat(outputs, dim=-3)
