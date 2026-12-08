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

from dataclasses import dataclass

import torch

from earth2studio.grids import GridDefinition
from earth2studio.models.dx.derived import _DerivedDiagnostic


@dataclass(frozen=True)
class PowerCurveConfig:
    """Normalized wind turbine power curve and hub-height wind settings.

    The defaults describe a generic IEC class II/III turbine with a cubic ramp
    between cut-in and rated speed.

    Parameters
    ----------
    cut_in : float, optional
        Wind speed (m/s) below which the turbine produces nothing, by default 3.0
    rated : float, optional
        Wind speed (m/s) at and above which the turbine produces rated power,
        by default 12.0
    cut_out : float, optional
        Wind speed (m/s) at and above which the turbine shuts down, by default 25.0
    hub_height : float, optional
        Hub height (m), by default 100.0
    reference_height : float, optional
        Height (m) of the wind used by the power-law fallback, by default 10.0
    alpha : float, optional
        Power-law shear exponent of the fallback, by default 0.143 (1/7)
    """

    cut_in: float = 3.0
    rated: float = 12.0
    cut_out: float = 25.0
    hub_height: float = 100.0
    reference_height: float = 10.0
    alpha: float = 0.143

    def __post_init__(self) -> None:
        if not 0.0 <= self.cut_in < self.rated < self.cut_out:
            raise ValueError("Power curve needs 0 <= cut_in < rated < cut_out")
        if self.hub_height <= 0 or self.reference_height <= 0:
            raise ValueError("Heights must be positive")


def hub_height_wind_speed(
    u: torch.Tensor,
    v: torch.Tensor,
    config: PowerCurveConfig = PowerCurveConfig(),
    from_reference_height: bool = False,
) -> torch.Tensor:
    """Wind speed at hub height from wind components.

    Parameters
    ----------
    u : torch.Tensor
        Eastward wind (m/s)
    v : torch.Tensor
        Northward wind (m/s)
    config : PowerCurveConfig, optional
        Heights and shear exponent, by default PowerCurveConfig()
    from_reference_height : bool, optional
        If True, ``u`` and ``v`` are at ``config.reference_height`` and are
        scaled to hub height with the power law
        ``ws_hub = ws_ref * (hub_height / reference_height) ** alpha``. If False,
        they are already at hub height, by default False

    Returns
    -------
    torch.Tensor
        Hub-height wind speed (m/s)
    """
    ws = torch.sqrt(u**2 + v**2)
    if from_reference_height:
        ws = ws * (config.hub_height / config.reference_height) ** config.alpha
    return ws


def capacity_factor(
    ws: torch.Tensor, config: PowerCurveConfig = PowerCurveConfig()
) -> torch.Tensor:
    """Normalized capacity factor from hub-height wind speed.

    ``cf = (ws^3 - cut_in^3) / (rated^3 - cut_in^3)`` for ``cut_in <= ws < rated``,
    ``1`` for ``rated <= ws < cut_out`` and ``0`` otherwise, so ``cf`` lies in
    ``[0, 1]`` and is continuous at cut-in and rated speed. NaN stays NaN.

    Parameters
    ----------
    ws : torch.Tensor
        Hub-height wind speed (m/s)
    config : PowerCurveConfig, optional
        Power curve, by default PowerCurveConfig()

    Returns
    -------
    torch.Tensor
        Capacity factor in [0, 1]
    """
    ci3, r3 = config.cut_in**3, config.rated**3
    ramp = ((ws**3 - ci3) / (r3 - ci3)).clamp(0.0, 1.0)
    cf = torch.where(ws >= config.cut_out, torch.zeros_like(ws), ramp)
    return torch.where(torch.isnan(ws), ws, cf)


class WindPowerCF(_DerivedDiagnostic):
    """Hub-height wind speed and normalized wind power capacity factor.

    Computes ``ws100m`` (hub-height wind speed, named for the default 100 m hub)
    and ``cf`` (capacity factor in [0, 1]) with :func:`hub_height_wind_speed` and
    :func:`capacity_factor`. Models with 100 m winds use ``u100m``/``v100m``
    directly; ``use_10m=True`` instead reads ``u10m``/``v10m`` and applies the
    power-law fallback. The same functions can score truth data, so forecasts
    and observations share one definition.

    Parameters
    ----------
    config : PowerCurveConfig, optional
        Power curve and hub-height settings, by default PowerCurveConfig()
    use_10m : bool, optional
        Read 10 m winds and extrapolate them to hub height, by default False
    grid : str | GridDefinition, optional
        Spatial grid configured before coordinate planning, by default
        "latlon-0.25deg"

    Badges
    ------
    region:global product:wind product:energy
    provider:nvidia backend:pytorch
    """

    def __init__(
        self,
        config: PowerCurveConfig = PowerCurveConfig(),
        use_10m: bool = False,
        grid: str | GridDefinition = "latlon-0.25deg",
    ) -> None:
        super().__init__(grid)
        self.config = config
        self.use_10m = use_10m
        self.in_variables = ["u10m", "v10m"] if use_10m else ["u100m", "v100m"]
        self.out_variables = ["ws100m", "cf"]

    def _compute(self, x: torch.Tensor) -> torch.Tensor:
        ws = hub_height_wind_speed(
            x[..., 0, :, :], x[..., 1, :, :], self.config, self.use_10m
        )
        return torch.stack([ws, capacity_factor(ws, self.config)], dim=-3)
