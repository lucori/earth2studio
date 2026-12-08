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

"""Ablation: Gaussian IC perturbation (arm A) vs IC perturbation + SPPT (arm B).

Usage::

    python main.py smoke                 # 2 members, 2 steps, 1 date (CPU check)
    python main.py tune                  # amplitude sweeps on the tuning dates
    python main.py evaluate              # both arms with the tuned amplitudes

Every run writes ``outputs/<name>.nc`` (scores from EnergyRiskScorer). The
evaluation also writes ``outputs/case_<arm>.nc``: regional ws100m of the first
members and of ERA5 for the case-study date, used for the GIF and plume.
"""

import argparse
import json
import time as walltime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data import ARCO, NCAR_ERA5, DataArrayFile
from earth2studio.models.dx import WindPowerCF
from earth2studio.models.px import FCN, MemberChunked, StochasticRollout
from earth2studio.perturbation import Gaussian
from earth2studio.run.pipeline import Pipeline
from earth2studio.run.runner import PrognosticRunner
from earth2studio.run.scorers import EnergyRiskScorer, Region
from earth2studio.run.work import WorkItem, work_items

H6 = np.timedelta64(6, "h")
TUNING_TIMES = ["2020-01-05T00", "2020-01-12T00"]
# Six days apart: 5-day verification windows never share a valid time.
EVAL_TIMES = [
    "2020-02-06T00",  # storm Ciara (~9-10 Feb) at day 3-4
    "2020-02-12T00",  # storm Dennis (~15-16 Feb) at day 3-4
    "2020-02-18T00",
    "2020-02-24T00",
    "2020-03-01T00",
    "2020-03-07T00",
]
CASE_TIME = "2020-02-06T00"
# Ascending grids, searched until the tuning score worsens (see `sweep`).
IC_AMPS = (0.05, 0.1, 0.2, 0.4, 0.8)
SPPT_AMPS = (0.1, 0.25, 0.5, 1.0, 2.0)
TRUTH_VARIABLES = ["z500", "t2m", "u100m", "v100m"]
NONNEGATIVE = ("tcwv", "r500", "r850")
SEED = 2020


@dataclass
class Config:
    """One ensemble configuration."""

    name: str
    ic_amp: float
    sppt_amp: float = 0.0  # 0 disables SPPT (arm A)
    times: list[str] = field(default_factory=lambda: list(EVAL_TIMES))
    nensemble: int = 16
    nsteps: int = 20  # 5 days of 6 h steps
    case_time: str | None = None
    member_chunk: int = 4  # members per FCN forward pass (activation memory)


class CaseRecorder:
    """Scorer hook keeping regional ws100m of a few members for one case."""

    def __init__(self, time: str, nmembers: int = 4, region: Region = Region()) -> None:
        self.time = np.datetime64(time, "s")
        self.nmembers = nmembers
        self.region = region
        self.fields: list[xr.DataArray] = []

    def begin_item(self, item: WorkItem) -> None:
        """Nothing to prepare."""
        pass

    def update(self, item: WorkItem, stream: str, x: xr.DataArray) -> None:
        """Keep the case's ws100m region for the first members."""
        if stream != "energy" or np.datetime64(item.time, "s") != self.time:
            return
        x = x.isel(ensemble=slice(0, self.nmembers)).sel(variable=["ws100m"])
        self.fields.append(self.region.crop(x).squeeze(["time", "variable"], drop=True))

    def finish_item(self, item: WorkItem) -> None:
        """Nothing to release."""

    def result(self) -> xr.DataArray:
        """Recorded fields over (ensemble, lead_time, lat, lon)."""
        return xr.concat(self.fields, "lead_time")


class Scorers:
    """Fan the Scorer protocol out to several scorers."""

    def __init__(self, *scorers: Any) -> None:
        self.scorers = scorers

    def begin_item(self, item: WorkItem) -> None:
        """Start every scorer."""
        for s in self.scorers:
            s.begin_item(item)

    def update(self, item: WorkItem, stream: str, x: xr.DataArray) -> None:
        """Pass one output to every scorer."""
        for s in self.scorers:
            s.update(item, stream, x)

    def finish_item(self, item: WorkItem) -> None:
        """Finish every scorer."""
        for s in self.scorers:
            s.finish_item(item)


def gpu_memory() -> dict[str, int]:
    """GPU memory used by the run, whichever allocator torch is using.

    earth2studio switches torch to the RMM allocator when RAPIDS is installed,
    and RMM does not report torch's peak statistics. ``cudaMemGetInfo`` works
    with any allocator; RMM's pool keeps its high-water mark reserved, so device
    usage at the end of the run approximates the peak.
    """
    try:
        return {"peak_gpu_bytes": int(torch.cuda.max_memory_allocated())}
    except RuntimeError:
        free, total = torch.cuda.mem_get_info()
        return {"gpu_bytes_in_use_at_end": int(total - free)}


def build_truth_cache(times: list[str], nsteps: int, path: Path) -> DataArrayFile:
    """Fetch ARCO ERA5 over the region for every valid time once, as NetCDF."""
    valid = sorted(
        {np.datetime64(t, "s") + k * H6 for t in times for k in range(nsteps + 1)}
    )
    if path.exists():
        cached = xr.open_dataarray(path)
        have = set(cached["time"].values.astype("datetime64[s]"))
        cached.close()
        if set(valid) <= have:
            return DataArrayFile(str(path))
        valid = sorted(set(valid) | have)
    logger.info(f"Fetching {len(valid)} ERA5 valid times from ARCO for the region")
    region, source, parts = Region(), ARCO(), []
    for i in range(0, len(valid), 16):
        chunk = np.array(valid[i : i + 16])
        parts.append(region.crop(source(chunk, TRUTH_VARIABLES)))
    truth = xr.concat(parts, "time").rename("truth")
    path.parent.mkdir(parents=True, exist_ok=True)
    truth.to_netcdf(path)
    return DataArrayFile(str(path))


def run(cfg: Config, model: FCN, truth: DataArrayFile, out: Path) -> xr.Dataset:
    """Run one configuration through Pipeline and save its scores."""
    # Whole ensemble per work item (the scorer needs every member per lead),
    # but FCN's forward pass sees member_chunk members at a time.
    base = MemberChunked(model, cfg.member_chunk)
    prognostic = (
        StochasticRollout(base, amp=cfg.sppt_amp, nonnegative=NONNEGATIVE, seed=SEED)
        if cfg.sppt_amp > 0
        else base
    )
    # IC noise in units of each variable's climatological std (FCN's scaler).
    amplitude = cfg.ic_amp * model.scale.detach().cpu().reshape(-1, 1, 1)
    runner = PrognosticRunner(
        prognostic,
        NCAR_ERA5(),
        diagnostics={"energy": WindPowerCF(grid="latlon-0.25deg-south-pole-excluded")},
        perturbation=Gaussian(amplitude),
        seed=SEED,  # same seed in every arm: paired IC perturbations
    )
    times = [np.datetime64(t) for t in cfg.times]
    scorer = EnergyRiskScorer(
        truth,
        nensemble=cfg.nensemble,
        map_times=[cfg.case_time] if cfg.case_time else (),
    )
    recorder = CaseRecorder(cfg.case_time) if cfg.case_time else None
    hooks = Scorers(scorer, recorder) if recorder else scorer
    items = work_items(
        times, cfg.nsteps * H6, members=cfg.nensemble, member_batch=cfg.nensemble
    )
    start = walltime.time()
    Pipeline(runner, scorer=hooks).run(items)
    ds = scorer.results()
    ds.attrs.update(
        name=cfg.name,
        ic_amp=cfg.ic_amp,
        sppt_amp=cfg.sppt_amp,
        wall_seconds=walltime.time() - start,
    )
    if torch.cuda.is_available():
        ds.attrs.update(gpu_memory())
    out.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out / f"{cfg.name}.nc")
    if recorder is not None:
        recorder.result().rename("ws100m").to_netcdf(out / f"case_{cfg.name}.nc")
    logger.success(f"{cfg.name}: {ds.attrs['wall_seconds']:.0f} s")
    return ds


def tuning_score(path: Path, reference: Path) -> float:
    """CRPS averaged over dates and leads, relative to ``reference``, mean over variables.

    A fixed reference keeps scores comparable across sweeps and stops a diverging
    configuration from rescaling the others.
    """
    crps = xr.open_dataset(path)["crps"].mean(["time", "lead_time"])
    ref = xr.open_dataset(reference)["crps"].mean(["time", "lead_time"])
    return float((crps / ref).mean())


def sweep(
    configs: list[Config], model: FCN, truth: DataArrayFile, out: Path, reference: Path
) -> tuple[int, dict[str, float]]:
    """Run ascending amplitudes until the score worsens; return the best index.

    Assumes the score is unimodal in the amplitude, which saves the runs past the
    optimum (large SPPT amplitudes make FCN diverge).
    """
    scores: dict[str, float] = {}
    best = 0
    for i, cfg in enumerate(configs):
        path = out / f"{cfg.name}.nc"
        if path.exists():
            logger.info(f"{cfg.name}: reusing {path}")
        else:
            run(cfg, model, truth, out)
        scores[cfg.name] = tuning_score(path, reference)
        if scores[cfg.name] < scores[configs[best].name]:
            best = i
        elif i > best:
            break
    return best, scores


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["smoke", "tune", "evaluate"])
    parser.add_argument("--ic-amp", type=float, default=None)
    parser.add_argument("--sppt-amp", type=float, default=None)
    parser.add_argument("--nensemble", type=int, default=16)
    parser.add_argument("--member-chunk", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    model = FCN.load_model(FCN.load_default_package())
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "smoke":
        args.ic_amp = 0.1 if args.ic_amp is None else args.ic_amp
        args.sppt_amp = 1.0 if args.sppt_amp is None else args.sppt_amp
        truth = build_truth_cache([CASE_TIME], 2, args.out / "truth_smoke.nc")
        for name, sppt in (("smoke_A", 0.0), ("smoke_B", args.sppt_amp)):
            smoke = Config(name, args.ic_amp, sppt, [CASE_TIME], 2, 2, CASE_TIME)
            run(smoke, model, truth, args.out)
        return

    if args.mode == "tune":
        truth = build_truth_cache(TUNING_TIMES, 20, args.out / "truth_tune.nc")

        def tune_config(name: str, ic_amp: float, sppt_amp: float = 0.0) -> Config:
            return Config(
                name,
                ic_amp,
                sppt_amp,
                times=TUNING_TIMES,
                nensemble=args.nensemble,
                member_chunk=args.member_chunk,
            )

        reference = args.out / f"tune_A_ic{IC_AMPS[0]}.nc"
        configs_a = [tune_config(f"tune_A_ic{a}", a) for a in IC_AMPS]
        i, scores = sweep(configs_a, model, truth, args.out, reference)
        best_a = IC_AMPS[i]
        logger.info(f"Arm A relative CRPS {scores}; best ic_amp={best_a}")
        configs_b = [
            tune_config(f"tune_B_ic{best_a}_sppt{s}", best_a, s) for s in SPPT_AMPS
        ]
        i, scores = sweep(configs_b, model, truth, args.out, reference)
        best_s = SPPT_AMPS[i]
        logger.info(f"Arm B relative CRPS {scores}; best sppt_amp={best_s}")
        (args.out / "best.json").write_text(
            json.dumps({"ic_amp": best_a, "sppt_amp": best_s})
        )
        logger.success(
            f"Selected ic_amp={best_a}, sppt_amp={best_s} (outputs/best.json)"
        )
        return

    best = args.out / "best.json"
    if args.ic_amp is None or args.sppt_amp is None:
        if not best.exists():
            raise SystemExit("Run `tune` first or pass --ic-amp and --sppt-amp")
        chosen = json.loads(best.read_text())
        args.ic_amp = chosen["ic_amp"] if args.ic_amp is None else args.ic_amp
        args.sppt_amp = chosen["sppt_amp"] if args.sppt_amp is None else args.sppt_amp

    truth = build_truth_cache(EVAL_TIMES, 20, args.out / "truth_eval.nc")
    for name, sppt in (("A", 0.0), ("B", args.sppt_amp)):
        run(
            Config(
                name,
                args.ic_amp,
                sppt,
                nensemble=args.nensemble,
                member_chunk=args.member_chunk,
                case_time=CASE_TIME,
            ),
            model,
            truth,
            args.out,
        )


if __name__ == "__main__":
    main()
