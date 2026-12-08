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
    python main.py evaluate              # arms A and B at the scan-selected amplitudes

Every run writes ``outputs/<name>.nc`` (scores from EnergyRiskScorer). The
evaluation also writes ``outputs/case_<run name>.nc``: regional ws100m of the first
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
# Evaluation arms, chosen by the joint scan (`explore`): Gaussian-only at its
# best a, and SPPT at its best (a, alpha).
EVAL_IC_AMP_A = 0.4
EVAL_IC_AMP_B = 0.1
EVAL_SPPT_AMP = 0.5
# Ascending grids, searched until the tuning score worsens (see `sweep`).
IC_AMPS = (0.05, 0.1, 0.2, 0.4, 0.8)
SPPT_AMPS = (0.1, 0.25, 0.5, 1.0, 2.0)
TRUTH_VARIABLES = ["z500", "t2m", "u100m", "v100m"]
NONNEGATIVE = ("tcwv", "r500", "r850")
SEED = 2020
# Quick joint scan: log-spaced grids, few members, one date, full 5-day rollouts.
EXPLORE_IC_AMPS = (0.05, 0.15, 0.4)
EXPLORE_SPPT_AMPS = (0.0, 0.03, 0.1, 0.3)
# SPPT amplitude of t2m relative to other variables. Runs named without a
# "_t2m" suffix predate this sweep and used t2m_amp=0.3; full SPPT (1.0) scored
# best, so it is now the default.
EXPLORE_T2M_AMPS = (0.0, 0.1, 0.3, 1.0)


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
    t2m_amp: float = 1.0  # SPPT amplitude of t2m relative to other variables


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
        StochasticRollout(
            base,
            amp=cfg.sppt_amp,
            per_variable_amplitude={"t2m": cfg.t2m_amp},
            nonnegative=NONNEGATIVE,
            seed=SEED,
        )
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


def explore_table(
    paths: dict[tuple[float, float], Path], reference: tuple[float, float]
) -> str:
    """Relative CRPS per variable and 100 m wind SSR by lead for a joint scan."""
    ref = xr.open_dataset(paths[reference])["crps"].mean("time")
    rows = []
    for (a, s), path in sorted(paths.items()):
        ds = xr.open_dataset(path)
        crps = ds["crps"].mean("time")
        rel = (crps.mean("lead_time") / ref.mean("lead_time")).values
        late = (crps / ref).isel(lead_time=slice(12, None)).mean("lead_time").values
        m = int(ds.attrs["nensemble"])
        ssr = np.sqrt(
            (m + 1) / m * ds["spread2"].mean("time") / ds["mse"].mean("time")
        ).sel(variable="ws100m")
        rows.append(
            f"a={a:<5} alpha={s:<5} rel CRPS {rel.mean():.3f} "
            f"(z500/t2m/ws {rel[0]:.3f}/{rel[1]:.3f}/{rel[2]:.3f}) "
            f"days3-5 {late.mean():.3f} | ws SSR d1/d3/d5 "
            f"{float(ssr[4]):.2f}/{float(ssr[12]):.2f}/{float(ssr[20]):.2f}"
        )
    return "\n".join(rows)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "mode",
        choices=["smoke", "tune", "explore", "explore-t2m", "case", "evaluate"],
    )
    parser.add_argument("--explore-times", nargs="+", default=TUNING_TIMES[:1])
    parser.add_argument(
        "--explore-ic-amps", nargs="+", type=float, default=EXPLORE_IC_AMPS
    )
    parser.add_argument(
        "--explore-sppt-amps", nargs="+", type=float, default=EXPLORE_SPPT_AMPS
    )
    parser.add_argument("--ic-amp", type=float, default=None)
    parser.add_argument("--sppt-amp", type=float, default=None)
    parser.add_argument("--arms", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument("--ic-amp-a", type=float, default=EVAL_IC_AMP_A)
    parser.add_argument("--ic-amp-b", type=float, default=EVAL_IC_AMP_B)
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

    if args.mode == "explore":
        times = args.explore_times
        tag = "_".join(t[5:10] for t in times)
        truth = build_truth_cache(times, 20, args.out / f"truth_explore_{tag}.nc")
        # The default grid's (smallest IC amplitude, no SPPT) anchors every score,
        # so tables from extra grids compare with the main one.
        reference = (EXPLORE_IC_AMPS[0], 0.0)
        grid = [reference] + [
            (a, s) for a in args.explore_ic_amps for s in args.explore_sppt_amps
        ]
        paths = {}
        for a, s in dict.fromkeys(grid):
            suffix = f"_t2m{Config.t2m_amp}" if s > 0 else ""
            cfg = Config(
                f"explore_{tag}_m{args.nensemble}_ic{a}_sppt{s}{suffix}",
                a,
                s,
                times=times,
                nensemble=args.nensemble,
                member_chunk=args.member_chunk,
            )
            path = args.out / f"{cfg.name}.nc"
            if not path.exists():
                run(cfg, model, truth, args.out)
            paths[(a, s)] = path
            logger.info("scan so far\n" + explore_table(paths, reference))
        table = explore_table(paths, reference)
        grid_tag = (
            "-".join(map(str, args.explore_ic_amps))
            + "_"
            + "-".join(map(str, args.explore_sppt_amps))
        )
        (args.out / f"explore_{tag}_m{args.nensemble}_{grid_tag}.txt").write_text(table)
        logger.success("joint scan done\n" + table)
        return

    if args.mode == "case":
        # One cheap run of the case study that keeps member fields for figures.
        if args.ic_amp is None:
            raise SystemExit("case needs --ic-amp (and optionally --sppt-amp)")
        sppt = args.sppt_amp or 0.0
        truth = build_truth_cache(EVAL_TIMES, 20, args.out / "truth_eval.nc")
        cfg = Config(
            f"case_ic{args.ic_amp}_sppt{sppt}_m{args.nensemble}",
            args.ic_amp,
            sppt,
            times=[CASE_TIME],
            nensemble=args.nensemble,
            member_chunk=args.member_chunk,
            case_time=CASE_TIME,
        )
        run(cfg, model, truth, args.out)
        return

    if args.mode == "explore-t2m":
        # t2m SPPT amplitude at one (ic_amp, sppt_amp) of the joint scan.
        if args.ic_amp is None or args.sppt_amp is None:
            raise SystemExit("explore-t2m needs --ic-amp and --sppt-amp")
        times = args.explore_times
        tag = "_".join(t[5:10] for t in times)
        truth = build_truth_cache(times, 20, args.out / f"truth_explore_{tag}.nc")
        prefix = f"explore_{tag}_m{args.nensemble}_ic{args.ic_amp}"
        baseline = args.out / f"{prefix}_sppt0.0.nc"
        if not baseline.exists():
            run(
                Config(
                    baseline.stem,
                    args.ic_amp,
                    times=times,
                    nensemble=args.nensemble,
                    member_chunk=args.member_chunk,
                ),
                model,
                truth,
                args.out,
            )
        ref = xr.open_dataset(baseline)["crps"].mean("time")
        rows = []
        for t in EXPLORE_T2M_AMPS:
            name = f"{prefix}_sppt{args.sppt_amp}"
            legacy = args.out / f"{name}.nc"  # scan run from before the sweep
            name = f"{name}_t2m{t}"
            path = args.out / f"{name}.nc"
            if t == 0.3 and legacy.exists() and not path.exists():
                path = legacy
            if not path.exists():
                cfg = Config(
                    name,
                    args.ic_amp,
                    args.sppt_amp,
                    times=times,
                    nensemble=args.nensemble,
                    member_chunk=args.member_chunk,
                    t2m_amp=t,
                )
                run(cfg, model, truth, args.out)
            ds = xr.open_dataset(path)
            rel = (ds["crps"].mean("time") / ref).isel(lead_time=slice(1, None))
            m = int(ds.attrs["nensemble"])
            ssr = np.sqrt(
                (m + 1) / m * ds["spread2"].mean("time") / ds["mse"].mean("time")
            ).sel(variable="t2m")
            rows.append(
                f"t2m_amp={t:<4} t2m CRPS vs no SPPT, all leads "
                f"{float(rel.sel(variable='t2m').mean()):.3f}, days 3-5 "
                f"{float(rel.sel(variable='t2m').isel(lead_time=slice(11, None)).mean()):.3f}"
                f" | ws {float(rel.sel(variable='ws100m').mean()):.3f} | t2m SSR "
                f"d1/d3/d5 {float(ssr[4]):.2f}/{float(ssr[12]):.2f}/{float(ssr[20]):.2f}"
            )
            logger.info("t2m sweep so far\n" + "\n".join(rows))
        logger.success("t2m sweep done\n" + "\n".join(rows))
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

    # Arms from the joint (a, alpha) scan: each at its own best IC amplitude.
    arms = {
        "A": (args.ic_amp_a, 0.0),
        "B": (args.ic_amp_b, EVAL_SPPT_AMP if args.sppt_amp is None else args.sppt_amp),
    }
    truth = build_truth_cache(EVAL_TIMES, 20, args.out / "truth_eval.nc")
    for arm in args.arms:
        ic, sppt = arms[arm]
        run(
            Config(
                f"{arm}_ic{ic}_sppt{sppt}_m{args.nensemble}",
                ic,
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
