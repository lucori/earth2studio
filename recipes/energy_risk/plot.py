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

"""Figures, GIF and summary table for the A (IC only) vs B (IC + SPPT) ablation.

Usage::

    python plot.py --outputs outputs --a A --b B --truth outputs/truth_eval.nc
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from earth2studio.run.scorers import Region, portfolio_brier, spread_skill  # noqa: E402

# Validated categorical pair (dataviz reference palette, slots 1-2), plus inks.
COLOR = {"A": "#257de0", "B": "#f47230"}
STYLE = {"A": "--", "B": "-"}  # secondary encoding: identity is never color alone
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
# Member spread: a neutral single-hue ramp, distinct from the wind-speed blues.
SPREAD = LinearSegmentedColormap.from_list(
    "spread", ["#f2f2f2", "#c2c2c2", "#8f8f8f", "#5c5c5c", "#191919"]
)
LABEL = {"A": "A: Gaussian IC", "B": "B: Gaussian IC + SPPT"}
UNITS = {"z500": "m² s⁻²", "t2m": "K", "ws100m": "m s⁻¹"}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _days(ds: xr.Dataset) -> np.ndarray:
    """Lead times in days."""
    return ds["lead_time"].values / np.timedelta64(1, "D")


def _end_label(ax: Axes, x: np.ndarray, y: np.ndarray, arm: str) -> None:
    """Direct label at the end of a line."""
    ax.annotate(
        arm,
        (x[-1], y[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=8,
    )


def _legend(fig: Figure, caption: str) -> None:
    """Shared legend above the panels and a caption below."""
    handles = [
        plt.Line2D([], [], color=COLOR[a], ls=STYLE[a], label=LABEL[a]) for a in "AB"
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.0, -0.04, caption, color=INK2, fontsize=8, wrap=True, va="top")


def fig_crps(runs: dict[str, xr.Dataset], out: Path, caption: str) -> None:
    """Figure 1: CRPS against lead time per variable."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, var in zip(axes, runs["A"]["variable"].values):
        for arm, ds in runs.items():
            x, c = _days(ds), ds["crps"].sel(variable=var)
            for t in range(ds.sizes["time"]):  # per-date dots: dispersion over dates
                ax.plot(
                    x, c.isel(time=t), ".", ms=3, color=COLOR[arm], alpha=0.35, lw=0
                )
            mean = c.mean("time").values
            ax.plot(x, mean, STYLE[arm], color=COLOR[arm])
            _end_label(ax, x, mean, arm)
        ax.set_title(var, color=INK, loc="left")
        ax.set_xlabel("lead time (days)")
        ax.set_ylabel(f"CRPS ({UNITS[var]})")
    _legend(fig, caption)
    fig.savefig(out)
    plt.close(fig)


def fig_ssr(runs: dict[str, xr.Dataset], out: Path, caption: str) -> None:
    """Figure 2: spread/skill ratio against lead time per variable."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    ssr = {arm: spread_skill(ds) for arm, ds in runs.items()}
    for ax, var in zip(axes, runs["A"]["variable"].values):
        ax.axhline(1.0, color=AXIS, lw=1)
        for arm, ds in runs.items():
            x, y = _days(ds), ssr[arm].sel(variable=var).values
            ax.plot(x, y, STYLE[arm], color=COLOR[arm])
            _end_label(ax, x, y, arm)
        ax.set_title(var, color=INK, loc="left")
        ax.set_xlabel("lead time (days)")
    axes[0].set_ylabel("spread / skill")
    _legend(fig, caption)
    fig.savefig(out)
    plt.close(fig)


def fig_ramps(
    runs: dict[str, xr.Dataset], out: Path, caption: str
) -> dict[str, pd.DataFrame]:
    """Figure 3: per-cell ramp Brier score and portfolio Brier skill."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3))
    tables = {}
    for arm, ds in runs.items():
        x = _days(ds)
        b = ds["ramp_brier_cell"].isel(threshold=0)
        m, s = b.mean("time").values, b.std("time").values
        ax.plot(x, m, STYLE[arm], color=COLOR[arm])
        ax.fill_between(x, m - s, m + s, color=COLOR[arm], alpha=0.12, lw=0)
        _end_label(ax, x[~np.isnan(m)], m[~np.isnan(m)], arm)
        tables[arm] = portfolio_brier(ds)
    thr = float(runs["A"]["threshold"].values[0])
    ax.set_title(f"grid cells: Brier score, |ΔCF₆ₕ| ≥ {thr:.2f}", color=INK, loc="left")
    ax.set_xlabel("lead time (days)")
    ax.set_ylabel("Brier score (lower is better)")

    t = tables["A"]["threshold"].values
    width = 0.35
    for i, arm in enumerate("AB"):
        bss = tables[arm]["bss"].values
        bx.bar(
            np.arange(len(t)) + (i - 0.5) * (width + 0.02),
            bss,
            width,
            color=COLOR[arm],
            label=LABEL[arm],
            hatch="//" if arm == "A" else None,
            edgecolor="white",
            linewidth=0,
        )
    for j, n in enumerate(tables["A"]["observed_events"].values):
        bx.annotate(
            f"{n} events",
            (j, 0),
            xytext=(0, -24),
            textcoords="offset points",
            ha="center",
            color=INK2,
            fontsize=8,
        )
    bx.axhline(0.0, color=AXIS, lw=1)
    bx.set_xticks(np.arange(len(t)), [f"≥ {v:.1f}" for v in t])
    bx.set_title("portfolio: Brier skill vs sample climatology", color=INK, loc="left")
    bx.set_ylabel("BSS (higher is better)")
    bx.set_xlabel("|ΔCF₆ₕ| threshold (regional mean CF)")
    _legend(fig, caption)
    fig.savefig(out)
    plt.close(fig)
    return tables


def fig_case_map(runs: dict[str, xr.Dataset], out: Path, caption: str) -> None:
    """Figure 4: ramp exceedance probability maps for the case study."""
    obs = runs["A"]["obs_map"].isel(map_time=0, threshold=0)
    lead = int(obs.sum(["lat", "lon"]).fillna(0).argmax())  # most observed ramp cells
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (arm, ds) in zip(axes, runs.items()):
        p = ds["prob_map"].isel(map_time=0, threshold=0, lead_time=lead)
        im = ax.pcolormesh(p["lon"], p["lat"], p, cmap=BLUES, vmin=0, vmax=1)
        ax.contour(
            obs["lon"],
            obs["lat"],
            obs.isel(lead_time=lead),
            levels=[0.5],
            colors=INK,
            linewidths=1.2,
        )
        ax.set_title(f"{LABEL[arm]}", color=INK, loc="left")
        ax.set_xlabel("longitude (°E)")
    axes[0].set_ylabel("latitude (°N)")
    d = runs["A"]["lead_time"].values[lead] / np.timedelta64(1, "h")
    fig.colorbar(im, ax=axes, label=f"P(|ΔCF₆ₕ| ≥ 0.3), lead {d:.0f} h", shrink=0.9)
    fig.text(
        0.0,
        -0.06,
        caption + " Black contour: ERA5 ramp cells.",
        color=INK2,
        fontsize=8,
        wrap=True,
        va="top",
    )
    fig.savefig(out)
    plt.close(fig)


def fig_plume(
    runs: dict[str, xr.Dataset], out: Path, caption: str, case_time: np.datetime64
) -> None:
    """Figure 5: portfolio capacity factor per member for the case study."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, (arm, ds) in zip(axes, runs.items()):
        c = ds.sel(time=case_time)
        x = _days(ds)
        for m in c["ensemble"].values:
            ax.plot(
                x,
                c["portfolio_cf"].sel(ensemble=m),
                "-",
                color=COLOR[arm],
                lw=1,
                alpha=0.55,
            )
        ax.plot(x, c["portfolio_cf_obs"], "-", color=INK, lw=2)
        ax.annotate(
            "ERA5",
            (x[-1], float(c["portfolio_cf_obs"][-1])),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=8,
        )
        ax.set_title(
            f"{LABEL[arm]} ({c.sizes['ensemble']} members)", color=INK, loc="left"
        )
        ax.set_xlabel("lead time (days)")
    axes[0].set_ylabel("regional mean capacity factor")
    fig.text(0.0, -0.04, caption, color=INK2, fontsize=8, wrap=True, va="top")
    fig.savefig(out)
    plt.close(fig)


def gif_case(
    cases: dict[str, xr.DataArray], truth: xr.DataArray, case_time: str, out: Path
) -> None:
    """Animated ws100m maps: ERA5 and members of A (top) and B (bottom)."""
    a, b = cases["A"], cases["B"]
    n = a.sizes["ensemble"]
    t0 = np.datetime64(case_time, "s")
    region = Region()

    def era5(lead: np.timedelta64) -> xr.DataArray:
        u = truth.sel(time=t0 + lead, variable="u100m")
        v = truth.sel(time=t0 + lead, variable="v100m")
        return region.crop(np.sqrt(u**2 + v**2))

    fig, axes = plt.subplots(
        2, n + 1, figsize=(2.1 * (n + 1), 4.4), sharex=True, sharey=True
    )
    lon, lat = a["lon"].values, a["lat"].values
    meshes = []
    for r, (arm, c) in enumerate((("A", a), ("B", b))):
        ims = [
            axes[r, 0].pcolormesh(
                lon, lat, era5(c["lead_time"].values[0]), cmap=BLUES, vmin=0, vmax=25
            )
        ]
        axes[r, 0].set_title("ERA5", color=INK, fontsize=8, loc="left")
        for m in range(n):
            ims.append(
                axes[r, m + 1].pcolormesh(
                    lon,
                    lat,
                    c.isel(ensemble=m, lead_time=0),
                    cmap=BLUES,
                    vmin=0,
                    vmax=25,
                )
            )
            axes[r, m + 1].set_title(
                f"{arm} member {m}", color=INK, fontsize=8, loc="left"
            )
        meshes.append(ims)
    for ax in axes.flat:
        ax.grid(False)
        ax.tick_params(labelsize=6)
    fig.subplots_adjust(top=0.82, right=0.86)
    cax = fig.add_axes([0.88, 0.15, 0.015, 0.62])
    fig.colorbar(meshes[0][0], cax=cax, label="100 m wind speed (m s⁻¹)")
    title = fig.suptitle("", color=INK, x=0.45, y=0.98)

    def frame(i: int) -> list:
        lead = a["lead_time"].values[i]
        title.set_text(
            f"Init {case_time}Z, lead {lead / np.timedelta64(1, 'h'):.0f} h\n"
            "top: A (Gaussian IC) | bottom: B (Gaussian IC + SPPT)"
        )
        for r, c in enumerate((a, b)):
            meshes[r][0].set_array(era5(lead).values.ravel())
            for m in range(n):
                meshes[r][m + 1].set_array(
                    c.isel(ensemble=m, lead_time=i).values.ravel()
                )
        return [title]

    anim = FuncAnimation(fig, frame, frames=a.sizes["lead_time"])
    anim.save(out, writer=PillowWriter(fps=3))
    plt.close(fig)


def collapse_figures(
    case: xr.DataArray, truth: xr.DataArray, case_time: str, out_dir: Path
) -> None:
    """Static panel and GIF of member fields, ERA5 and member spread for one run."""
    t0 = np.datetime64(case_time, "s")
    region = Region()
    leads = case["lead_time"].values
    lon, lat = case["lon"].values, case["lat"].values
    n = min(3, case.sizes["ensemble"])

    def era5(lead: np.timedelta64) -> xr.DataArray:
        u = truth.sel(time=t0 + lead, variable="u100m")
        v = truth.sel(time=t0 + lead, variable="v100m")
        return region.crop(np.sqrt(u**2 + v**2))

    def stats(i: int) -> tuple[xr.DataArray, float, float]:
        members = case.isel(lead_time=i)
        spread = members.std("ensemble", ddof=1)
        error = np.abs(members.mean("ensemble").values - era5(leads[i]).values)
        return spread, float(spread.mean()), float(error.mean())

    rows = ["ERA5"] + [f"member {m}" for m in range(n)] + ["member spread"]

    def draw(axes: np.ndarray, i: int, label_rows: bool) -> list:
        spread, s_mean, e_mean = stats(i)
        fields = [era5(leads[i])] + [
            case.isel(ensemble=m, lead_time=i) for m in range(n)
        ]
        meshes = []
        for r, ax in enumerate(axes):
            ax.clear()
            ax.grid(False)
            ax.tick_params(labelsize=6)
            if r < len(fields):
                meshes.append(
                    ax.pcolormesh(lon, lat, fields[r], cmap=BLUES, vmin=0, vmax=25)
                )
            else:
                meshes.append(
                    ax.pcolormesh(lon, lat, spread, cmap=SPREAD, vmin=0, vmax=4)
                )
                ax.set_xlabel(
                    f"spread {s_mean:.1f}, error {e_mean:.1f} m s⁻¹",
                    color=INK2,
                    fontsize=7,
                )
            if label_rows:
                ax.set_ylabel(rows[r], color=INK, fontsize=8)
        return meshes

    # Static panel: rows are ERA5, members and spread; columns are lead times.
    picks = [0, 4, 12, 20]
    fig, grid = plt.subplots(
        n + 2, len(picks), figsize=(2.2 * len(picks), 1.6 * (n + 2)), sharex=True
    )
    for c, i in enumerate(picks):
        meshes = draw(grid[:, c], i, label_rows=c == 0)
        hours = leads[i] / np.timedelta64(1, "h")
        grid[0, c].set_title(f"lead {hours:.0f} h", color=INK, fontsize=8)
    fig.subplots_adjust(right=0.85, hspace=0.35)
    cax = fig.add_axes([0.87, 0.35, 0.015, 0.5])
    fig.colorbar(meshes[0], cax=cax, label="100 m wind speed (m s⁻¹)")
    sax = fig.add_axes([0.87, 0.11, 0.015, 0.14])
    fig.colorbar(meshes[-1], cax=sax, label="spread (m s⁻¹)")
    fig.savefig(out_dir / "collapse.png")
    plt.close(fig)

    # Animation: one row, one frame per 6 h lead.
    fig, axes = plt.subplots(1, n + 2, figsize=(2.1 * (n + 2), 2.6), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.2, right=0.9)
    title = fig.suptitle("", color=INK, y=0.98)

    def frame(i: int) -> list:
        draw(axes, i, label_rows=False)
        for ax, name in zip(axes, rows):
            ax.set_title(name, color=INK, fontsize=8, loc="left")
        hours = leads[i] / np.timedelta64(1, "h")
        title.set_text(
            f"Gaussian IC perturbation only, init {case_time}Z, lead {hours:.0f} h"
        )
        return [title]

    anim = FuncAnimation(fig, frame, frames=len(leads))
    anim.save(out_dir / "collapse.gif", writer=PillowWriter(fps=3))
    plt.close(fig)


def summary(
    runs: dict[str, xr.Dataset], tables: dict[str, pd.DataFrame], out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Markdown tables of skill at days 1, 3, 5 and of portfolio ramp scores."""
    rows = []
    for arm, ds in runs.items():
        ssr = spread_skill(ds)
        for day in (1, 3, 5):
            lead = np.timedelta64(day, "D")
            if lead not in ds["lead_time"].values:
                continue
            for var in ds["variable"].values:
                c = ds["crps"].sel(lead_time=lead, variable=var)
                rows.append(
                    dict(
                        arm=arm,
                        day=day,
                        variable=var,
                        crps_mean=float(c.mean()),
                        crps_sd=float(c.std()),
                        ssr=float(ssr.sel(lead_time=lead, variable=var)),
                    )
                )
    skill = pd.DataFrame(rows)
    ramps = pd.concat({**tables}, names=["arm"]).reset_index(0)
    with open(out, "w") as f:
        f.write("## Bulk skill (mean ± SD over initial times)\n\n")
        f.write(skill.round(4).to_markdown(index=False))
        f.write("\n\n## Portfolio ramp Brier score\n\n")
        f.write(ramps.round(4).to_markdown(index=False))
        f.write("\n")
    return skill, ramps


def main() -> None:
    """Render every figure, the GIF and the summary tables."""
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--a", default="A_ic0.4_sppt0.0_m16", help="arm A run name")
    p.add_argument("--b", default="B_ic0.1_sppt0.5_m16", help="arm B run name")
    p.add_argument("--truth", type=Path, default=Path("outputs/truth_eval.nc"))
    p.add_argument("--case-time", default="2020-02-06T00")
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument(
        "--collapse", type=Path, default=None, help="case_*.nc: collapse figures only"
    )
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    if args.collapse is not None:
        collapse_figures(
            xr.open_dataarray(args.collapse),
            xr.open_dataarray(args.truth),
            args.case_time,
            args.figures,
        )
        return

    runs = {
        "A": xr.open_dataset(args.outputs / f"{args.a}.nc"),
        "B": xr.open_dataset(args.outputs / f"{args.b}.nc"),
    }
    ds, b = runs["A"], runs["B"]
    setup = (
        f"FCN, {ds.attrs['nensemble']} members, {ds.sizes['time']} initial times, "
        f"region 45–58°N, 5°W–15°E, ERA5 truth; A: IC {ds.attrs['ic_amp']} σ; "
        f"B: IC {b.attrs['ic_amp']} σ + SPPT α = {b.attrs['sppt_amp']}."
    )
    fig_crps(
        runs,
        args.figures / "fig1_crps.png",
        f"Fair CRPS, area-weighted. Line: mean over initial times; dots: each "
        f"initial time. {setup}",
    )
    fig_ssr(
        runs,
        args.figures / "fig2_ssr.png",
        f"Spread/skill ratio, pooled over initial times; 1 is calibrated. {setup}",
    )
    tables = fig_ramps(
        runs,
        args.figures / "fig3_ramps.png",
        f"Left: mean ± SD over initial times. Right: portfolio = "
        f"equal-weighted regional mean CF. {setup}",
    )
    case_time = np.datetime64(args.case_time, "s")
    if "prob_map" in ds:
        fig_case_map(
            runs,
            args.figures / "fig4_case_map.png",
            f"Ramp exceedance probability, init {args.case_time}. {setup}",
        )
    fig_plume(
        runs,
        args.figures / "fig5_plume.png",
        f"Regional mean CF per member, init {args.case_time}. {setup}",
        case_time,
    )
    case_a, case_b = (
        args.outputs / f"case_{args.a}.nc",
        args.outputs / f"case_{args.b}.nc",
    )
    if case_a.exists() and args.truth.exists():
        truth = xr.open_dataarray(args.truth)
        cases = {"A": xr.open_dataarray(case_a), "B": xr.open_dataarray(case_b)}
        gif_case(cases, truth, args.case_time, args.figures / "case_ws100m.gif")
    skill, ramps = summary(runs, tables, args.figures / "summary.md")
    print(skill.round(3).to_string(index=False))
    print(ramps.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
