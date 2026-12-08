#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Generate qualitative spatial maps, plume plots, and an animated GIF comparing
Deterministic FCN vs. M1-M4 ensembles on Storm Ciaran (2023-11-01 00 UTC)
over the Swiss-Alpine domain against real ARCO-ERA5 truth.

Outputs:
  - deliverables/figures/fig5_qualitative_ensemble_maps.png (300 DPI static)
  - deliverables/figures/fig6_ensemble_evolution.gif (0h -> 36h animated)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from earth2studio.data import ARCO_ERA5
from earth2studio.models.dx.energy import DerivedWindPower
from earth2studio.models.px import FCN
from earth2studio.utils import coord_array
from earth2studio.utils.cupy import from_torch
from experiments.run_ablation import (
    ALP_LAT_NORTH,
    ALP_LAT_SOUTH,
    ALP_LON_EAST,
    ALP_LON_WEST,
    CH_LAT_NORTH,
    CH_LAT_SOUTH,
    CH_LON_EAST,
    CH_LON_WEST,
    EVAL_VARIABLES,
    build_perturbation_and_model,
    crop_box,
    fetch_fcn_ic,
    fetch_truth_sequence,
    select_device,
)

METHODS = [
    ("Det", "Deterministic (FCN)", "#4D4D4D"),
    ("M1_Gaussian", "M1: Gaussian IC", "#E69F00"),
    ("M2_MultiScale", "M2: Multi-Scale IC", "#56B4E9"),
    ("M3_BredVector", "M3: Bred Vector IC", "#009E73"),
    ("M4_BV_Stochastic", "M4: BV + Stochastic", "#0072B2"),
]

# Short problem/solution captions per method
METHOD_TAGLINES = {
    "Det": "No uncertainty",
    "M1_Gaussian": "Noisy IC, collapsed spread",
    "M2_MultiScale": "Smooth, flow-agnostic",
    "M3_BredVector": "Flow-aligned, under-dispersed",
    "M4_BV_Stochastic": "Flow-aligned + sharp spread",
}


def _wind_power_np(ws: np.ndarray) -> np.ndarray:
    """IEC Class-II/III normalized wind power curve matching DerivedWindPower."""
    w = np.asarray(ws, dtype=np.float32)
    wp = np.zeros_like(w)
    ramp = (w >= 3.0) & (w < 12.0)
    wp[ramp] = (w[ramp] ** 3 - 27.0) / (12.0**3 - 27.0)
    rated = (w >= 12.0) & (w <= 23.0)
    wp[rated] = 1.0
    taper = (w > 23.0) & (w < 25.0)
    wp[taper] = (25.0 - w[taper]) / 2.0
    return wp


@torch.inference_mode()
def generate_or_load_rollouts(
    results_path: Path,
    cache_dir: Path,
    rollout_cache_path: Path,
    init_time: datetime,
    n_ensemble: int,
    batch_size: int,
    nsteps: int,
    device: torch.device,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Run (or load cached) FCN rollouts for Det and M1-M4 over Swiss-Alpine tile."""
    if rollout_cache_path.exists() and not force_rerun:
        print(f"[INFO] Loading cached qualitative rollouts from {rollout_cache_path}")
        raw = np.load(rollout_cache_path, allow_pickle=False)
        return {k: raw[k] for k in raw.files}

    payload = json.loads(results_path.read_text())
    winners = payload["winners"]

    arco = ARCO_ERA5(cache=True, verbose=False)
    print(f"[INFO] Fetching/loading ARCO-ERA5 truth for {init_time:%Y-%m-%d %H}Z...")
    _, alp_truth = fetch_truth_sequence(arco, init_time, nsteps, cache_dir)

    print("[INFO] Loading pretrained FCN (nvidia/fourcastnet1)...")
    t0 = time.perf_counter()
    base_model = FCN.load_model(FCN.load_default_package()).to(device)
    base_model.eval()
    var_scale = base_model.scale.detach().cpu().float().reshape(-1)
    print(f"[INFO] FCN loaded in {time.perf_counter() - t0:.1f}s")

    x0_base = fetch_fcn_ic(arco, init_time, cache_dir, device)
    leads = np.array([6 * k for k in range(nsteps + 1)], dtype=np.int32)

    # Extract Alpine lat/lon & truth ws100m, t2m
    sample = alp_truth[0]
    lat = np.asarray(sample.coords["lat"].values, dtype=np.float32)
    lon = np.asarray(sample.coords["lon"].values, dtype=np.float32)
    u_idx = EVAL_VARIABLES.index("u100m")
    v_idx = EVAL_VARIABLES.index("v100m")
    t_idx = EVAL_VARIABLES.index("t2m")

    truth_ws = np.zeros((len(leads), len(lat), len(lon)), dtype=np.float32)
    truth_t2m = np.zeros((len(leads), len(lat), len(lon)), dtype=np.float32)
    for k, h in enumerate(leads):
        arr = np.asarray(alp_truth[int(h)].values, dtype=np.float32)[0, 0]
        truth_ws[k] = np.hypot(arr[u_idx], arr[v_idx])
        truth_t2m[k] = arr[t_idx]

    out: dict[str, Any] = {
        "leads": leads,
        "lat": lat,
        "lon": lon,
        "truth_ws": truth_ws,
        "truth_t2m": truth_t2m,
    }

    for m_idx, (method, _, _) in enumerate(METHODS):
        t_m = time.perf_counter()
        params = {} if method == "Det" else winners[method]
        m_actual = 1 if method == "Det" else n_ensemble
        b_actual = min(m_actual, batch_size)

        ws_all = np.zeros((m_actual, len(leads), len(lat), len(lon)), dtype=np.float32)
        t2m_all = np.zeros((m_actual, len(leads), len(lat), len(lon)), dtype=np.float32)

        for b_start in range(0, m_actual, b_actual):
            mb = min(b_actual, m_actual - b_start)
            member_ids = np.arange(b_start, b_start + mb)
            seed = 7000 + 1009 * m_idx + 131 * b_start
            pert, model = build_perturbation_and_model(
                method, params, base_model, var_scale, seed
            )

            x0_t, _ = x0_base.e2s.to_torch()
            x_mb_t = x0_t.unsqueeze(0).expand(mb, -1, -1, -1, -1, -1).clone()
            mb_sig = coord_array(
                ("ensemble", "time", "lead_time", "variable", "lat", "lon"),
                {
                    "ensemble": member_ids,
                    "time": x0_base.coords["time"].values,
                    "lead_time": x0_base.coords["lead_time"].values,
                    "variable": x0_base.coords["variable"].values,
                },
                grid="latlon-0.25deg-south-pole-excluded",
            )
            x_ic = from_torch(x_mb_t, mb_sig)
            if pert is not None:
                x_ic = pert(x_ic)

            def _record(step_k: int, da: Any) -> None:
                sel = crop_box(
                    da.sel(variable=EVAL_VARIABLES).e2s.as_numpy(),
                    ALP_LAT_NORTH,
                    ALP_LAT_SOUTH,
                    ALP_LON_WEST,
                    ALP_LON_EAST,
                )
                arr = np.asarray(sel.values, dtype=np.float32)[:, 0, 0]  # (mb, V, H, W)
                ws_all[b_start : b_start + mb, step_k] = np.hypot(
                    arr[:, u_idx], arr[:, v_idx]
                )
                t2m_all[b_start : b_start + mb, step_k] = arr[:, t_idx]

            _record(0, x_ic)
            iterator = model.create_iterator(x_ic)
            try:
                for step_k in range(1, nsteps + 1):
                    y_step = next(iterator)
                    _record(step_k, y_step)
            finally:
                iterator.close()

        out[f"{method}_ws"] = ws_all
        out[f"{method}_t2m"] = t2m_all
        print(
            f"  [QUAL] {method:18s} (M={m_actual}, {nsteps * 6}h) done in "
            f"{time.perf_counter() - t_m:.1f}s"
        )

    rollout_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rollout_cache_path, **out)
    print(f"[INFO] Saved qualitative rollouts to {rollout_cache_path}")
    return out


def _ch_mask(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_m = (lat <= CH_LAT_NORTH + 1e-6) & (lat >= CH_LAT_SOUTH - 1e-6)
    lon_m = (lon >= CH_LON_WEST - 1e-6) & (lon <= CH_LON_EAST + 1e-6)
    return lat_m, lon_m


def _add_ch_box(ax: plt.Axes, edge_color: str = "white") -> None:
    rect = patches.Rectangle(
        (CH_LON_WEST, CH_LAT_SOUTH),
        CH_LON_EAST - CH_LON_WEST,
        CH_LAT_NORTH - CH_LAT_SOUTH,
        linewidth=1.35,
        edgecolor=edge_color,
        facecolor="none",
        linestyle="--",
        zorder=5,
    )
    ax.add_patch(rect)


def _render_frame(
    data: dict[str, Any],
    step_k: int,
    init_time: datetime,
    ws_vmax: float,
    sp_vmax: float,
    dpi: int = 300,
    is_gif_frame: bool = False,
) -> plt.Figure:
    """Render one complete 3-row qualitative comparison figure at lead step `step_k`."""
    leads = data["leads"]
    lat = data["lat"]
    lon = data["lon"]
    lead_h = int(leads[step_k])
    valid_time = init_time + timedelta(hours=lead_h)
    extent = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    lat_m, lon_m = _ch_mask(lat, lon)
    cos_w = np.cos(np.deg2rad(lat[lat_m]))[:, None]
    cos_w = cos_w / np.mean(cos_w)

    truth_ws = data["truth_ws"]  # (T, H, W)
    truth_wp = _wind_power_np(truth_ws)
    det_ws = data["Det_ws"][0]  # (T, H, W)
    det_err = np.abs(det_ws[step_k] - truth_ws[step_k])
    ch_det_rmse = float(
        np.sqrt(np.mean(cos_w * (det_ws[step_k][np.ix_(lat_m, lon_m)] - truth_ws[step_k][np.ix_(lat_m, lon_m)]) ** 2))
    )

    fig = plt.figure(figsize=(16.5, 9.2), dpi=dpi, facecolor="white")
    outer = gridspec.GridSpec(
        3,
        1,
        height_ratios=[1.05, 1.05, 0.92],
        hspace=0.34,
        left=0.045,
        right=0.925,
        top=0.895,
        bottom=0.065,
    )

    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.10)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1], wspace=0.10)
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[2], wspace=0.18)

    # Row 1: Member-0 100 m wind speed maps (Truth | Det | M1..M4)
    r1_fields = [("ARCO-ERA5 Truth", "Verification target", truth_ws[step_k], "#111111")]
    for m_key, m_label, m_color in METHODS:
        r1_fields.append(
            (m_label, METHOD_TAGLINES[m_key], data[f"{m_key}_ws"][0, step_k], m_color)
        )

    im_ws = None
    for idx, (title, subtitle, field, accent) in enumerate(r1_fields):
        ax = fig.add_subplot(gs_r1[0, idx])
        ax_r1_last = ax
        im_ws = ax.imshow(
            field,
            origin="upper",
            extent=extent,
            cmap="YlGnBu",
            vmin=0.0,
            vmax=ws_vmax,
            aspect="auto",
            interpolation="bilinear",
        )
        _add_ch_box(ax, edge_color="#FFFFFF")
        ax.set_title(f"{title}\n({subtitle})", fontsize=8.8, fontweight="bold", color=accent, pad=4)
        ax.set_xticks([5, 8, 11])
        ax.set_xticklabels(["5°E", "8°E", "11°E"], fontsize=7.5)
        if idx == 0:
            ax.set_ylabel("Row 1: Member-0 ws100m\nLatitude (°N)", fontsize=8.5, fontweight="bold")
            ax.set_yticks([45, 47, 49])
            ax.set_yticklabels(["45°N", "47°N", "49°N"], fontsize=7.5)
        else:
            ax.set_yticks([45, 47, 49])
            ax.set_yticklabels([])
        ch_mean = float(np.mean(cos_w * field[np.ix_(lat_m, lon_m)]))
        ax.text(
            0.03,
            0.05,
            f"CH mean: {ch_mean:.1f} m/s",
            transform=ax.transAxes,
            fontsize=7.3,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, lw=0),
        )

    pos1 = ax_r1_last.get_position()
    cax1 = fig.add_axes([0.935, pos1.y0, 0.012, pos1.height])
    cb1 = fig.colorbar(im_ws, cax=cax1)
    cb1.set_label(r"100 m Wind Speed ($\mathrm{m\,s^{-1}}$)", fontsize=8.5)
    cb1.ax.tick_params(labelsize=7.8)

    # Row 2: |Det - Truth| error (col 0) vs Ensemble Spread sigma(ws100m) (Det, M1..M4)
    im_sp = None
    for idx in range(6):
        ax = fig.add_subplot(gs_r2[0, idx])
        ax_r2_last = ax
        if idx == 0:
            field = det_err
            title = "|Det − Truth| Error"
            badge = f"CH RMSE: {ch_det_rmse:.2f} m/s"
            accent = "#B83A2D"
        else:
            m_key, m_label, accent = METHODS[idx - 1]
            ens = data[f"{m_key}_ws"][:, step_k]  # (M, H, W)
            m_size = ens.shape[0]
            if m_size == 1:
                field = np.zeros_like(det_err)
                title = "Det Spread (= 0)"
                badge = "Spread: 0.00 | SSR: N/A"
            else:
                field = np.std(ens, axis=0, ddof=1)
                ch_var = float(np.mean(cos_w * np.var(ens[:, lat_m, :][:, :, lon_m], axis=0, ddof=1)))
                ch_mse = float(
                    np.mean(
                        cos_w
                        * (
                            np.mean(ens[:, lat_m, :][:, :, lon_m], axis=0)
                            - truth_ws[step_k][np.ix_(lat_m, lon_m)]
                        )
                        ** 2
                    )
                )
                ch_sp = float(np.sqrt(max(ch_var, 0.0)))
                ssr = float(np.sqrt(((m_size + 1.0) / m_size) * ch_var / max(ch_mse, 1e-8))) if lead_h > 0 else float("nan")
                title = f"{m_label.split(':')[0]} Spread σ(ws100m)"
                badge = (
                    f"CH σ: {ch_sp:.2f} m/s"
                    if lead_h == 0
                    else f"CH σ: {ch_sp:.2f} | SSR: {ssr:.2f}"
                )

        im_sp = ax.imshow(
            field,
            origin="upper",
            extent=extent,
            cmap="inferno",
            vmin=0.0,
            vmax=sp_vmax,
            aspect="auto",
            interpolation="bilinear",
        )
        _add_ch_box(ax, edge_color="#00E5FF")
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=accent, pad=4)
        ax.set_xticks([5, 8, 11])
        ax.set_xticklabels(["5°E", "8°E", "11°E"], fontsize=7.5)
        if idx == 0:
            ax.set_ylabel("Row 2: Error vs Spread\nLatitude (°N)", fontsize=8.5, fontweight="bold")
            ax.set_yticks([45, 47, 49])
            ax.set_yticklabels(["45°N", "47°N", "49°N"], fontsize=7.5)
        else:
            ax.set_yticks([45, 47, 49])
            ax.set_yticklabels([])

        if idx == 1:
            ax.text(
                0.5,
                0.52,
                "Deterministic\nSpread = 0\n(blind to error)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.2,
                color="#DDDDDD",
                fontweight="bold",
            )
        ax.text(
            0.03,
            0.05,
            badge,
            transform=ax.transAxes,
            fontsize=7.3,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.62, lw=0),
        )

    pos2 = ax_r2_last.get_position()
    cax2 = fig.add_axes([0.935, pos2.y0, 0.012, pos2.height])
    cb2 = fig.colorbar(im_sp, cax=cax2)
    cb2.set_label(r"Error / Spread ($\mathrm{m\,s^{-1}}$)", fontsize=8.5)
    cb2.ax.tick_params(labelsize=7.8)

    # Row 3: Switzerland-mean Wind Power Capacity Factor (wp100m) Plumes (0h..36h)
    ch_truth_wp = np.array(
        [float(np.mean(cos_w * truth_wp[k][np.ix_(lat_m, lon_m)])) for k in range(len(leads))]
    )
    wp_ymax = min(1.0, max(0.32, float(np.max(ch_truth_wp)) * 1.65))

    for idx, (m_key, m_label, m_color) in enumerate(METHODS):
        ax = fig.add_subplot(gs_r3[0, idx])
        ens_ws = data[f"{m_key}_ws"]  # (M, T, H, W)
        ens_wp = _wind_power_np(ens_ws)
        m_size = ens_wp.shape[0]
        # Cosine-weighted Switzerland mean per member and lead: (M, T)
        ch_members = np.array(
            [
                [float(np.mean(cos_w * ens_wp[m, k][np.ix_(lat_m, lon_m)])) for k in range(len(leads))]
                for m in range(m_size)
            ]
        )

        # In GIF mode reveal up to step_k (still showing full x-axis); in static mode show full curve + marker
        k_end = step_k + 1 if is_gif_frame else len(leads)
        x_vis = leads[:k_end]
        if m_size > 1:
            ax.fill_between(
                x_vis,
                ch_members[:, :k_end].min(axis=0),
                ch_members[:, :k_end].max(axis=0),
                color=m_color,
                alpha=0.16,
                label="Min–Max Envelope",
            )
            for m in range(m_size):
                ax.plot(
                    x_vis,
                    ch_members[m, :k_end],
                    color=m_color,
                    alpha=0.42,
                    lw=1.0,
                )
        ens_mean = ch_members[:, :k_end].mean(axis=0)
        ax.plot(
            x_vis,
            ens_mean,
            color=m_color,
            lw=2.2,
            label="Ensemble Mean" if m_size > 1 else "Deterministic",
        )
        ax.plot(
            leads[:k_end],
            ch_truth_wp[:k_end],
            color="#111111",
            ls="--",
            marker="o",
            ms=3.6,
            lw=1.8,
            label="ARCO-ERA5 Truth",
            zorder=6,
        )
        # Current lead time cursor
        ax.axvline(lead_h, color="#B83A2D", ls=":", lw=1.3, alpha=0.85)
        ax.set_xlim(0, int(leads[-1]))
        ax.set_ylim(0.0, wp_ymax)
        ax.set_xticks(leads)
        ax.set_xlabel("Lead Time (h)", fontsize=8.0)
        ax.set_title(f"{m_label}", fontsize=8.7, fontweight="bold", color=m_color, pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, ls="--", alpha=0.25)
        ax.tick_params(labelsize=7.5)
        if idx == 0:
            ax.set_ylabel("Row 3: CH Wind Power\nCapacity Factor (0–1)", fontsize=8.5, fontweight="bold")
        if idx == 4:
            ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.85)

    m_actual = data["M4_BV_Stochastic_ws"].shape[0]
    fig.suptitle(
        f"Qualitative Ensemble Evolution — Pretrained Global FCN (M={m_actual}, MPS) · "
        f"Storm Ciarán Onset (Init {init_time:%Y-%m-%d %H}Z → Valid {valid_time:%Y-%m-%d %H}Z, +{lead_h:02d}h)\n"
        f"Dashed Box: Switzerland EPT-2 Domain (45.75°–47.75°N, 5.75°–10.50°E) vs. ARCO-ERA5 Truth",
        fontsize=10.8,
        fontweight="bold",
        y=0.972,
        color="#14284B",
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        default="deliverables/results/fcn_smoke_results.json",
        help="Path to FCN results JSON containing calibrated winners.",
    )
    parser.add_argument(
        "--cache-dir",
        default=".cache/ablation_data",
        help="Directory holding cached ARCO-ERA5 truth and FCN ICs.",
    )
    parser.add_argument(
        "--out-dir",
        default="deliverables/figures",
        help="Output directory for PNG and GIF.",
    )
    parser.add_argument("--device", default="mps", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--n-ensemble", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--nsteps", type=int, default=6)
    parser.add_argument("--static-lead-hour", type=int, default=24)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()

    init_time = datetime(2023, 11, 1, 0)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_cache = cache_dir / f"qualitative_fcn_{init_time:%Y%m%d_%H}_m{args.n_ensemble}_n{args.nsteps}.npz"

    device = select_device(args.device)
    data = generate_or_load_rollouts(
        results_path=Path(args.results),
        cache_dir=cache_dir,
        rollout_cache_path=rollout_cache,
        init_time=init_time,
        n_ensemble=args.n_ensemble,
        batch_size=args.batch_size,
        nsteps=args.nsteps,
        device=device,
        force_rerun=args.force_rerun,
    )

    # Consistent shared color limits across all lead times for clean comparison & flicker-free GIF
    all_ws = [data["truth_ws"]] + [data[f"{m}_ws"][0] for m, _, _ in METHODS]
    ws_vmax = float(np.ceil(np.percentile(np.concatenate([a.ravel() for a in all_ws]), 99.5)))
    ws_vmax = max(12.0, min(24.0, ws_vmax))

    det_err_all = np.abs(data["Det_ws"][0] - data["truth_ws"])
    all_sp = [det_err_all] + [
        np.std(data[f"{m}_ws"], axis=0, ddof=1) for m, _, _ in METHODS if m != "Det"
    ]
    sp_vmax = float(np.ceil(np.percentile(np.concatenate([a.ravel() for a in all_sp]), 99.0) * 2.0) / 2.0)
    sp_vmax = max(2.5, min(6.0, sp_vmax))
    print(f"[INFO] Shared scales: ws_vmax={ws_vmax:.1f} m/s, err/spread_vmax={sp_vmax:.1f} m/s")

    leads = list(int(h) for h in data["leads"])
    static_k = leads.index(args.static_lead_hour) if args.static_lead_hour in leads else len(leads) - 1

    # 1. Static 300-DPI publication figure
    static_path = out_dir / "fig5_qualitative_ensemble_maps.png"
    fig = _render_frame(
        data,
        step_k=static_k,
        init_time=init_time,
        ws_vmax=ws_vmax,
        sp_vmax=sp_vmax,
        dpi=300,
        is_gif_frame=False,
    )
    fig.savefig(static_path, dpi=300)
    plt.close(fig)
    print(f"[DONE] Saved static qualitative figure: {static_path}")

    # 2. Animated GIF across all leads (0h -> 36h, pausing slightly on final frame)
    gif_path = out_dir / "fig6_ensemble_evolution.gif"
    frames: list[Image.Image] = []
    durations_ms: list[int] = []
    for k in range(len(leads)):
        fig = _render_frame(
            data,
            step_k=k,
            init_time=init_time,
            ws_vmax=ws_vmax,
            sp_vmax=sp_vmax,
            dpi=120,
            is_gif_frame=True,
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("P", palette=Image.ADAPTIVE, colors=256))
        durations_ms.append(1800 if k == len(leads) - 1 else 950)
        plt.close(fig)

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    size_kb = gif_path.stat().st_size / 1024.0
    print(f"[DONE] Saved animated GIF ({len(frames)} frames, {size_kb:.0f} KB): {gif_path}")


if __name__ == "__main__":
    main()
