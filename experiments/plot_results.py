#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Generate publication-grade 300-DPI figures adhering to RESEARCH_CONVENTIONS.md.

Uses the colorblind-safe Okabe-Ito palette, clean academic typography, SI units,
removed top/right spines, and explicit sample/regime captions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette (RESEARCH_CONVENTIONS.md Section 3)
STYLE: dict[str, dict[str, Any]] = {
    "Det": {"label": "Deterministic FCN", "color": "#4D4D4D", "ls": "--", "marker": "s"},
    "M1_Gaussian": {"label": "M1: Gaussian IC", "color": "#E69F00", "ls": "-.", "marker": "^"},
    "M2_MultiScale": {"label": "M2: Multi-Scale IC", "color": "#56B4E9", "ls": ":", "marker": "D"},
    "M3_BredVector": {"label": "M3: Bred Vector IC", "color": "#009E73", "ls": "-", "marker": "v"},
    "M4_BV_Stochastic": {"label": "M4: BV + Stochastic (Ours)", "color": "#0072B2", "ls": "-", "marker": "o"},
}

METHOD_ORDER = ["Det", "M1_Gaussian", "M2_MultiScale", "M3_BredVector", "M4_BV_Stochastic"]


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.25,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _model_short_name(meta: dict[str, Any]) -> str:
    return "FCN" if meta.get("model_kind") == "fcn" else "Regional Adv-Diff"


def plot_fig1_lead_curves(payload: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Fair CRPS (ws100m), Fortin Fair SSR, and Log-Spectral Distance vs Lead Time."""
    test_res = payload["test_results"]
    meta = payload["metadata"]
    m_short = _model_short_name(meta)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))

    for method in METHOD_ORDER:
        if method not in test_res:
            continue
        st = dict(STYLE[method])
        if method == "Det":
            st["label"] = f"Deterministic ({m_short})"
        per_lead = test_res[method]["per_lead"]
        leads = sorted(float(k) for k in per_lead.keys() if float(k) > 0)
        crps_ws = [per_lead[str(h) if str(h) in per_lead else h]["crps_fair"]["ws100m"] for h in leads]
        ssr_ws = [per_lead[str(h) if str(h) in per_lead else h]["ssr_fair"]["ws100m"] for h in leads]
        lsd = [per_lead[str(h) if str(h) in per_lead else h]["lsd_db"]["u100m"] for h in leads]

        lw = 2.4 if method == "M4_BV_Stochastic" else 1.7
        axes[0].plot(leads, crps_ws, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=lw, ms=5)
        if method != "Det":
            axes[1].plot(leads, ssr_ws, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=lw, ms=5)
        axes[2].plot(leads, lsd, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=lw, ms=5)

    axes[0].set_title("(a) 100 m Wind Speed Fair CRPS (↓)")
    axes[0].set_xlabel("Lead Time (h)")
    axes[0].set_ylabel(r"Fair CRPS ($\mathrm{m\,s^{-1}}$)")

    axes[1].axhline(1.0, color="#B83A2D", ls="--", lw=1.2, label="Ideal SSR = 1.0")
    axes[1].axhspan(0.85, 1.15, color="#B83A2D", alpha=0.07)
    axes[1].set_title(r"(b) Spread–Skill Ratio $\mathrm{SSR}_{\mathrm{fair}}$ ($\rightarrow 1$)")
    axes[1].set_xlabel("Lead Time (h)")
    axes[1].set_ylabel(r"$\mathrm{SSR}_{\mathrm{fair}}$ (dimensionless)")
    axes[1].set_ylim(bottom=0.0)

    axes[2].set_title("(c) Log-Spectral Distance / Blur (↓)")
    axes[2].set_xlabel("Lead Time (h)")
    axes[2].set_ylabel("LSD (dB)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=5,
        frameon=False,
    )
    fig.suptitle(
        f"Switzerland (ARCO-ERA5) Ensemble Ablation — {m_short} "
        f"(M={meta['test_m']}, N_init={len(meta['test_dates'])}, Horizon={meta['test_steps']*6}h)",
        y=1.13,
        fontsize=10.5,
        color="#333333",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ablation_lead_curves.png")
    plt.close(fig)


def plot_fig2_calibration_landscape(payload: dict[str, Any], out_dir: Path) -> None:
    """Fig 2: (a) 1D SSR range-finding curves for M1-M3; (b) 2D M4 (alpha_IC vs rollout) heatmap."""
    calib = payload["calibration_records"]
    meta = payload["metadata"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))

    for method, key in [("M1_Gaussian", "sigma0"), ("M2_MultiScale", "sigma_ic"), ("M3_BredVector", "sigma_bv")]:
        recs = calib.get(method, [])
        if not recs:
            continue
        # Deduplicate by param key (prefer k_bv=3 / primary step count)
        by_x: dict[float, float] = {}
        for r in recs:
            xv = float(r["params"][key])
            if xv not in by_x:
                by_x[xv] = r["summary"]["ssr_fair_mean"]
        xs = sorted(by_x.keys())
        ys = [by_x[xv] for xv in xs]
        st = STYLE[method]
        axes[0].plot(xs, ys, label=f"{st['label']} ({key})", color=st["color"], marker=st["marker"], lw=2.0, ms=6)

    axes[0].set_xscale("log")
    axes[0].axhline(1.0, color="#B83A2D", ls="--", lw=1.2, label="Ideal SSR = 1.0")
    axes[0].axhspan(0.85, 1.15, color="#B83A2D", alpha=0.08)
    axes[0].set_title(f"(a) Range-Finder Sweep ({meta['calib_steps']*6}h Calib, M={meta['calib_m']})")
    axes[0].set_xlabel(r"Perturbation Amplitude ($\sigma_0$ or $\sigma/\sigma_v$, log scale)")
    axes[0].set_ylabel(r"Calibration Mean $\mathrm{SSR}_{\mathrm{fair}}$")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.2)

    m4_recs = [r for r in calib.get("M4_BV_Stochastic", []) if r["params"].get("bs_amp", 0.0) == 0.0]
    if m4_recs:
        alphas = sorted({r["params"]["alpha_ic"] for r in m4_recs})
        tiers = sorted({(r["params"]["sppt_std"], r["params"]["add_amp"]) for r in m4_recs})
        mat_obj = np.full((len(alphas), len(tiers)), np.nan)
        mat_ssr = np.full((len(alphas), len(tiers)), np.nan)
        for r in m4_recs:
            i = alphas.index(r["params"]["alpha_ic"])
            j = tiers.index((r["params"]["sppt_std"], r["params"]["add_amp"]))
            mat_obj[i, j] = r["objective"]
            mat_ssr[i, j] = r["summary"]["ssr_fair_mean"]

        finite_vals = mat_obj[np.isfinite(mat_obj) & (mat_obj < 5.0)]
        vmax = float(np.max(finite_vals)) if finite_vals.size else float(np.nanmax(mat_obj))
        vmin = float(np.min(finite_vals)) if finite_vals.size else float(np.nanmin(mat_obj))
        im = axes[1].imshow(
            np.clip(mat_obj, vmin, vmax + 0.1),
            cmap="viridis_r",
            aspect="auto",
            vmin=vmin,
            vmax=max(vmax, vmin + 0.05),
        )
        axes[1].set_xticks(range(len(tiers)))
        axes[1].set_xticklabels([f"SPPT={t[0]:.2f}\nAdd={t[1]:.2f}" for t in tiers])
        axes[1].set_yticks(range(len(alphas)))
        axes[1].set_yticklabels([f"α_IC = {a:.2f}" for a in alphas])
        axes[1].set_xlabel(r"Multi-Step Rollout Stochasticity ($\sigma_{\mathrm{sppt}}, \sigma_{\mathrm{add}}$)")
        axes[1].set_ylabel(r"IC Scale Factor $\alpha_{\mathrm{IC}}$ (fraction of $\sigma_{\mathrm{BV}}^\star$)")
        axes[1].set_title(r"(b) M4 Coupled IC–Rollout Trade-Off ($\mathcal{J}$ ↓, SSR)")
        axes[1].grid(False)
        mid = 0.5 * (vmin + vmax)
        for i in range(len(alphas)):
            for j in range(len(tiers)):
                obj_v = mat_obj[i, j]
                ssr_v = mat_ssr[i, j]
                txt = f"J={obj_v:.3f}\nSSR={ssr_v:.2f}" if obj_v < 5.0 else f"Unstable\nSSR={ssr_v:.2f}"
                txt_color = "#111111" if (obj_v < mid and obj_v < 5.0) else "white"
                axes[1].text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
        cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label(r"Calibration Objective $\mathcal{J}(\theta)$ (↓)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_calibration_landscape.png")
    plt.close(fig)


def plot_fig3_energy_tail_risk(payload: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: Energy tail-risk Brier scores & relative CRPS improvement over Deterministic."""
    sums = payload["test_summaries"]
    m_short = _model_short_name(payload["metadata"])
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3))

    metrics = [
        ("ws100m_brier_10", "Wind Speed\n≥ 10 m/s"),
        ("ramp_abs_brier_0.15", "6h Abs Ramp\n|ΔP| ≥ 15%"),
        ("ramp_down_brier_0.15", "6h Down-Ramp\nΔP ≤ −15%"),
        ("frost_brier", "Frost Risk\nT₂ₘ ≤ 0 °C"),
    ]
    x = np.arange(len(metrics))
    width = 0.15
    for idx, method in enumerate(METHOD_ORDER):
        if method not in sums:
            continue
        vals = [sums[method].get(k, np.nan) for k, _ in metrics]
        st = dict(STYLE[method])
        if method == "Det":
            st["label"] = f"Deterministic ({m_short})"
        axes[0].bar(
            x + (idx - 2) * width,
            vals,
            width=width,
            label=st["label"],
            color=st["color"],
            edgecolor="white",
            linewidth=0.5,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metrics], fontsize=8.8)
    axes[0].set_ylabel("Brier Score (↓)")
    axes[0].set_ylim(0.0, max(sums["Det"]["frost_brier"] * 1.18, 0.32))
    axes[0].set_title("(a) Energy Tail-Risk & Ramp Exceedance Brier Scores")
    axes[0].legend(frameon=False, fontsize=8.0, loc="upper left")

    det_ws = sums["Det"]["crps_ws100m"]
    det_wp = sums["Det"]["crps_wp100m"]
    det_t2 = sums["Det"]["crps_t2m"]
    ens_methods = [m for m in METHOD_ORDER if m != "Det" and m in sums]
    y_pos = np.arange(len(ens_methods))
    h = 0.25
    imp_ws = [100.0 * (det_ws - sums[m]["crps_ws100m"]) / det_ws for m in ens_methods]
    imp_wp = [100.0 * (det_wp - sums[m]["crps_wp100m"]) / det_wp for m in ens_methods]
    imp_t2 = [100.0 * (det_t2 - sums[m]["crps_t2m"]) / det_t2 for m in ens_methods]

    axes[1].barh(y_pos - h, imp_ws, height=h, label="100 m Wind Speed", color="#0072B2")
    axes[1].barh(y_pos, imp_wp, height=h, label="Wind Power (wp100m)", color="#009E73")
    axes[1].barh(y_pos + h, imp_t2, height=h, label="2 m Temperature", color="#D55E00")
    axes[1].axvline(0.0, color="#333333", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([STYLE[m]["label"] for m in ens_methods])
    axes[1].set_xlabel(f"Fair CRPS Skill Gain vs. Deterministic {m_short} (% ↑)")
    axes[1].set_title("(b) Probabilistic Skill Gain over Deterministic Baseline")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_energy_tail_risk.png")
    plt.close(fig)


def plot_fig4_scaling_analysis(out_dir: Path) -> None:
    """Fig 4: First-principles memory & I/O scaling to M=50 members at 0.08 deg global."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))

    configs = [
        "0.25° Global\nM=4, 24h\n(MPS Smoke)",
        "0.25° Global\nM=20, 96h\n(Colab T4)",
        "0.08° Global\nM=20, 240h",
        "0.08° Global\nM=50, 240h\n(Target)",
    ]
    specs = [
        (4, 5, 26, 720 * 1440),
        (20, 17, 26, 720 * 1440),
        (20, 41, 73, 2251 * 4500),
        (50, 41, 73, 2251 * 4500),
    ]
    naive_gb = [m * l * v * npix * 4 / 1e9 for (m, l, v, npix) in specs]
    step_gb = [m * 1 * v * npix * 4 / 1e9 for (m, l, v, npix) in specs]
    stream_gb = [min(m, 2) * 1 * v * npix * 2 / 1e9 + m * 2 * 180 * 4 / 1e9 for (m, l, v, npix) in specs]

    x = np.arange(len(configs))
    w = 0.26
    axes[0].bar(x - w, naive_gb, width=w, label="Naive Full Rollout (FP32)", color="#D55E00")
    axes[0].bar(x, step_gb, width=w, label="Single-Step All-M (FP32)", color="#E69F00")
    axes[0].bar(x + w, stream_gb, width=w, label="Streaming Micro-Batch (BF16 + ROI)", color="#0072B2")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.08, 2.5e4)
    axes[0].axhline(16.0, color="#4D4D4D", ls="--", lw=1.0)
    axes[0].text(0.02, 19.5, "Colab T4 (16 GB)", fontsize=8, color="#4D4D4D")
    axes[0].axhline(80.0, color="#009E73", ls=":", lw=1.1)
    axes[0].text(0.02, 100.0, "A100 / H100 (80 GB)", fontsize=8, color="#009E73")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, fontsize=8.3)
    axes[0].set_ylabel("Peak Memory Footprint (GB, log scale)")
    axes[0].set_title("(a) Memory Scaling: Naive vs. Streaming Architecture")
    axes[0].legend(frameon=False, fontsize=8.0, loc="upper left")

    factors = [
        ("Grid Points\n(H × W)", (2251 * 4500) / (721 * 1440)),
        ("Single-Step\nState RAM", (50 * 73 * 2251 * 4500) / (20 * 26 * 721 * 1440)),
        ("Legendre SHT\nFLOPs O(N³)", (2251 / 721) ** 3),
        ("10d Zarr I/O\n(vs 4d M=20)", (50 * 41 * 73 * 2251 * 4500) / (20 * 17 * 26 * 721 * 1440)),
    ]
    labels_b = [f[0] for f in factors]
    vals_b = [f[1] for f in factors]
    colors_b = ["#56B4E9", "#E69F00", "#D55E00", "#CC79A7"]
    bars = axes[1].bar(range(len(factors)), vals_b, color=colors_b, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_ylim(5.0, 480.0)
    axes[1].set_xticks(range(len(factors)))
    axes[1].set_xticklabels(labels_b, fontsize=8.8)
    axes[1].set_ylabel("Scaling Multiplier vs. 0.25° Baseline (×, log)")
    axes[1].set_title("(b) Cost Explosion Scaling to M=50 @ 0.08° Global")
    for bar, val in zip(bars, vals_b):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.18,
            f"{val:.1f}×",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_scaling_50m_008deg.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        default="deliverables/results/smoke_results.json",
        help="Path to JSON results produced by experiments/run_ablation.py",
    )
    parser.add_argument(
        "--out-dir",
        default="deliverables/figures",
        help="Output directory for 300-DPI PNG figures",
    )
    args = parser.parse_args()

    _configure_matplotlib()
    payload = json.loads(Path(args.results).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_lead_curves(payload, out_dir)
    plot_fig2_calibration_landscape(payload, out_dir)
    plot_fig3_energy_tail_risk(payload, out_dir)
    plot_fig4_scaling_analysis(out_dir)
    print(f"[DONE] Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
