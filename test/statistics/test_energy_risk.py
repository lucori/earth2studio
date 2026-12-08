# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections import OrderedDict

import numpy as np
import torch

from earth2studio.run.work import WorkItem
from earth2studio.statistics import (
    EnergyRiskScorer,
    StreamingEnergyRiskEvaluator,
    brier_score,
    crps,
    lat_weight,
    skill_spread,
)
from earth2studio.utils.cupy import from_torch


def _make_synthetic_batch(
    n_times: int = 3,
    n_ens: int = 8,
    n_leads: int = 3,
    nlat: int = 9,
    nlon: int = 20,
    seed: int = 0,
):
    rng = torch.Generator().manual_seed(seed)
    times = np.array(
        [np.datetime64("2023-11-01T00:00:00") + np.timedelta64(24 * i, "h") for i in range(n_times)]
    )
    leads = np.array([np.timedelta64(6 * k, "h") for k in range(n_leads)])
    variables = np.array(["u100m", "v100m", "t2m"])
    lat = np.linspace(47.75, 45.75, nlat)
    lon = np.linspace(5.75, 10.50, nlon)

    obs = torch.randn((n_times, n_leads, 3, nlat, nlon), generator=rng)
    obs[:, :, 0] = 6.0 + 4.0 * obs[:, :, 0]
    obs[:, :, 1] = 2.0 + 3.0 * obs[:, :, 1]
    obs[:, :, 2] = 274.0 + 3.0 * obs[:, :, 2]

    # Add realistic forecast error + member spread
    fc = obs.unsqueeze(0).expand(n_ens, -1, -1, -1, -1, -1).clone()
    fc = fc + 1.5 * torch.randn(fc.shape, generator=rng)

    fc_coords = OrderedDict(
        {
            "ensemble": np.arange(n_ens),
            "time": times,
            "lead_time": leads,
            "variable": variables,
            "lat": lat,
            "lon": lon,
        }
    )
    obs_coords = OrderedDict(
        {
            "time": times,
            "lead_time": leads,
            "variable": variables,
            "lat": lat,
            "lon": lon,
        }
    )
    return from_torch(fc, fc_coords), from_torch(obs, obs_coords)


def test_streaming_evaluator_matches_full_batch_earth2studio_primitives() -> None:
    fc_all, obs_all = _make_synthetic_batch(n_times=3, n_ens=8, n_leads=3)
    evaluator = StreamingEnergyRiskEvaluator(
        ensemble_dimension="ensemble",
        use_lat_weights=True,
        wind_speed_thresholds=(3.0, 10.0),
        wind_power_thresholds=(0.1, 0.5),
        ramp_thresholds=(0.15, 0.25),
        compute_lsd=True,
    )

    # Stream one init time and one lead step at a time
    for t_idx in range(fc_all.sizes["time"]):
        rkey = f"init_{t_idx}"
        evaluator.begin_rollout(rkey)
        for l_idx in range(fc_all.sizes["lead_time"]):
            fc_step = fc_all.isel(time=[t_idx], lead_time=[l_idx])
            obs_step = obs_all.isel(time=[t_idx], lead_time=[l_idx])
            evaluator.update(fc_step, obs_step, rollout_key=rkey)

    res = evaluator.compute()
    assert res["leads_hours"] == [0.0, 6.0, 12.0]

    # Compare lead=6h directly against full-batch earth2studio primitives
    fc_6 = fc_all.isel(lead_time=1)
    obs_6 = obs_all.isel(lead_time=1)
    w_lat = lat_weight(torch.as_tensor(fc_6.coords["lat"].values, dtype=torch.float32))
    w_2d = w_lat[:, None].expand(fc_6.sizes["lat"], fc_6.sizes["lon"]).contiguous()
    w_3d = w_2d[None, :, :].expand(fc_6.sizes["time"], -1, -1).contiguous()

    # Fair CRPS exact match
    batch_crps = crps(
        "ensemble", reduction_dimensions=["time", "lat", "lon"], weights=w_3d, fair=True
    )(fc_6, obs_6)
    for var in ("u100m", "v100m", "t2m"):
        np.testing.assert_allclose(
            res["per_lead"][6.0]["crps_fair"][var],
            float(batch_crps.sel(variable=var).values),
            atol=1e-5,
            rtol=1e-5,
        )

    # Skill/Spread exact match (RMSE, Spread, Raw SSR, Fortin Fair SSR)
    batch_ss = skill_spread(
        "ensemble", reduction_dimensions=["time", "lat", "lon"], reduction_weights=w_3d
    )(fc_6, obs_6)
    fortin = math.sqrt((8 + 1) / 8)
    for var in ("u100m", "v100m", "t2m"):
        mse = float(batch_ss.sel(metric="mse", variable=var).values)
        var_ens = float(batch_ss.sel(metric="variance", variable=var).values)
        np.testing.assert_allclose(
            res["per_lead"][6.0]["rmse"][var], math.sqrt(mse), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            res["per_lead"][6.0]["spread"][var], math.sqrt(var_ens), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            res["per_lead"][6.0]["ssr_fair"][var],
            fortin * math.sqrt(var_ens / mse),
            atol=1e-5,
            rtol=1e-5,
        )

    # Derived wind speed/power & ramp Brier scores present for lead >= 6h (not lead 0h)
    assert "ws100m" in res["per_lead"][6.0]["crps_fair"]
    assert "wp100m" in res["per_lead"][6.0]["crps_fair"]
    assert "ramp_abs_brier" not in res["per_lead"][0.0]
    assert "ramp_abs_brier" in res["per_lead"][6.0]
    assert "ramp_down_brier" in res["per_lead"][12.0]
    assert "frost_brier" in res["per_lead"][6.0]

    # Verify wind-speed Brier score matches earth2studio.statistics.brier_score
    ws_fc_6 = np.sqrt(
        fc_6.sel(variable="u100m").values ** 2 + fc_6.sel(variable="v100m").values ** 2
    )
    ws_obs_6 = np.sqrt(
        obs_6.sel(variable="u100m").values ** 2 + obs_6.sel(variable="v100m").values ** 2
    )
    ws_fc_da = from_torch(
        torch.from_numpy(ws_fc_6),
        OrderedDict((d, fc_6.coords[d].values) for d in fc_6.dims if d != "variable"),
    )
    ws_obs_da = from_torch(
        torch.from_numpy(ws_obs_6),
        OrderedDict((d, obs_6.coords[d].values) for d in obs_6.dims if d != "variable"),
    )
    batch_bs = brier_score(
        reduction_dimensions=["time", "lat", "lon"],
        thresholds=[3.0, 10.0],
        ensemble_dimension="ensemble",
    )(ws_fc_da, ws_obs_da)
    np.testing.assert_allclose(
        res["per_lead"][6.0]["ws100m_brier"]["3"],
        float(batch_bs.sel(threshold=3.0).values),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res["per_lead"][6.0]["ws100m_brier"]["10"],
        float(batch_bs.sel(threshold=10.0).values),
        atol=1e-5,
    )


def test_streaming_memory_o1_in_rollout_length_and_scorer_hook() -> None:
    fc_short, obs_short = _make_synthetic_batch(n_times=1, n_ens=4, n_leads=3)
    fc_long, obs_long = _make_synthetic_batch(n_times=1, n_ens=4, n_leads=12)

    ev_short = StreamingEnergyRiskEvaluator(compute_lsd=False)
    for l_idx in range(fc_short.sizes["lead_time"]):
        ev_short.update(
            fc_short.isel(lead_time=[l_idx]), obs_short.isel(lead_time=[l_idx])
        )

    ev_long = StreamingEnergyRiskEvaluator(compute_lsd=False)
    for l_idx in range(fc_long.sizes["lead_time"]):
        ev_long.update(
            fc_long.isel(lead_time=[l_idx]), obs_long.isel(lead_time=[l_idx])
        )

    # Peak cache bytes holds only 1 previous wp100m frame regardless of rollout length
    assert ev_short.peak_cache_bytes == ev_long.peak_cache_bytes
    assert ev_short.peak_cache_bytes > 0

    # Verify Pipeline Scorer protocol adapter
    scorer = EnergyRiskScorer(
        truth_fetcher=lambda item, x: obs_short.sel(lead_time=x.coords["lead_time"].values),
        evaluator=StreamingEnergyRiskEvaluator(compute_lsd=False),
    )
    item = WorkItem(
        time=np.datetime64("2023-11-01T00:00:00"),
        final_lead_time=np.timedelta64(12, "h"),
        member_ids=(0, 1, 2, 3),
    )
    scorer.begin_item(item)
    for l_idx in range(fc_short.sizes["lead_time"]):
        scorer.update(item, "forecast", fc_short.isel(lead_time=[l_idx]))
    scorer.finish_item(item)
    out = scorer.evaluator.compute()
    assert out["leads_hours"] == [0.0, 6.0, 12.0]
