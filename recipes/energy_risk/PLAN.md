<!-- markdownlint-disable -->
# Plan: Spread-Calibrated Ensemble & Energy-Risk Pipeline (Jua one-day task)

## Context
[task.md](../../task.md) asks for:
1. A design for (a) avoiding ensemble collapse, (b) streaming energy-risk metrics, and (c) any-Δt rollouts.
2. Code for (a) a stochastic perturbation or rollout wrapper and (b) a streaming CRPS + spread-skill + ramp-exceedance evaluator, plus a quick ablation against ERA5 and pytest.
3. A walkthrough covering the code, a comparison of Gaussian vs the proposed method, and what breaks at 50 members × 0.08°.

Scope is the **minimum that answers each point well**. Everything else goes under *Optional*.

**Fixed decisions:**
- Development on the laptop; experiments on Colab GPU (feature branch pushed to the user's fork, installed with `pip install git+…`).
- Truth: ARCO-ERA5. Region: 45–58°N, −5–15°E. Model: FCN (0.25°, 6 h steps, has `u100m/v100m`).
- Energy conventions from Jua:
  - IEC II/III curve (3 / 12 / 25 m/s, cubic) giving CF ∈ [0, 1];
  - 100 m wind, or 10 m wind with α = 0.143;
  - ramp `|ΔCF_6h| ≥ 0.30` scored with Brier;
  - per-cell maps and an equal-weighted portfolio.
- Reuse existing primitives:
  - `Gaussian`, `CorrelatedSphericalField` (spectral covariance only) from [perturbation/gaussian.py](../../earth2studio/perturbation/gaussian.py);
  - `crps`, `spread_skill_ratio`, `brier_score`, `lat_weight` from [statistics/](../../earth2studio/statistics/);
  - `Pipeline`, `PrognosticRunner`, `Scorer` from [run/pipeline.py](../../earth2studio/run/pipeline.py) and [run/runner.py](../../earth2studio/run/runner.py).

## Code (3 pieces + tests)

**1. `StochasticRollout` (2a): `earth2studio/models/px/stochastic_rollout.py`**
- Wraps any `PrognosticModel` and is itself one (`initialize` / `step` / `set_rng`), so it plugs into `PrognosticRunner` unchanged.
- Multi-scale SPPT on the tendency: `y' = y_prev + (1 + r_v)·(y − y_prev)`.
  - `r` is the sum of 3 AR(1) spherical patterns (500 km/6 h, 1000 km/3 d, 2000 km/30 d), scaled by one knob `amp`.
  - One shared pattern for all variables keeps them balanced; `r` is clipped to [−1, 1].
- `per_var_amp` defaults `t2m` to 0.3. Reason: the 6 h `t2m` tendency is mostly the predictable diurnal cycle, so it should not be scaled up.
- φ = exp(−Δt/τ) uses the real Δt from `lead_time`.
- Patterns are drawn per member, from the wrapper's own generator. `CorrelatedSphericalField.forward` is not usable here: it chains members, uses the global RNG and hardcodes 6 h.

**2. `WindPowerCF` (2b): `earth2studio/models/dx/wind_power.py`**
- Turns `u/v` (100 m, or 10 m with the power law) into `ws100m, cf`, configured by a `PowerCurveConfig`.
- Applied identically to forecasts and to ERA5 truth.

**3. `EnergyRiskScorer` (2b): `earth2studio/run/scorers/energy.py` (implements `Scorer`)**
- Per lead: crop to the region, fetch the cached ERA5 truth, and accumulate area-weighted CRPS (fair) and SSR for `z500, t2m, ws100m` into running sums **per lead**.
- Ramps: keep only the **previous step's `cf`** (`[member, lat, lon]`), take `|ΔCF|` over a 6 h window from `lead_time`, and compute Brier per cell (map) and for the portfolio, with event counts.
- Memory is constant in rollout length; step tensors are dropped after `update()`. The scorer logs its state size next to the naive `[member, lead, var, lat, lon]` size.
- Assumes all members are in one batch (fails clearly otherwise).

**4. Tests (pytest, no downloads, `Persistence` + `Random`)**
- **Wrapper:** `amp = 0` gives exactly the inner model; same seed reproduces; members differ; `r` stays within [−1, 1].
- **Power curve:** values at the key wind speeds; the 10 m fallback.
- **Scorer:** **streaming results equal batch metrics** on the fully built array; a synthetic 0→1 CF jump registers as a ramp.

## Experiment: `recipes/energy_risk/` (`main.py`, `plot.py`, `colab.ipynb`, `README.md`)
- **Arms (differ in one component):**
  - **A:** Gaussian initial-condition noise `a·σ_v`;
  - **B:** A's IC noise + `StochasticRollout`.
  - 16 members, 5-day rollouts.
- **Tuning:** 3 values of `a` for A, then 3 of `amp` for B (with A's `a` fixed), on 2 January 2020 dates 7 days apart. Pick by mean CRPS.
- **Evaluation:** 6 initial times **6 days apart** (2020-02-06 … 03-07, 00Z). The 5-day windows don't overlap, and storms Ciara and Dennis are covered.
- **Quantitative figures:**
  1. CRPS vs lead time;
  2. SSR vs lead time;
  3. ramp Brier score for cells and portfolio, with event counts;
  4. one Ciara exceedance map.
- **Qualitative figures (show the problem, then the fix):**
  5. **Portfolio CF plume:** each member's regional-mean CF against lead time, with ERA5 truth overlaid, A beside B, for the Ciara case. A's members bunch into one smooth line and miss the ramp. B's members fan out and bracket it.
     - Data: the scorer keeps portfolio CF per member and lead, only O(M·L) scalars, so this plume is available for every date at no cost.
  6. **GIF over lead time (Ciara case):** `ws100m` maps for 4 members of A (top row) and 4 of B (bottom row), plus ERA5 truth, one frame per 6 h step. It shows A's members converging into near-identical, increasingly smooth fields (collapse plus blur), while B's stay distinct and keep fine structure.
     - Data: only for this one case, the `energy` stream (`ws100m, cf`) is written to Zarr through `Pipeline(output=…)` and cropped to the region when plotting. All other runs stay scorer-only, so memory stays bounded.
     - Built with matplotlib `FuncAnimation` + `PillowWriter`.
- Stated caveat: 6 dates is not statistically significant, so per-date dots are shown.

## Write-up (`recipes/energy_risk/README.md`), in academic style
The write-up follows [.claude/commands/academic_writing.md](../../.claude/commands/academic_writing.md):
- active, direct prose with no marketing language;
- exact numbers instead of vague hedges, every comparison tied to a baseline and a metric;
- one claim per paragraph, opening with a topic sentence; sentences of 15–25 words;
- one term per concept throughout. Fixed terms: *prognostic model*, *initial-condition (IC) perturbation*, *SPPT*, *ensemble collapse*, *capacity factor (CF)*, *ramp event*, *streaming evaluator*.

Every acronym is expanded on first use (SPPT, CRPS, SSR, CF, IC, ERA5, FCN). The editing checklist runs before the write-up is final.

**Structure (maps one-to-one onto task.md):**
1. **Abstract (150–200 words, five sentences):** context (energy traders need calibrated wind scenarios), gap (ensembles from IC perturbation alone collapse and blur over multi-day rollouts), method, result (CRPS/SSR/ramp Brier deltas, mean ± SD over 6 dates), implication.
2. **Introduction:** the problem; prior approaches grouped by mechanism; the core insight (perturb the tendency at every step, with spatially and temporally correlated noise); **contributions as 3–4 bullets that reference sections** (§3.1 SPPT rollout, §3.3 streaming evaluator, §4 ablation, §5 scaling analysis).
3. **Related work, by theme** and contrasted along explicit axes (where noise enters, cost, calibration):
   - IC perturbations (Gaussian, bred vectors);
   - stochastic physics (SPPT);
   - ensembles trained with a CRPS loss or generative ensembles.
4. **Methods (task 1 + 2):**
   - **§3.0 Problem formulation and notation:** the state $\mathbf{x}_t \in \mathbb{R}^{V\times H\times W}$, the prognostic model $\mathcal{M}$, the ensemble $\boldsymbol{\mathcal{X}} \in \mathbb{R}^{M\times L\times V\times H\times W}$, and truth $\mathbf{y}_t$. All symbols are defined up front.
   - **§3.1 SPPT rollout (1a):** intuition first, then $\mathbf{x}_{t+1} = \mathbf{x}_t + (1+r_v)\odot(\mathcal{M}(\mathbf{x}_t)-\mathbf{x}_t)$, the AR(1) pattern with $\phi=e^{-\Delta t/\tau}$, clipping and `per_var_amp`. Each term is interpreted right after the equation.
   - **§3.2 Energy diagnostics:** the CF curve as a piecewise function; the 10 m fallback; the ramp event $|\Delta \mathrm{CF}_{6h}|\ge 0.3$.
   - **§3.3 Streaming evaluator (1b):** metric definitions (fair CRPS, SSR, Brier); the memory bound O(M·N + L·V) against the naive O(M·L·V·N); the rolling one-step buffer.
   - **§3.4 Any-Δt design (1c):** separate the model step from the evaluation step; physical-time AR(1) and ramp window; chaining `InterpModAFNO`.
5. **Experiments, one subsection per question:**
   - *§4.1 Does SPPT prevent ensemble collapse?* (GIF, plume, SSR vs lead time)
   - *§4.2 Does SPPT improve bulk probabilistic skill?* (CRPS vs lead time)
   - *§4.3 Does calibration carry over to wind-ramp tail risk?* (Brier score for cells and portfolio, Ciara map)

   **Each caption is self-contained:** what is plotted, model and region, M = 16, 5-day rollout, the tuning protocol (3 values, 2 January dates, mean CRPS), dispersion as mean ± SD over 6 independent initial times, and the main takeaway.
6. **Discussion and limitations (part of task 3):**
   - concrete failure modes: only 6 dates; ERA5 CF is a proxy, not real power; SPPT here perturbs the full model tendency, not only the physics; the 6 h step limits how ramps are resolved;
   - **scaling to 50 members × 0.08°** with numbers: ~10M points means ~1 GB per member and ~50 GB for 50 members, so members must be split across GPUs; SHT noise at lmax ≈ 2250, so generate coarse and upsample; CRPS cost and cross-rank reduction; I/O volume; no public 0.08° prognostic model exists.
7. **Appendix: code changes** (files, interfaces, tests), which supports the walkthrough.

## Timeline (~8 h)
| Time | Work |
| --- | --- |
| 0:00–0:30 | Copy this plan to `recipes/energy_risk/PLAN.md`, branch, `uv sync` (fcn + data), ARCO + one-step FCN smoke test |
| 0:30–1:15 | `WindPowerCF` + tests |
| 1:15–2:45 | `StochasticRollout` + tests |
| 2:45–4:15 | `EnergyRiskScorer` + streaming-equals-batch test |
| 4:15–6:15 | Push; Colab tuning + evaluation (plus the Ciara case written to Zarr); plots, plume and GIF |
| 6:15–8:00 | Academic-style README (run the editing checklist), `make lint`, final pytest |

## Verification
- `uv run pytest` on the three new test files.
- `uv run pre-commit run --files <changed>`.
- `main.py --smoke` (2 members, 2 steps, CPU).
- On Colab: SSR ≈ 1 for the tuned arms.
- Visual check: the GIF and plume show A's members collapsing and B's staying spread; if they don't, the README says so honestly.

## Optional (only if time remains)
- Extra arms:
  - deterministic (RMSE floor);
  - SPPT without IC noise;
  - uniform vs variable-aware `per_var_amp` (to show the `t2m` fix).
- 4-date tuning with sensitivity curves.
- A systems benchmark of naive vs streaming scoring across M and resolution.
- Bred vectors, reliability diagrams, and 1c in code.
