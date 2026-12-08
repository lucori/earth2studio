<!-- markdownlint-disable MD013 -->
# Spread-Calibrated Ensembles and Streaming Wind-Ramp Risk for AI Weather Models

## Abstract

Pricing wind-power ramp risk requires ensemble forecasts whose spread matches their error across multi-day horizons. When a deterministic AI weather model is perturbed only at initialization with small noise, that spread collapses within 24 hours. We wrap a frozen FourCastNet (FCN) checkpoint in multi-scale stochastically perturbed parametrization tendencies (SPPT)—scaling each step's state increment by a spatially and temporally correlated random field—and evaluate rollouts with a streaming scorer whose memory is independent of lead time. On six non-overlapping February–March 2020 initializations, the SPPT amplitude selected on one January date over-disperses: the day-3 spread-skill ratio (SSR) of 100 m wind speed reaches 2.33, against 0.84 for Gaussian initial-condition (IC) noise inflated to 0.4 standard deviations, and day-5 continuous ranked probability score (CRPS) worsens by 12%. Inflated IC noise is therefore the stronger baseline in this test, and SPPT on a neural emulator's full tendency needs amplitudes tuned across weather regimes rather than on a single date.

---

## 1. Introduction

Power traders rely on calibrated probabilities of sharp wind ramps—6 h swings of at least 30% of rated capacity—which require ensemble spread to match ensemble-mean error at every lead time. Because deterministic AI weather models are trained with squared-error objectives, ensembles built solely from initial-condition (IC) perturbations quickly damp out and collapse toward a smoothed mean, driving SSR well below 1 after 12 h (Section 4.0).

The missing variance comes from model error, which accumulates at every integration step rather than at $t = 0$ alone. Operational at ECMWF since 1999 [3], SPPT represents this step-level uncertainty by multiplying each forecast tendency by a correlated random pattern. Because it operates purely on model inputs and outputs, it wraps any pretrained checkpoint without fine-tuning. We make four contributions:

* **Multi-scale SPPT rollout wrapper:** A stateful, replayable `PrognosticModel` wrapper with per-member spherical-harmonic AR(1) forcing and variable-aware scaling (Section 3.1).
* **Constant-memory streaming evaluator:** An online scorer for CRPS, SSR, and cell/portfolio ramp Brier scores that avoids materializing the full ensemble trajectory in RAM (Section 3.3).
* **Controlled ERA5 ablation:** A paired evaluation against ARCO-ERA5 across six independent winter initializations covering Storms Ciara and Dennis (Section 4).
* **Any-$\Delta t$ formulation & production scaling analysis:** Decoupled physical-time forcing and a memory/compute breakdown for 50-member ensembles at $0.08^\circ$ resolution (Sections 3.4 and 5).

---

## 2. Related Work

**Initial-condition ensembles.** Classical perturbations—random Gaussian draws, bred vectors [14], and singular vectors [8]—inject uncertainty only at $t = 0$. Applied to deterministic AI emulators, they suffer from severe under-dispersion at medium lead times [2, 8].

**Stochastic physics.** SPPT [3, 7] perturbs tendencies at every step under the assumption that model error scales with local tendency magnitude [7]. Whereas NWP applies SPPT only to sub-grid physical parametrizations, we apply it to the full step tendency of a neural emulator.

**Natively probabilistic AI models.** Diffusion-based (GenCast [12]) and CRPS-trained models (AIFS-CRPS [6]; FGN [1]) produce well-calibrated ensembles directly, but require training from scratch. Our wrapper retrofits calibration onto existing deterministic checkpoints at inference time.

---

## 3. Method

**Notation.** A prognostic model $\mathcal{M}$ advances an atmospheric state $\mathbf{x}_t \in \mathbb{R}^{V \times H \times W}$ ($V$ variables on an $H \times W$ grid) to $\mathbf{x}_{t+\Delta t}$, with native step $\Delta t = 6\,\mathrm{h}$ for FourCastNet (FCN) [10]. An $M$-member rollout over $L$ lead times forms a tensor $\boldsymbol{\mathcal{X}} \in \mathbb{R}^{M \times L \times V \times H \times W}$, verified against ERA5. Our objective is $\mathrm{SSR} \approx 1$ across lead times with evaluator memory independent of $L$.

### 3.1 Multi-Scale SPPT Rollout

At each step, SPPT perturbs the forecast tendency $\mathcal{M}(\mathbf{x}^{m}_t) - \mathbf{x}^{m}_t$ rather than the state directly, scaling ensemble divergence by the magnitude of predicted change:

$$
\mathbf{x}^{m}_{t+\Delta t} = \mathbf{x}^{m}_t + \left(1 + a_v\, r^{m}_t\right) \odot \left(\mathcal{M}(\mathbf{x}^{m}_t) - \mathbf{x}^{m}_t\right),
\qquad
r^{m}_t = \mathrm{clip}\!\left(\alpha \sum_{k=1}^{3} r^{m}_{k,t},\, -1,\, 1\right).
$$

Using a single shared spatial field $r^{m}_t$ across variables preserves cross-variable physical consistency, while clipping to $[-1, 1]$ prevents sign reversals in predicted tendencies. We tune only the global amplitude $\alpha$ and keep $a_v = 1$ for every variable, as in standard SPPT.

Each spatial component $r_k$ is a spherical Gaussian random field with Matérn covariance of length scale $L_k$, evolving in spherical-harmonic space as a stationary AR(1) process:

$$
\hat{r}_{k,t+\Delta t} = \phi_k\, \hat{r}_{k,t} + \sqrt{1 - \phi_k^2}\; \sigma_k\, \boldsymbol{\varepsilon}_t, \qquad \phi_k = e^{-\Delta t / \tau_k},
$$

where $\boldsymbol{\varepsilon}_t$ is unit white noise and $\sigma_k$ is calibrated to yield grid-point standard deviation $s_k$. Following ECMWF conventions [5, 7], we use three scales: $(L_k, \tau_k, s_k) \in \{(500\,\mathrm{km},\, 6\,\mathrm{h},\, 0.52),\ (1000\,\mathrm{km},\, 3\,\mathrm{d},\, 0.18),\ (2000\,\mathrm{km},\, 30\,\mathrm{d},\, 0.06)\}$. Initial draws start from the stationary distribution, and $\phi_k$ adapts to the step's physical $\Delta t$.

`StochasticRollout` implements `PrognosticModel` directly, plugging into `PrognosticRunner` without modifying runner internals. Because the RNG state and spherical-harmonic coefficients travel inside the model state tuple, `step` is pure and deterministically replayable, and $\alpha = 0$ recovers the underlying model bit-for-bit. Spectral covariances reuse `CorrelatedSphericalField`.

### 3.2 Wind-Power Diagnostics

We convert 100 m wind speed $u = \sqrt{u_{100}^2 + v_{100}^2}$ into normalized capacity factor $\mathrm{CF} \in [0, 1]$. The conventions below follow the task's specification; each matches standard practice. The power curve is a generic curve for IEC 61400-1 Class II/III turbines [5]: zero below cut-in, a cubic rise to rated power, and shutdown above cut-out,

$$
\mathrm{CF}(u) =
\begin{cases}
0, & u < u_{\mathrm{in}} \text{ or } u \ge u_{\mathrm{out}}, \\
\dfrac{u^3 - u_{\mathrm{in}}^3}{u_{\mathrm{r}}^3 - u_{\mathrm{in}}^3}, & u_{\mathrm{in}} \le u < u_{\mathrm{r}}, \\
1, & u_{\mathrm{r}} \le u < u_{\mathrm{out}},
\end{cases}
$$

with $u_{\mathrm{in}} = 3\,\mathrm{m/s}$, $u_{\mathrm{r}} = 12\,\mathrm{m/s}$, and $u_{\mathrm{out}} = 25\,\mathrm{m/s}$. Reanalysis winds passed through such a curve are the standard proxy for regional wind generation [13]. When 100 m winds are unavailable, we extrapolate from 10 m winds with the neutral-stability power law $u = u_{10}(100/10)^{\alpha}$, $\alpha = 1/7 \approx 0.143$ [11]. A grid cell experiences a ramp event when $|\mathrm{CF}_t - \mathrm{CF}_{t-6\,\mathrm{h}}| \ge 0.30$, a threshold-on-change definition common in ramp forecasting [4]. For the equal-weighted European portfolio ($45^\circ\text{--}58^\circ\,\mathrm{N}$, $5^\circ\,\mathrm{W--}15^\circ\,\mathrm{E}$), we additionally evaluate thresholds $0.10$ and $0.20$, our choice, because spatial averaging damps local extremes. `WindPowerCF` runs as a `DiagnosticModel` stream during rollout and is applied identically to ERA5 truth.

### 3.3 Streaming Evaluator

`EnergyRiskScorer` implements `Pipeline`'s `Scorer` interface. At each lead time, it crops forecasts to the target region, fetches and caches ERA5 truth for `init_time + lead_time`, and updates running accumulators per initialization and lead:

* **Fair CRPS** for `z500`, `t2m`, and $u$, area-weighted by $\cos(\mathrm{lat})$.
* **Ensemble variance $s^2$ and ensemble-mean squared error $e^2$**, yielding $\mathrm{SSR} = \sqrt{\frac{M+1}{M}\overline{s^2}} \,\big/\, \sqrt{\overline{e^2}}$.
* **Ramp Brier score & BSS**, computed from per-cell exceedance probabilities and equal-weighted portfolio averages.

Only the CF slices inside the 6 h ramp window persist between steps. Peak scorer memory is therefore $O(M H_r W_r + L V)$ on an $H_r \times W_r$ regional crop—independent of rollout length $L$—compared to $O(M L V H W)$ when materializing full global trajectories. All statistical primitives reuse `earth2studio.statistics`.

### 3.4 Rollouts at Arbitrary Time Steps

Supporting arbitrary output cadences ($\text{any-}\Delta t$) relies on separating three clocks:

1. **Model integration clock:** The prognostic backbone steps at its native resolution ($\Delta t = 6\,\mathrm{h}$ for FCN), while an interpolator such as `InterpModAFNO` chained downstream refines outputs to 1 h cadence.
2. **Stochastic forcing clock:** AR(1) persistence $\phi_k = e^{-\Delta t / \tau_k}$ and noise variance scaling $\sqrt{1 - \phi_k^2}$ use the physical elapsed $\Delta t$ from `lead_time` coordinates, preserving stationary variance at any step size.
3. **Evaluation clock:** `EnergyRiskScorer` defines ramp windows by physical time difference (`6 h`) rather than step index.

---

## 4. Experiments

**Experimental Setup.** We run 16-member, 5-day rollouts of FCN ($0.25^\circ$, 26 variables) initialized from NCAR ERA5 and verified against ARCO-ERA5 over $45^\circ\text{--}58^\circ\,\mathrm{N}$, $5^\circ\,\mathrm{W--}15^\circ\,\mathrm{E}$. **Arm A (Baseline)** perturbs initial conditions with Gaussian noise $a\,\sigma_v$, where $\sigma_v$ is FCN's per-variable normalization standard deviation. **Arm B (Proposed)** adds multi-scale SPPT with amplitude $\alpha$. Both arms share random seeds, so their IC noise has the same pattern and differs only in amplitude.

IC noise and SPPT both add spread, so we tune $a$ and $\alpha$ jointly: a log-spaced grid scan with 4 members on 5 January 2020 (Table 1). Each arm takes its best setting: $a = 0.4$ for Arm A, and $a = 0.1$, $\alpha = 0.5$ for Arm B. Both reach the same relative CRPS (0.655 and 0.651, within the scan's ±5% noise), but Arm A's day-5 SSR for 100 m wind is 0.54 against 1.14 for Arm B. An earlier sequential protocol, which tuned $\alpha$ only after fixing $a$, found no benefit from SPPT: the inflated $a$ had already absorbed the spread that SPPT would supply. We then evaluate on six non-overlapping initializations spaced 6 days apart from 6 February to 7 March 2020 (00 UTC), capturing Storms Ciara and Dennis. Throughout all plots, Arm A is dashed and Arm B is solid.

| $a$ \ $\alpha$ | 0 | 0.03 | 0.1 | 0.3 | 0.5 | 0.7 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.02 | – | – | – | – | 0.662 | 0.986 |
| 0.05 | 1.000 | 1.030 | 0.980 | 0.826 | 0.659 | 0.935 |
| 0.1 | – | – | – | – | **0.651** (B) | 0.913 |
| 0.15 | 0.832 | 0.878 | 0.929 | 0.921 | – | – |
| 0.4 | **0.655** (A) | 0.688 | 0.751 | 0.810 | – | – |

*Table 1: Joint scan of IC amplitude $a$ and SPPT amplitude $\alpha$, 4 members, 5-day rollouts initialized 5 January 2020. Relative CRPS is normalized to $a = 0.05$, $\alpha = 0$ and averaged over leads, `z500`, `t2m`, and 100 m wind (lower is better); – marks cells not run. Large IC noise alone and small IC noise with $\alpha = 0.5$ tie; $\alpha \ge 0.7$ degrades every row where it was run.*

### 4.0 The Collapse Problem

Gaussian IC perturbation of realistic size collapses within a day. Figure 1 follows four FCN members initialized with noise of $a = 0.05$ of each variable's climatological standard deviation and no SPPT. At lead 0 the members differ only by fine-scale noise of 0.3 m/s; FCN damps this noise to 0.1 m/s by day 1, and the members then evolve as near-copies. By day 5 their spread is 0.4 m/s while the ensemble-mean error is 2.7 m/s, a spread-to-error ratio of 0.15. The ensemble thus reports near-certainty exactly when its forecast is least accurate, and FCN smooths away the fine structure visible in ERA5.

![Members, ERA5 and member spread of 100 m wind speed at four lead times, Gaussian IC perturbation only](figures/collapse.png)

![Animation of the same fields over all lead times](figures/collapse.gif)

*Figure 1: 100 m wind speed (m/s) over 45–58° N, 5° W–15° E for FCN initialized 6 February 2020 00 UTC with Gaussian IC noise $a = 0.05$ and no SPPT. Rows: ERA5, three of four members, and the member standard deviation; columns: leads 0, 24, 72, and 120 h (animation: every 6 h). Panel labels give the regional mean member spread and absolute ensemble-mean error. Spread falls from 0.3 m/s at lead 0 to 0.1 m/s at 24 h and reaches only 0.4 m/s at 120 h, while the error grows from 0.1 to 2.7 m/s: the ensemble collapses.*

### 4.1 Does SPPT Prevent Ensemble Collapse?

SPPT prevents collapse but overshoots, while inflated IC noise alone already avoids collapse on these dates. During Storm Ciara (Figure 2), Arm A members stay close to one another and to ERA5 through day 5, whereas Arm B members develop distinct wind maxima from day 2, some much weaker than ERA5. On day 3 of the same case, Arm A's portfolio CF plume spans 0.46–0.65 and Arm B's spans 0.34–0.64; both bracket the ERA5 value of 0.55 (Figure 3). By days 4–5 most Arm B members fall below ERA5's portfolio CF, while Arm A tracks it.

![Animated 100 m wind speed for ERA5 and four members of each arm](figures/case_ws100m.gif)

*Figure 2: 100 m wind speed ($\mathrm{m/s}$) initialized 6 February 2020 at 6 h intervals to day 5. Left: ERA5; top: four Arm A members; bottom: matched Arm B members. Storm Ciara crosses the domain during days 3–4.5. Arm A members remain near-copies that follow ERA5; Arm B members diverge into different storm structures.*

![Portfolio capacity factor per member for arms A and B, with ERA5](figures/fig5_plume.png)

*Figure 3: Portfolio capacity factor trajectories per member (colored) versus ERA5 (black) for the 6 February 2020 initialization. Left: Arm A; right: Arm B. Arm A is tight and follows the ERA5 ramp; Arm B fans out and is biased low after day 3.*

Pooled across all six evaluation dates, Arm A's 100 m wind SSR drops from 1.59 at +6 h to 0.85 at day 1 and stays between 0.72 and 0.98 through day 5, while Arm B's rises from 1.45 at +6 h to 1.89 at day 1 and 3.04 at day 5 (Figure 4). `z500` and `t2m` show the same pattern: Arm A stays between 0.67 and 1.25 after day 1, and Arm B between 2.3 and 3.8. Values above 1 at lead 0 reflect identical ERA5 initial conditions and verification fields.

![Spread-skill ratio against lead time for z500, t2m and 100 m wind speed](figures/fig2_ssr.png)

*Figure 4: Pooled SSR versus lead time across six initializations ($\mathrm{SSR} = 1$ indicates ideal spread-skill calibration; $<1$ indicates under-dispersion). Arm A is slightly under-dispersed; Arm B is two to four times over-dispersed for every variable from day 1 on.*

### 4.2 Does SPPT Improve Bulk Probabilistic Skill?

SPPT at $\alpha = 0.5$ degrades bulk probabilistic skill after day 1. At day 5, Arm B's Fair CRPS differs from Arm A's by +7.6% on `z500`, +93% on `t2m`, and +12% on 100 m wind speed, and Arm B has the lower 100 m wind CRPS on only 2 of the six evaluation dates (Figure 5, Table 2). At day 1 Arm B is 1–7% better on `t2m` and 100 m wind, before its excess spread dominates. The `t2m` penalty is driven partly by one initialization: Arm B's day-5 `t2m` CRPS has a standard deviation of 1.6 K across dates, against 0.16 K for Arm A.

![CRPS against lead time for z500, t2m and 100 m wind speed](figures/fig1_crps.png)

*Figure 5: Fair CRPS versus lead time (lower is better). Lines show the 6-date mean; markers show individual initializations. The arms are close to day 2; afterwards Arm B is worse for `t2m` and 100 m wind.*

| Variable | Metric | Day 1 (A $\to$ B) | Day 3 (A $\to$ B) | Day 5 (A $\to$ B) |
| :--- | :--- | :--- | :--- | :--- |
| `z500` ($\mathrm{m^2/s^2}$) | CRPS | 60 ± 8 → 63 ± 6 | 268 ± 100 → 253 ± 99 | 384 ± 190 → 413 ± 100 |
| `z500` | SSR | 1.25 → 2.34 | 0.67 → 2.95 | 0.84 → 3.12 |
| `t2m` ($\mathrm{K}$) | CRPS | 0.58 ± 0.12 → 0.54 ± 0.09 | 0.65 ± 0.15 → 0.82 ± 0.10 | 0.98 ± 0.16 → 1.90 ± 1.6 |
| `t2m` | SSR | 0.76 → 2.50 | 0.84 → 3.79 | 0.82 → 3.45 |
| 100 m wind ($\mathrm{m/s}$) | CRPS | 0.64 ± 0.12 → 0.63 ± 0.07 | 1.11 ± 0.24 → 1.33 ± 0.27 | 1.63 ± 0.61 → 1.83 ± 0.49 |
| 100 m wind | SSR | 0.85 → 1.89 | 0.84 → 2.33 | 0.72 → 3.04 |

*Table 2: Fair CRPS (mean $\pm$ SD across six initializations) and pooled SSR for Arm A $\to$ Arm B.*

### 4.3 Does Calibration Carry Over to Wind-Ramp Tail Risk?

Over-dispersion carries over to the ramp tail, where SPPT mostly dilutes the signal. Across days 1–5, mean grid-cell ramp Brier score worsens from 0.123 (Arm A) to 0.136 (Arm B) (Figure 6, left). At the portfolio level, the 0.10 threshold has 22 observed events, and SPPT raises BSS from 0.34 to 0.38 (Table 3). The 0.20 threshold has a single observed event and the 0.30 threshold none, so their scores carry no signal. At the peak Ciara ramp step (lead 84 h, 1250 ERA5 ramp cells), Arm A assigns a mean exceedance probability of 0.30 on observed ramp cells, whereas Arm B assigns 0.15 (Figure 7).

![Per-cell ramp Brier score and portfolio Brier skill score for arms A and B](figures/fig3_ramps.png)

*Figure 6: Left: grid-cell ramp Brier score ($|\Delta\mathrm{CF}_{6\mathrm{h}}| \ge 0.30$, mean $\pm$ SD across dates). Right: pooled portfolio BSS relative to sample climatology with observed event counts (Arm A hatched). Arm B is worse per cell from day 1; its portfolio gain at 0.10 rests on 22 events.*

| Threshold | Events | Brier (A $\to$ B) | BSS (A $\to$ B) |
| :--- | :--- | :--- | :--- |
| 0.10 | 22 | 0.099 → 0.093 | 0.34 → 0.38 |
| 0.20 | 1 | 0.0049 → 0.0072 | 0.41 → 0.13 |
| 0.30 | 0 | 0.0000 → 0.0001 | – |

*Table 3: Portfolio ramp verification across 120 forecast steps per arm (6 initializations $\times$ 20 leads).*

![Ramp exceedance probability maps for the Ciara case](figures/fig4_case_map.png)

*Figure 7: Forecast probability of grid-cell wind ramps ($|\Delta\mathrm{CF}_{6\mathrm{h}}| \ge 0.30$) initialized 6 February 2020 at peak ramp coverage; black contours denote ERA5 ground-truth ramps. Left: Arm A; right: Arm B. Arm A concentrates probability along the observed frontal ramp band; Arm B spreads lower probability over the whole domain.*

---

## 5. Discussion and Limitations

Ensemble collapse is real for small IC noise (Section 4.0), but on these six dates the simplest remedy, inflating Gaussian IC noise to $a = 0.4$, already keeps 100 m wind SSR between 0.72 and 0.98 through day 5. SPPT with the scan-selected $\alpha = 0.5$ removes collapse but overshoots to SSR 1.9–3.0, raises day-3 to day-5 CRPS by 12–19% for 100 m wind, and halves the forecast probability on observed Ciara ramp cells. The selection itself failed: on 5 January, with 4 members, this setting had SSR near 1 and tied Arm A on CRPS, but on 5 of the 6 evaluation dates its day-5 wind SSR exceeds 2. SPPT scales the tendency, so its spread likely grows with the large tendencies of stormy February flow; a robust amplitude must be tuned over several dates and regimes, and is likely below 0.3.

### Stability & Amplitude Sensitivity

Applying SPPT to full neural-emulator tendencies requires substantially smaller amplitudes than NWP physics perturbations [7]. At $a = 0.2$, day-5 `t2m` CRPS rises from $1.1\,\mathrm{K}$ ($\alpha = 0$) to $2.9\,\mathrm{K}$ at $\alpha = 0.5$, before diverging to $54\,\mathrm{K}$ at $\alpha = 1$ and $596\,\mathrm{K}$ at $\alpha = 2$ as out-of-distribution tendency perturbations compound autoregressively. Combined with $a = 0.2$, even $\alpha = 0.5$ over-disperses `z500`, pushing SSR from $1.3$ at day 1 to $3.0$ at day 5; this is why the joint optimum pairs $\alpha = 0.5$ with smaller IC noise. That optimum did not transfer from January to the February–March evaluation set (Section 4.1).

### Computational & Memory Footprint

SPPT adds 1% wall-clock overhead on an NVIDIA T4 GPU (1664 s against 1648 s for six 16-member, 5-day rollouts). `EnergyRiskScorer` peaks at 1.4 MB of state, compared to 23 MB for a materialized regional crop of one initialization and $36\,\mathrm{GB}$ for full global trajectories (16 members $\times$ 21 leads $\times$ 26 variables).

### Limitations

* **Sample size:** Six winter initializations provide qualitative case-study evidence rather than seasonal statistical significance.
* **Tuning:** The joint scan used one date and 4 members; its optimum did not transfer to the evaluation dates. A re-tune over several dates with smaller $\alpha$ was not run.
* **Reanalysis proxy:** Verifying against ERA5 CF omits turbine wake losses, curtailment, and outage effects, and treats reanalysis winds as error-free.
* **Method & cadence constraints:** Multiplicative SPPT injects zero spread when FCN predicts zero tendency; and a 6 h time step misses sub-6 h ramps.

### Scaling to 50 Members at $0.08^\circ$ Resolution

A global $0.08^\circ$ grid ($2250 \times 4500 \approx 10.1\,\mathrm{M}$ points, $9.8\times$ larger than $0.25^\circ$) requires $1.05\,\mathrm{GB}$ per 26-variable state in fp32, or $53\,\mathrm{GB}$ across 50 members before activations. Activation memory is the primary bottleneck: at $0.25^\circ$, a single 16-member AFNO MLP tensor consumed $3.18\,\mathrm{GB}$ and OOM'd a T4 until wrapped in `MemberChunked` (4 members per pass). At $0.08^\circ$, activations reach $\sim 1.9\,\mathrm{GB}$ per member, requiring multi-GPU member sharding alongside three architectural adjustments:

* **Coarse-grid spectral noise:** An inverse SHT at $\ell_{\max} \approx 2250$ scales as $O(\ell_{\max}^3)$, but the finest SPPT length scale ($500\,\mathrm{km}$) needs only $\ell_{\max} \approx 100$. Generating patterns on a coarse grid and bilinearly upsampling eliminates the spectral bottleneck.
* **Cross-rank regional gather:** Fair CRPS requires all $M$ members at each grid point. Gathering only the cropped regional slice across ranks ($50 \times 160 \times 250$ floats per variable and lead) keeps evaluator memory at $O(M H_r W_r)$.
* **Score-only streaming:** Writing full 5-day, 50-member fields at $0.08^\circ$ generates $\sim 1\,\mathrm{TB}$ per initialization; production runs must compute metrics inline and persist only scorecards and targeted regional crops.

*(Because no public checkpoint runs at $0.08^\circ$, memory and throughput figures extrapolate linearly from $0.25^\circ$ benchmarks.)*

---

## Appendix: Code Changes

| Component | Path | Role |
| :--- | :--- | :--- |
| `StochasticRollout` | `earth2studio/models/px/stochastic_rollout.py` | Multi-scale SPPT `PrognosticModel` wrapper |
| `MemberChunked` | `earth2studio/models/px/chunked.py` | Sub-batching wrapper to bound peak activation VRAM |
| `WindPowerCF` | `earth2studio/models/dx/wind_power.py` | 100 m wind speed and IEC capacity-factor diagnostic |
| `EnergyRiskScorer` | `earth2studio/run/scorers/energy.py` | Constant-memory streaming CRPS, SSR, and ramp scorer |
| Experiment Recipe | `recipes/energy_risk/` | `main.py`, `plot.py`, and `colab.ipynb` |

Unit tests verify exact bit-for-bit identity at $\alpha = 0$, deterministic seed replay, spherical-harmonic AR(1) statistics, equivalence between chunked and unchunked forward passes, equivalence between streaming and batch scoring, and constant scorer memory across lead times.

---

## References

1. Alet, F., et al. (2025). Skillful joint probabilistic weather forecasting from marginals. *arXiv:2506.10772*.
2. Bonavita, M. (2024). On some limitations of current machine learning weather prediction models. *Geophysical Research Letters*, 51.
3. Buizza, R., Miller, M., and Palmer, T. N. (1999). Stochastic representation of model uncertainties in the ECMWF ensemble prediction system. *Quarterly Journal of the Royal Meteorological Society*, 125, 2887–2908.
4. Ferreira, C., Gama, J., Matias, L., Botterud, A., and Wang, J. (2011). A survey on wind power ramp forecasting. *Argonne National Laboratory*, ANL/DIS-10-13.
5. IEC (2019). *IEC 61400-1: Wind energy generation systems – Part 1: Design requirements*, 4th ed. International Electrotechnical Commission.
6. Lang, S., et al. (2024). AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the continuous ranked probability score. *arXiv:2412.15832*.
7. Leutbecher, M., et al. (2017). Stochastic representations of model uncertainties at ECMWF. *Quarterly Journal of the Royal Meteorological Society*, 143, 2315–2339.
8. Molteni, F., Buizza, R., Palmer, T. N., and Petroliagis, T. (1996). The ECMWF ensemble prediction system: Methodology and validation. *Quarterly Journal of the Royal Meteorological Society*, 122, 73–119.
9. Palmer, T. N., et al. (2009). Stochastic parametrization and model uncertainty. *ECMWF Technical Memorandum* 598.
10. Pathak, J., et al. (2022). FourCastNet: A global data-driven high-resolution weather model using adaptive Fourier neural operators. *arXiv:2202.11214*.
11. Peterson, E. W., and Hennessey, J. P. (1978). On the use of power laws for estimates of wind power potential. *Journal of Applied Meteorology*, 17, 390–394.
12. Price, I., et al. (2025). Probabilistic weather forecasting with machine learning. *Nature*, 637, 84–90.
13. Staffell, I., and Pfenninger, S. (2016). Using bias-corrected reanalysis to simulate current and future wind power output. *Energy*, 114, 1224–1239.
14. Toth, Z., and Kalnay, E. (1993). Ensemble forecasting at NMC: The generation of perturbations. *Bulletin of the American Meteorological Society*, 74, 2317–2330.
