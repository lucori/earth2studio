# Research Report & Academic Slide Deck Conventions

This document defines the scientific rigor, notation, visual design, and reproducibility conventions governing `deliverables/report.md` and `deliverables/slides.html` for the **Spread-Calibrated Ensemble & Energy-Risk Inference Pipeline** project.

---

## 1. Document Structure (IMRaD / NeurIPS–AMS Academic Standard)

`deliverables/report.md` follows standard atmospheric-science and machine-learning conference conventions (AMS *Monthly Weather Review* / *Weather and Forecasting*, NeurIPS / ICML):

1. **Title, Metadata & Abstract** ($\le 200$ words): Concise statement of context, methodological contribution, experimental verification domain/truth, quantitative headline result, and scaling takeaway.
2. **Section 1 — Introduction & Problem Formulation**: High-level energy-trading motivation (EPT-2 wind/temperature risk), explicit statement of the three operational bottlenecks (under-dispersion/blur, memory wall, fixed-$\Delta t$), and numbered contributions.
3. **Section 2 — System Architecture & Primitive Reuse**: Modular pipeline diagram, explicit mapping of new abstractions onto existing `earth2studio` protocols (`Perturbation`, `PrognosticModel`, `_DerivedDiagnostic`, `statistics`, `Pipeline` `Scorer`), and zero-reimplementation guarantee.
4. **Section 3 — Mathematical Formulation & Calibration Methodology**: Exact definitions of multi-scale perturbations, continuous-time Ornstein–Uhlenbeck AR(1) SPPT + radial high-wavenumber backscatter, IEC wind-power curve, Fair CRPS, Fortin finite-ensemble Spread–Skill Ratio, Log-Spectral Distance, ramp Brier score, and coupled IC–rollout calibration objective with strict calibration/test split.
5. **Section 4 — Experimental Setup & Switzerland Ablation Results**: Exact compute profiles (local MPS/CPU range-finding smoke vs. Google Colab T4 $\le 1\,\text{h}$ full run), ARCO-ERA5 truth specification, Switzerland geographic bounds, range-bracketing diagnostics, quantitative ablation tables, and publication figures.
6. **Section 5 — Scaling Bottleneck Analysis ($M=50$, $0.08^\circ$ Global)**: First-principles memory, VRAM, compute ($O(N_{\text{lat}}^3)$ SHT), CRPS sorting, and storage/I/O budgets with concrete `earth2studio` production mitigations.
7. **Section 6 — Conclusion, Limitations & Reproducibility**: Honest scope boundaries (smoke vs. full T4 coverage, model-error vs. IC-error trade-offs), future work, exact commands/seeds, and numbered academic references.

---

## 2. Mathematical Notation & Units Standards

- **SI units everywhere**: wind speed in $\text{m}\,\text{s}^{-1}$, temperature in $\text{K}$ (with $^\circ\text{C}$ parenthetical where helpful for energy desks), pressure in $\text{Pa}$ or $\text{hPa}$, lead time $\tau$ and step size $\Delta t$ in hours ($\text{h}$), normalized wind power $P \in [0, 1]$ (capacity factor, dimensionless), spectral distance in $\text{dB}$.
- **Consistent symbols**:
  - $M$: ensemble size; $m \in \{1, \dots, M\}$: member index.
  - $t_0$: initialization time (UTC); $\tau_k$: forecast lead time at step $k$; $\Delta t_k = \tau_k - \tau_{k-1}$.
  - $\mathbf{x}_k^{(m)} \in \mathbb{R}^{V \times H \times W}$: state tensor of member $m$ at step $k$; $\mathbf{y}_k$: ARCO-ERA5 truth.
  - $\sigma_v$: ERA5 climatological standard deviation of variable $v$ (`FCN.scale`).
  - $\overline{\mathbf{x}}_k = \frac{1}{M}\sum_{m=1}^M \mathbf{x}_k^{(m)}$: ensemble mean; $s_k^2 = \frac{1}{M-1}\sum_{m=1}^M (\mathbf{x}_k^{(m)} - \overline{\mathbf{x}}_k)^2$: unbiased ensemble variance.
  - $\text{SSR}_{\text{fair}} = \sqrt{\frac{M+1}{M} \cdot \frac{\langle s_k^2 \rangle}{\langle (\overline{\mathbf{x}}_k - \mathbf{y}_k)^2 \rangle}}$: Fortin et al. (2014) finite-ensemble spread–skill ratio (ideal $= 1.0$).
  - $\text{CRPS}_{\text{fair}}$: unbiased (fair) Continuous Ranked Probability Score (Ferro, 2014; Leutbecher, 2019), computed via `earth2studio.statistics.crps(fair=True)`.
- **Numeric formatting**: Report metrics to 3 significant figures (or 3–4 decimal places for Brier/CRPS/SSR); bold the best value per column in comparative tables; explicitly indicate metric direction ($\downarrow$ lower is better, $\uparrow$ higher is better, $\to 1$ ideal calibration).

---

## 3. Publication Figure & Table Conventions

- **Resolution & format**: High-DPI PNG (`300 DPI`) saved under `deliverables/figures/` and embedded cleanly in both `report.md` and `slides.html` (base64-inlined or relative path verified self-contained).
- **Colorblind-safe Okabe–Ito palette**:
  - Deterministic: `#4D4D4D` (neutral charcoal, dashed)
  - M1 (Gaussian IC): `#E69F00` (amber)
  - M2 (Multi-Scale IC): `#56B4E9` (sky blue)
  - M3 (Bred Vector IC): `#009E73` (bluish green)
  - M4 (BV + Stochastic Rollout): `#0072B2` / `#D55E00` (deep blue / vermilion accent)
- **Typography & decluttering**: Sans-serif axis labels ($\ge 10\,\text{pt}$), explicit units on every axis, light horizontal/vertical dashed grid (`alpha=0.25`), removed top/right spines, horizontal reference line at $\text{SSR}=1.0$ where applicable, concise caption stating region, truth dataset, ensemble size $M$, and horizon.
- **Tables**: Booktabs-style clean Markdown/HTML tables with header units, clear separation of calibration vs. held-out test metrics, and explicit markers distinguishing locally executed smoke results from projected/Colab T4 parameters.

---

## 4. Academic Slide Deck Conventions (`deliverables/slides.html`)

- **Aesthetic**: Clean university seminar / LaTeX Beamer Metropolis aesthetic (crisp off-white/paper canvas `#FAFAFA`, deep navy institutional primary `#14284B`, restrained vermilion accent `#B83A2D`, serif slide titles with sans-serif body and monospace code/equations).
- **Slide density**: Target 10–12 slides; $\le 4\text{–}5$ scannable bullets or 1 primary figure + 2–3 key takeaways per slide; no wall-of-text paragraphs.
- **Structure**:
  1. Title slide (title, subtitle, context, date, branch/reproducibility tag)
  2. Motivation & Problem Statement (EPT-2 wind/temp risk + 3 failure modes)
  3. High-Level Solution & System Architecture in `earth2studio`
  4. Anti-Blur & Spread Calibration (Multi-Scale IC + Bred Vector + OU SPPT/Backscatter)
  5. Streaming Energy Diagnostics & Verification ($O(1)$ lead memory, primitive reuse)
  6. Any-$\Delta t$ Variable-Step Rollouts (DP multi-cadence + continuous-time $\phi(\Delta t)$)
  7. Coupled Calibration Methodology & Range-Finding Smoke Diagnostics
  8. Experimental Results: Switzerland Ablation Matrix (ARCO-ERA5)
  9. Energy-Risk & Spectral Diagnostics (Wind Ramps, LSD, Calibration)
  10. Scaling Bottlenecks at $M=50$, $0.08^\circ$ Global Resolution & Mitigations
  11. Summary, Verification (`pytest`), Colab T4 Handoff & Next Steps
- **Usability**: Self-contained single HTML file (zero broken external CDN dependencies; inline SVG/base64 figures), keyboard (`←`/`→`, `Space`, `Home`/`End`) + on-screen navigation, slide counter/progress bar, and `@media print` CSS for clean PDF export.

---

## 5. Reproducibility & Honesty Rules

- Every number reported in `report.md` and `slides.html` must come directly from logged execution artifacts (`deliverables/results/*.json`) or explicit first-principles formulas (labeled clearly as analytical budgets when describing $M=50, 0.08^\circ$ scaling or Colab T4 runtime estimates).
- Never conflate smoke-test results ($M=4$, 24h) with full Colab T4 projections ($M=20$, 96h); label every table and figure with its exact $(N_{\text{init}}, M, \text{horizon}, \text{device})$.
