# Dark Sector Memory Test: Statistical Analysis Plan

*Version 1.1 — GEFE added as fourth candidate model.*
*Diffs from v1.0 are summarized in the changelog at the end.*

## 1. Hypotheses

**H₀ (Null):** Population correlation ρ(Mᵢ, v_infall) = 0 for all morphological metrics Mᵢ.

**H₁ (Alternative):** ρ(Mᵢ, v_infall) ≠ 0 for at least one metric, exceeding ΛCDM expectations.

## 2. Primary Analysis

### 2.1 Correlation Testing
- Compute Spearman rank correlations for all metric-kinematic pairs
- Primary focus: correlations with v_infall (6 tests)
- Report with 95% confidence intervals via Fisher z-transformation

### 2.2 Multiple Comparison Correction
Benjamini-Hochberg FDR at q = 0.05:
1. Rank p-values from smallest to largest
2. Threshold: αᵢ = (i/6) × 0.05
3. Reject all H₀ with p ≤ threshold

### 2.3 Bootstrap Significance
1. Generate 10,000 ΛCDM mock catalogs
2. Compute correlations for each mock
3. p-value = fraction with |r| ≥ |r_observed|

## 3. Power Analysis

| N  | Power (r=0.9) | Power (r=0.7) | Power (r=0.5) |
|----|---------------|---------------|---------------|
| 5  | 68%           | 23%           | 12%           |
| 15 | 98%           | 85%           | 48%           |
| 30 | >99%          | 99%           | 81%           |

## 4. Decision Rules

| Outcome     | Criterion              | Action                |
|-------------|------------------------|-----------------------|
| Null        | All q > 0.05; \|r\| < 0.5 | Report upper limits   |
| Suggestive  | 0.01 < q < 0.05        | Propose expanded study |
| Detection   | q < 0.01; \|r\| > 0.7   | Model discrimination   |

## 5. Model Discrimination (if signal)

Fit functional forms for the metric-velocity relationship:

### 5.1 Candidate models

| Theory                    | Functional form                                                              | Params | Source                      |
|---------------------------|------------------------------------------------------------------------------|--------|-----------------------------|
| Superfluid DM             | $M = a + b\,\mathrm{sigmoid}\big((v-v_\text{crit})/\sigma_v\big)$            | 3      | Sivakumar+ 2025             |
| Non-Markovian EFT         | $M = a\,v^{\beta}$                                                           | 2      | Chaudhuri+ 2025             |
| Nonlocal Gravity          | $M = a\,\ln(1 + v/v_0)$                                                      | 2      | Maggiore & Mancarella 2014  |
| **GEFE** *(new, v1.1)*    | $M = A\,v^{2}\,\mathcal{M}(m_\chi t_\text{merge})\,f_\text{geom}(\theta_\text{LOS})$ | **2** | see `gefe_predictions.md`   |

where $\mathcal{M}(x) = x^2/(1+x^2)$ is the GEFE memory function,
$t_\text{merge}$ is a known per-cluster covariate (not a fitted parameter),
and $f_\text{geom}(\theta) = \sin^2\theta_\text{LOS}$.

### 5.2 Free-parameter count

| Model              | k | Fitted parameters                           |
|--------------------|---|---------------------------------------------|
| Superfluid DM      | 3 | $a, b, v_\text{crit}$ ($\sigma_v$ fixed)    |
| Non-Markovian EFT  | 2 | $a, \beta$                                  |
| Nonlocal Gravity   | 2 | $a, v_0$                                    |
| GEFE               | 2 | $A, m_\chi$                                 |

### 5.3 Comparison via AIC and BIC

For each candidate model $i$ with $k_i$ parameters fitted to $N$ data points:

$$\mathrm{AIC}_i = 2k_i - 2\ln\hat{L}_i, \qquad
\mathrm{BIC}_i = k_i\ln N - 2\ln\hat{L}_i$$

Select the model with lowest AIC (equivalent to lowest BIC up to the
$k(\ln N - 2)$ penalty difference). Report Δ-values relative to the best model
and interpret following Burnham & Anderson (2002):

| ΔAIC  | Interpretation                       |
|-------|--------------------------------------|
| 0–2   | Substantial empirical support        |
| 4–7   | Considerably less support            |
| > 10  | Essentially no support               |

### 5.4 Minimum-N requirement

With $N = 2$ (A2744 + A2146) and four candidate models with 2–3 free
parameters each, AIC/BIC is **not meaningful** — we have fewer data points
than parameters in most models. Model discrimination requires $N \geq 4$ at
minimum (and realistically $N \geq 6$). The current pilot sample will support
a *preliminary* ranking once MACSJ0416 and Abell 370 kinematics are fully
characterized, but is not the final comparison.

Until $N$ is sufficient, the analysis reports:
- Best-fit parameters for each candidate with 1σ confidence regions.
- Whether each candidate's prediction band contains the observed data.
- Parameter-space exclusion regions from the data.

### 5.5 GEFE-specific predictions to test

Separately from the AIC/BIC comparison, GEFE makes three distinctive
predictions (derived in `gefe_predictions.md` §6) that are not shared by the
other three candidates and can be tested even with small $N$:

1. **Ratio distinctiveness.** For two POS clusters at $v_1 < v_2$, GEFE
   predicts $D_2/D_1 \in [\,0.4,\,(v_2/v_1)^2\,]$ depending on $m_\chi$.
   Superfluid DM with $v_\text{crit} < v_1$ predicts $\to 1$ (both
   saturated). Nonlocal gravity predicts $\sim\ln(v_2/v_1)$. If the
   observed ratio exceeds all these, GEFE is uniquely favored.

2. **Mass-scale localization.** If a signal is detected, fitting $m_\chi$
   against the data localizes it within the surviving window
   $[10^{-33}, 10^{-28}]$ eV. A localized $m_\chi$ is a testable
   GEFE-specific parameter.

3. **Geometry scaling.** GEFE predicts
   $D \propto \sin^2\theta_\text{LOS}$ — the same $\sin^2$ dependence as a
   general wake-projection argument, and therefore consistent with the A370
   deviation observed in the pilot sample. This is a shared prediction with
   other wake-based theories, not uniquely GEFE, but it is a **required**
   feature for GEFE to remain consistent with current data.

---

## Changelog

**v1.1** (this version): Added GEFE as a fourth candidate functional form in
§5.1; added parameter-count table in §5.2; added explicit AIC/BIC prescription
in §5.3; added minimum-$N$ caveat in §5.4 that makes the $N=2$ limitation
visible; added GEFE-specific small-$N$ tests in §5.5. All additions are
**pre-registered** prior to Abell 2146 data release. Underlying derivation
and prediction tables are in `docs/gefe_predictions.md`.

**v1.0**: Initial plan with three candidate models.
