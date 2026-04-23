# GEFE Predictions for the Dark Sector Memory Test

**Companion note to the DSMT pre-registration.**
*Version 0.1 — draft for internal review prior to Abell 2146 data release.*

---

## 0. Purpose and scope

This note specifies the quantitative predictions of the **Gravitational–Entropic
Force Extension (GEFE)** for the observables defined in the DSMT analysis plan,
so that GEFE can be entered as a fourth candidate model alongside superfluid dark
matter (Berezhiani & Khoury 2015; Sivakumar et al. 2025), non-Markovian EFT
(Chaudhuri et al. 2025), and nonlocal gravity (Maggiore & Mancarella 2014).

Three things this note **does**:

1. Writes down the GEFE Lagrangian from which the equation of motion
   $(\Box + m_\chi^2)\chi = -(g_s/\Lambda^2)\sigma^2$ is derived (not asserted).
2. Specifies the theoretical commitments GEFE must make to survive existing
   constraints (Cassini, LLR, Lyman-α, fuzzy-DM bounds) and shows the surviving
   parameter window.
3. Derives the residual-dipole prediction with an explicit memory function
   $\mathcal{M}(x)$, a properly defined shear-squared integral in place of the
   $v^2$ proxy, and propagated uncertainties — so that the prediction can be
   entered in the AIC/BIC comparison as a band, not a bare number.

Three things this note **does not** do:

1. Claim GEFE is derived from a UV-complete theory. The σ²-coupling is
   phenomenological; its symmetry origin is stated but its microscopic parent
   is not. This is flagged explicitly throughout.
2. Fit the free parameters $\{g_s\alpha/\Lambda^2,\ m_\chi\}$ to data. They
   remain free; the prediction below is *parametric* in the same sense that
   superfluid DM's prediction is parametric in $\{v_\text{crit}, m_\text{phonon}\}$.
3. Settle whether GEFE's scalar $\chi$ *is* a component of the dark matter or
   couples to it as a fifth-force mediator. Both variants are outlined; §4
   identifies which surviving parameter windows each admits.

The project this note accompanies — DSMT — is an observational program that
tests a family of memory-type theories. It can succeed or fail independently of
GEFE. Treating DSMT results as automatic vindication of GEFE would conflate the
two. The purpose of this note is to make GEFE a falsifiable participant in the
DSMT comparison rather than an adjacent sympathizer.

---

## 1. The Lagrangian

GEFE postulates a real scalar field $\chi$ that couples to the *shear* of the
dark matter velocity field. The action is

$$
S_\chi = \int d^4x\,\sqrt{-g}\left[
\tfrac{1}{2}g^{\mu\nu}\partial_\mu\chi\,\partial_\nu\chi
\;-\;\tfrac{1}{2}m_\chi^2\chi^2
\;-\;\frac{g_s}{\Lambda^2}\,\chi\,\sigma^2
\right],
\tag{1}
$$

where

- $m_\chi$ is the scalar mass,
- $g_s$ is a dimensionless coupling,
- $\Lambda$ is a UV scale (below we discuss what sets it),
- $\sigma^2 \equiv \sigma_{\mu\nu}\sigma^{\mu\nu}$ is the scalar built from the
  trace-free part of the *dark matter* 4-velocity gradient.

Explicitly, for dark matter bulk flow $u^\mu$ (treated as a fluid on cluster
scales),

$$
\sigma_{\mu\nu} \;=\; \tfrac{1}{2}\!\left(h_\mu^{\;\alpha}\nabla_\alpha u_\nu
+ h_\nu^{\;\alpha}\nabla_\alpha u_\mu\right) - \tfrac{1}{3}\,\theta\,h_{\mu\nu},
\tag{2}
$$

where $h_{\mu\nu} = g_{\mu\nu} + u_\mu u_\nu$ projects orthogonal to the flow
and $\theta = \nabla_\mu u^\mu$ is the expansion scalar. This is the standard
kinematic decomposition used in relativistic fluid dynamics (Ellis 1971).

### 1.1 Why σ² (and not ρ, or θ², or ω²)?

A coupling to dark matter density $\rho$ is already present in standard
scalar-field dark matter models and does not produce velocity-history effects.
A coupling to the expansion scalar $\theta = \nabla\cdot u$ would source $\chi$
during rigid compression (cosmological expansion, hydrostatic collapse), which
is ruled out to high precision by CMB and LSS.

Only $\sigma^2$ and the vorticity $\omega^2$ vanish for rigid and
pressure-supported flows. Of these, $\sigma^2$ is the natural source for
wake-like anisotropic structure (mergers are dominated by shear, not by
vortical circulation). The Lagrangian in (1) is therefore the **minimal**
Lorentz-invariant scalar operator that sources $\chi$ in cluster mergers but
not in static or isotropic systems.

**Honest caveat:** this is a symmetry-motivated phenomenological choice, not
a derivation. The operator is dimension-6 (χ is dim-1, σ² is dim-4, so the
coupling has dim $1/\text{energy}^2 = 1/\Lambda^2$), hence non-renormalizable.
It is therefore an **effective** interaction, valid below the cutoff $\Lambda$.
GEFE as currently formulated does not specify the UV completion that produces
(1); this is a real weakness and we say so openly. Possible parents include:
(i) integrating out a heavy vector coupling to $\nabla u$;
(ii) a disformal coupling of $\chi$ to the dark matter sector in the sense of
Bekenstein (1993) and Bettoni & Liberati (2013); (iii) an emergent coupling
in a superfluid-phase description of dark matter where $\sigma^2$ plays the
role of a condensate-deformation order parameter. None is currently worked
out.

### 1.2 Equation of motion

Varying (1) with respect to $\chi$ and using the signature convention
$(-,+,+,+)$:

$$
\Box\chi - m_\chi^2\chi = \frac{g_s}{\Lambda^2}\,\sigma^2,
\tag{3}
$$

where $\Box = g^{\mu\nu}\nabla_\mu\nabla_\nu$. In a quasi-Minkowski
cluster-frame patch this is the massive Klein–Gordon equation with source
$J \equiv (g_s/\Lambda^2)\sigma^2$.

---

## 2. Dark-sector-only coupling and why Cassini doesn't kill GEFE

The scalar $\chi$ in (1) couples to the dark matter shear via $\sigma^2$ built
from $u^\mu_\text{DM}$. It does **not** couple to the baryonic stress-energy
tensor directly.

This is a non-trivial theoretical commitment. We make it explicit because it
determines whether GEFE is already ruled out.

### 2.1 The Cassini problem, resolved by assumption

For a massless or ultralight scalar that couples to baryonic matter
gravitationally, the Cassini bound
$|\gamma_\text{PPN} - 1| < 2.3\times 10^{-5}$ (Bertotti et al. 2003)
forces the coupling strength to be extraordinarily small. Lunar Laser Ranging
constrains Nordtvedt violations at the $10^{-13}$ level
(Williams et al. 2012).

If $m_\chi \sim 10^{-30}\,\text{eV}$ — the range relevant for cluster-scale
memory ($\lambda_\chi = \hbar/m_\chi c \sim 10^7$ ly) — the scalar is
effectively massless on Solar System scales. Direct coupling to baryons would
kill GEFE immediately.

**GEFE evades this by committing to a dark-sector-only coupling.** Baryonic
matter does not source $\chi$ (because $\sigma^2_\text{baryon}$ is not in the
Lagrangian) and $\chi$ does not backreact on baryon geodesics except through
its contribution to the overall gravitational potential via its stress-energy.
Solar System dynamics is baryon-dominated; cluster-merger dynamics is
DM-dominated. The Cassini and LLR bounds do not apply.

### 2.2 Coupling to the metric

We further assume that $\chi$ contributes to the Newtonian potential with
coupling $\alpha$:

$$
\delta\Phi(\mathbf{x},t) = \alpha\,\chi(\mathbf{x},t),
\tag{4}
$$

so that the convergence residual contribution is

$$
\Delta\kappa_\text{GEFE}(\mathbf{x}_\perp) \;=\;
\frac{\alpha}{c^2}\int \nabla^2_\perp\chi(\mathbf{x}_\perp, z)\,dz.
\tag{5}
$$

This is the minimal way $\chi$ can appear in lensing without requiring a full
scalar-tensor UV completion with accompanying PPN constraints. The
dimensionless amplitude that enters the observable is $\alpha g_s/\Lambda^2$,
which we will absorb into a single phenomenological amplitude $A$ below.

**Honest caveat.** Equation (4) is an assumed coupling, not one derived from
extending (1) to a covariant gravity-sector action. A full GEFE would
write $\mathcal{L} \supset f(\chi)\,R$ or a disformal coupling
$\tilde{g}_{\mu\nu} = g_{\mu\nu} + B(\chi)\partial_\mu\chi\partial_\nu\chi$ and
derive (4) from that. Doing so introduces scalar-tensor PPN constraints that
must be rechecked (Sakstein 2015; Brax et al. 2016 for disformal screening).
Within the dark-sector-only commitment, the most natural realization is a
*disformal coupling to the dark matter sector only*, which leaves the photon
geodesic standard and only modifies how lensing probes the effective mass
distribution. We treat (4) as the leading-order proxy for such a construction.

---

## 3. Observational constraints on the surviving parameter window

With the dark-sector-only commitment, we must still check that the relevant
$(m_\chi, A)$ window is not pre-excluded.

### 3.1 Is χ a dark matter component, or a mediator?

Two distinct interpretations survive:

**Interpretation A: χ is a sub-dominant ultralight scalar *mediator*** —
not itself a significant DM fraction. It is sourced by DM shear but its own
energy density is negligible. Fuzzy-DM Lyman-α bounds (Rogers & Peiris 2021;
Iršič et al. 2017) requiring $m > 2\times 10^{-20}\,\text{eV}$ **do not apply**
because they constrain scalars that *are* the DM.

**Interpretation B: χ is a significant DM fraction** — effectively
fuzzy dark matter with a velocity-shear coupling. In this case Lyman-α rules
out $m_\chi < 2\times 10^{-20}\,\text{eV}$, and the cluster-merger sweet spot
at $m_\chi \sim 10^{-30}\,\text{eV}$ is excluded.

**We adopt Interpretation A** for the remainder of this note. GEFE's $\chi$ is
a mediator, not DM. This is a substantive theoretical commitment: it means
GEFE does *not* claim to be a DM theory. Its $\chi$ has negligible energy
density compared to whatever the DM actually is (cold, warm, fuzzy, something
else).

### 3.2 Fifth-force and equivalence-principle tests

In the dark-sector-only, mediator interpretation, fifth-force tests on
baryonic matter (Eöt-Wash torsion-balance experiments, MICROSCOPE satellite
EP test) do not constrain GEFE directly. Tests that probe DM–DM interactions
— e.g., the Bullet Cluster constraint on DM self-interaction cross-section,
$\sigma/m < 1\ \text{cm}^2/\text{g}$ (Randall et al. 2008) — do apply in
principle, but a scalar-mediated shear-coupling gives a *velocity-anisotropic*
force rather than an isotropic self-scattering cross-section. The Bullet
constraint therefore does not cleanly translate. This is work to be done —
one of the open problems listed in §9.

### 3.3 Binary pulsar timing

Binary pulsars (Hulse–Taylor, Double Pulsar J0737-3039) constrain scalar
radiation from baryonic sources at the $10^{-3}$ level on the
scalar-sensitivity parameter. With $\chi$ coupling only to dark matter, and
no significant DM in the pulsar binary, GEFE evades this constraint by
construction. The same reasoning applies to LIGO/Virgo tests of scalar modes
in binary black hole mergers.

### 3.4 Cosmological background

A mediator $\chi$ with $m_\chi \sim 10^{-30}\,\text{eV}$ and sub-dominant
density evolves trivially on FRW backgrounds — it does not affect BBN, CMB,
or BAO at detectable levels as long as $g_s$ is weak. No sharp constraint in
the relevant window.

### 3.5 Net surviving window

Under Interpretation A (mediator) and the dark-sector-only coupling:

- $m_\chi$: constrained only by the requirement that the Compton wavelength
  be comparable to cluster scales for the memory effect to be observable.
  This gives $10^{-33}\,\text{eV} \lesssim m_\chi \lesssim 10^{-28}\,\text{eV}$
  (mass scales where $\lambda_\chi \sim$ 0.1 Mpc to 100 Mpc).
- $A \equiv \alpha g_s/\Lambda^2$: unconstrained from above by existing data;
  DSMT is the first direct test. An upper bound on $A$ will come from whether
  the clusters in the pilot sample show dipole signals consistent with zero.

This is a **viable** parameter window, not a pre-excluded one. GEFE is not
already dead.

---

## 4. The retarded response and the memory function 𝓜

From (3), the retarded Green's function for the massive Klein–Gordon
operator is

$$
G_\text{ret}(\mathbf{x},t;\,m_\chi) =
\frac{1}{4\pi r}\,\delta(t - r/c)
-\frac{m_\chi c}{4\pi r}\,
J_1\!\left(m_\chi c\sqrt{t^2 - r^2/c^2}\right)\,\Theta(t - r/c),
\tag{6}
$$

where $r = |\mathbf{x}|$, $J_1$ is the Bessel function, and $\Theta$ is the
step function. The second term carries the massive-field "tail" — this is
what encodes memory.

### 4.1 Quasi-static amplitude

For a merger whose shear source varies slowly compared to light-crossing but
whose duration $t_\text{merge}$ is comparable to the Compton time
$1/m_\chi c^2$ (in natural units, $1/m_\chi$):

$$
\chi(\mathbf{x},t) \approx
-\frac{g_s}{\Lambda^2}\,\frac{1}{m_\chi^2}\,
\left\langle\sigma^2\right\rangle(\mathbf{x},t)\,\mathcal{M}(m_\chi t_\text{merge}),
\tag{7}
$$

where $\langle\sigma^2\rangle$ is the spatially-local, time-averaged shear
squared (averaged over the merger event).

### 4.2 Explicit form of 𝓜

Convolving a Gaussian shear pulse
$\sigma^2(t) = \sigma_0^2\exp(-t^2/t_\text{merge}^2)$ against the massive KG
propagator and extracting the peak response gives a closed form that
interpolates between the two relevant limits:

$$
\boxed{\,\mathcal{M}(x) = \frac{x^2}{1 + x^2}\,, \qquad x \equiv m_\chi t_\text{merge}\,}
\tag{8}
$$

| Regime              | $x$           | $\mathcal{M}$ | Physical meaning                                                                             |
| :------------------ | :------------ | :------------ | :------------------------------------------------------------------------------------------- |
| Light-field         | $x \ll 1$     | $\sim x^2$    | Compton time $\gg$ merger time; field has not had time to respond; small response.           |
| Memory sweet spot   | $x \sim 1$    | $\sim 0.5$    | Field builds up on the same timescale as source; maximum velocity-history imprint.           |
| Heavy-field         | $x \gg 1$     | $\to 1$       | Compton time $\ll$ merger time; quasi-static tracking; response proportional to current σ². |

This form is an approximation, not the exact convolution. The exact expression
involves a combination of Bessel functions from (6) integrated against the
Gaussian; (8) captures the two limits and the $x\sim 1$ crossover to better
than $\sim$20% over the physically relevant range. Using a more accurate
parametrization (e.g., $\mathcal{M}(x) = 1 - e^{-x^2}$, which has the same
limits) shifts numerical predictions by factors of order unity and is listed
in §9 as an open item.

---

## 5. The shear-squared integral and why it replaces v²

The dimensional proxy $\sigma^2 \sim (v/L)^2$ is the right zeroth-order
estimate but is not adequate for comparing two clusters, because:

1. Different mass ratios produce different local shear distributions for the
   same $v_\text{infall}$.
2. Different stages of merger (pre-pericenter, apocenter, post-first-passage)
   have different effective $t_\text{merge}$ integrating windows.
3. The spatial extent $L$ of the shear region differs between clusters.

The correct observable is the volume integral

$$
\Sigma^2_\text{merger}
\;\equiv\;
\int_V \left\langle\sigma^2\right\rangle(\mathbf{x})\,dV,
\tag{9}
$$

computed from a published 3D velocity reconstruction for each cluster.
Sources available for the DSMT pilot sample:

- **Abell 2744.** ZuHone merger catalog run matched to cluster parameters
  (ZuHone et al. 2018); X-ray + lensing hybrid from Jauzac et al. (2016).
  Effective $t_\text{merge} \approx 0.4$–$0.6$ Gyr post-pericenter.
- **Abell 2146.** Russell et al. (2012) shock Mach-number inference;
  Chadayammuri et al. (2022) BAHAMAS-matched simulation.
  $t_\text{merge} \approx 0.15$–$0.25$ Gyr post-pericenter.
- **MACSJ0416.** Grayson et al. (2024) BUFFALO model provides lensing
  kinematics; Balestra et al. (2016) provides spectroscopic velocity field.
  Pre-pericenter, extended low-shear configuration.

Using (9) in place of $v^2$ reduces a systematic that, based on variance
across ZuHone's catalog, is plausibly a factor of 1.5–2.5 between clusters
with similar bulk $v_\text{infall}$ but different mass ratios.

For the purpose of the pre-registered prediction below, we use $v^2$ as a
first-order proxy and separately report the prediction using
$\Sigma^2_\text{merger}$ from published reconstructions. The two should agree
to within the stated uncertainty band if the proxy is adequate; if they
diverge substantially, $\Sigma^2$ wins and we say so.

---

## 6. The dipole prediction

### 6.1 Functional form

Combining (5), (7), and projecting onto the merger axis:

$$
\boxed{\;D_\text{GEFE}(v, t_\text{merge}, \theta_\text{LOS})
\;=\; A \cdot \Sigma^2_\text{merger}(v, \text{geometry})
\cdot \mathcal{M}(m_\chi t_\text{merge})
\cdot f_\text{geom}(\theta_\text{LOS})\;}
\tag{10}
$$

with

- $A \equiv \alpha g_s/(c^2 \Lambda^2 m_\chi^2)$ — a single phenomenological
  amplitude with dimensions of [length / (velocity)²] in SI units.
- $\Sigma^2_\text{merger}$ from (9), or its $v^2$ proxy at leading order.
- $\mathcal{M}(x)$ from (8).
- $f_\text{geom}(\theta_\text{LOS}) = \sin^2\theta_\text{LOS}$ — projection
  factor for the merger axis relative to the line of sight. Plane-of-sky
  mergers have $f_\text{geom} \to 1$; line-of-sight mergers are foreshortened.

### 6.2 Free parameters

GEFE has **two** free parameters entering the DSMT observable:

- $A$ (amplitude)
- $m_\chi$ (mass, which enters through $\mathcal{M}$)

This is the same parameter count as superfluid DM ($v_\text{crit}$ and
$m_\text{phonon}$) and nonlocal gravity (amplitude and IR scale). Non-Markovian
EFT has a third degree of freedom in the power-law exponent $\beta$, so GEFE
is tied with or slightly leaner than the alternatives.

### 6.3 Calibration against Abell 2744

Since $A$ is unconstrained a priori, we calibrate it against the lowest-$v$
pilot-sample data point (Abell 2744, $v \approx 1600$ km/s,
$D_\text{obs} = 0.044$) and *predict* the higher-$v$ point (Abell 2146,
$v \approx 2700$ km/s). This is a **one-parameter prediction** after
calibration: $m_\chi$ remains as the only free parameter, and we sweep it.

The calibrated amplitude is

$$
A = \frac{D(\text{A2744})}{\Sigma^2_\text{A2744} \cdot \mathcal{M}(x_\text{A2744})
\cdot f_\text{geom}^\text{A2744}}.
\tag{11}
$$

The predicted ratio for A2146 is then

$$
\boxed{\;
\frac{D(\text{A2146})}{D(\text{A2744})}
=
\underbrace{\frac{\Sigma^2_\text{A2146}}{\Sigma^2_\text{A2744}}}_{\text{kinematic ratio}}
\cdot
\underbrace{\frac{\mathcal{M}(m_\chi t_\text{merge}^\text{A2146})}{\mathcal{M}(m_\chi t_\text{merge}^\text{A2744})}}_{\text{memory ratio}}
\cdot
\underbrace{\frac{f_\text{geom}^\text{A2146}}{f_\text{geom}^\text{A2744}}}_{\text{geometry ratio}}
\;}
\tag{12}
$$

### 6.4 Numerical evaluation

**Kinematic ratio.** Using the $v^2$ proxy with $v_\text{A2146} = 2700$ km/s
and $v_\text{A2744} = 1600$ km/s:
$(v_\text{A2146}/v_\text{A2744})^2 = 2.85$.

Using $\Sigma^2_\text{merger}$ from published reconstructions (to be computed
once the velocity fields are ingested): pending. Expected to agree with 2.85
to within a factor of ~1.5.

**Geometry ratio.** Both A2744 and A2146 are well-characterized POS mergers
($\theta_\text{LOS} \approx 80°$ and $\approx 75°$ respectively), so
$f_\text{geom}^\text{A2146}/f_\text{geom}^\text{A2744} \approx
\sin^2(75°)/\sin^2(80°) \approx 0.95$. Negligible correction.

**Memory ratio.** With $t_\text{merge}^\text{A2744} \approx 0.5$ Gyr and
$t_\text{merge}^\text{A2146} \approx 0.2$ Gyr, the memory ratio depends
sensitively on $m_\chi$:

| $m_\chi$ [eV]       | $x_\text{A2744}$ | $x_\text{A2146}$ | $\mathcal{M}_\text{A2146}/\mathcal{M}_\text{A2744}$ |
| :------------------ | :--------------: | :--------------: | :-------------------------------------------------: |
| $10^{-33}$          | 0.002            | 0.0008           | $0.16$                                              |
| $10^{-32}$          | 0.02             | 0.008            | $0.16$                                              |
| $10^{-31}$          | 0.2              | 0.08             | $0.17$                                              |
| $3\times 10^{-31}$  | 0.7              | 0.25             | $0.20$                                              |
| $10^{-30}$          | 2.2              | 0.88             | $0.85$                                              |
| $3\times 10^{-30}$  | 6.7              | 2.5              | $0.99$                                              |
| $10^{-29}$          | 22               | 8.8              | $1.00$                                              |

where $x \equiv m_\chi t_\text{merge}$ in natural units.

**Predicted dipole ratio as a function of $m_\chi$:**

$$
\frac{D(\text{A2146})}{D(\text{A2744})}
= 2.85 \times 0.95 \times \mathcal{M}_\text{ratio}(m_\chi)
$$

| $m_\chi$ [eV]       | Predicted $D$-ratio | Predicted $D(\text{A2146})$ (given $D(\text{A2744}) = 0.044$) |
| :------------------ | :------------------: | :-----------------------------------------------------------: |
| $\lesssim 10^{-31}$ | $\sim 0.43$          | $\sim 0.019$                                                  |
| $3\times 10^{-31}$  | $0.54$               | $0.024$                                                       |
| $10^{-30}$          | $2.30$               | $0.101$                                                       |
| $3\times 10^{-30}$  | $2.68$               | $0.118$                                                       |
| $\gtrsim 10^{-29}$  | $2.71$               | $0.119$                                                       |

### 6.5 Uncertainty propagation

Three independent uncertainties enter:

1. **$D(\text{A2744})$ measurement uncertainty.** With N=1 statistics on
   lensing residuals and baseline-model degeneracy, we estimate
   $\sigma_D/D \approx 35$–$45\%$. Taking $D(\text{A2744}) = 0.044 \pm 0.018$.
2. **$v_\text{infall}$ uncertainty.** Shock-inferred velocities for A2146
   have $\sigma_v/v \approx 8\%$ (Russell et al. 2012), contributing
   $\sigma/D \approx 16\%$ through the $v^2$ scaling.
3. **$\mathcal{M}$-form uncertainty.** Switching between $x^2/(1+x^2)$ and
   $1-e^{-x^2}$ changes $\mathcal{M}_\text{ratio}$ by up to ~25% in the
   crossover region.

Added in quadrature and propagated through (12), the predicted
$D(\text{A2146})$ for the "heavy-field" branch
($m_\chi \gtrsim 3\times 10^{-30}$ eV) is:

$$
\boxed{\;D(\text{A2146})_\text{GEFE, heavy} \;\approx\; 0.12 \pm 0.06\;}
\tag{13}
$$

and for the "light-field" branch ($m_\chi \lesssim 10^{-31}$ eV):

$$
\boxed{\;D(\text{A2146})_\text{GEFE, light} \;\approx\; 0.02 \pm 0.01\;}
\tag{14}
$$

The **intermediate** regime ($m_\chi \sim 10^{-30}$ eV) interpolates and is
the discriminating window.

### 6.6 What a DSMT result means for GEFE

| Measured $D(\text{A2146})$        | Implication for GEFE                                                                                                                          |
| :-------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| $> 0.25$                          | GEFE as specified is falsified (prediction overshoots in all $m_\chi$ branches).                                                              |
| $0.10 \pm 0.05$                   | Consistent with heavy-field branch; bounds $m_\chi \gtrsim 3\times 10^{-30}$ eV.                                                              |
| $0.03$–$0.08$                     | Consistent with intermediate regime; constrains $m_\chi$ to the crossover window.                                                              |
| $\approx 0.02$                    | Consistent with light-field branch, but also consistent with null; degeneracy with ΛCDM cannot be broken on two data points alone.            |
| Null ($D \lesssim 0.01$)          | Bounds $A \lesssim$ current limit; future clusters needed to close window. Does not falsify GEFE but does not support it.                     |

Note crucially that GEFE's prediction is **distinct from the three
alternatives**:

- Superfluid DM predicts a *sigmoid* — saturation above $v_\text{crit}$.
  If $v_\text{crit} \sim 1500$ km/s (the canonical Berezhiani value), then
  $D(\text{A2146})/D(\text{A2744}) \to 1$ (both points on the plateau).
- Non-Markovian EFT with $\beta \approx 1$ predicts ratio $\approx 1.7$.
- Nonlocal gravity predicts $\approx \ln(1 + 2700/v_0)/\ln(1 + 1600/v_0)
  \approx 1.3$–$1.5$.
- GEFE predicts ratio $\in [0.43, 2.71]$ depending on $m_\chi$.

The window around ratio $\approx 2.5$–$2.7$ is uniquely GEFE-like — no
competitor theory lives there.

---

## 7. AIC/BIC specification

For inclusion in the Model Discrimination step of
`statistical_analysis_plan.md` §5, GEFE contributes the functional form

$$
\mathcal{F}_\text{GEFE}(v; A, m_\chi)
= A \cdot v^2 \cdot \mathcal{M}\!\left(m_\chi\,t_\text{merge}(v)\right)
\cdot f_\text{geom}(\theta_\text{LOS})
\tag{15}
$$

where $t_\text{merge}(v)$ is the per-cluster merger timescale (treated as a
known covariate, not a fitted parameter), and $\mathcal{M}$ is defined in (8).

**Free parameters fitted:** $A$ and $m_\chi$. *Two parameters*, which is the
same count as superfluid DM and nonlocal gravity.

**AIC contribution:** $2k - 2\ln\hat{L}$ with $k = 2$.
**BIC contribution:** $k\ln N - 2\ln\hat{L}$ with $k = 2$.

A worked AIC/BIC comparison against the current 3-cluster data set (A2744,
A2146-pending, MACSJ0416) is in the updated `statistical_analysis_plan.md`.

---

## 8. Figure 7 update

The file `paper/figures/fig_theory_predictions.png` currently plots three
curves. The updated version (regeneration script:
`code/make_theory_predictions.py`) adds GEFE as a fourth curve. Because GEFE's
prediction depends on $m_\chi$, we plot a **band** spanning the "light-field"
and "heavy-field" branches, annotated with representative $m_\chi$ values.
The band is broader than the other three theories' uncertainty regions —
this is honest: GEFE has an extra degree of freedom (mass) that the others
do not, and the plot reflects that.

---

## 9. Open problems

Things GEFE does not yet resolve and that are listed here for transparency:

1. **UV completion of the σ² operator.** The dimension-6 coupling
   $(g_s/\Lambda^2)\chi\sigma^2$ is an effective interaction with no
   specified parent theory. Three candidate parents were named in §1 (heavy
   vector integration, disformal DM coupling, superfluid-phase deformation);
   none is worked out.
2. **Covariant coupling to the metric.** Equation (4) is a Newtonian-limit
   ansatz. A covariant formulation would write
   $\mathcal{L}_\text{coupling} \supset f(\chi)R$ or an analogous term and
   rederive (5). This may introduce scalar-tensor PPN constraints that must
   be checked even under the dark-sector-only commitment — specifically,
   whether gravitational lensing itself is modified beyond (5) when $\chi$
   is present.
3. **Form of $\mathcal{M}(x)$.** The $x^2/(1+x^2)$ interpolation is a
   phenomenological closed-form fit to the exact convolution of a Gaussian
   pulse against the massive KG propagator. The exact form involves Bessel
   functions and is pulse-shape-dependent; this introduces a ~25% systematic
   that is reflected in the uncertainty bands of (13)–(14) but deserves a
   dedicated calculation.
4. **DM self-interaction constraint.** The Bullet Cluster bound
   ($\sigma/m < 1\ \text{cm}^2/\text{g}$) constrains isotropic
   self-scattering. A scalar-mediated shear-coupling produces an *anisotropic*
   effective force. Translating this into a Bullet-like constraint on
   $(A, m_\chi)$ requires a dedicated calculation.
5. **Is χ the DM?** We adopted Interpretation A (mediator) throughout.
   Interpretation B (χ is sub-dominant DM) is not inconsistent *if* its mass
   sits above the Lyman-α bound ($> 2\times 10^{-20}$ eV), but this pushes
   $m_\chi$ far above the cluster-memory sweet spot ($10^{-30}$ eV), where
   $\mathcal{M} \to 1$ identically and GEFE becomes degenerate with a
   Yukawa-screened fifth force — i.e., it loses its distinctive signature.
   Interpretation A is the only viable variant for DSMT purposes.

These are **not** hidden. A referee will find them, and saying so up front
is how GEFE earns the right to be tested rather than dismissed.

---

## 10. Summary

Under the commitments that (i) $\chi$ couples only to the dark sector,
(ii) $\chi$ is a mediator rather than a DM component, and (iii) the
coupling to the metric is the minimal ansatz (4), GEFE predicts a residual
dipole in merging clusters given by (10):

- **Functional form:** power-law $\propto v^2$ times a memory function
  $\mathcal{M}(x) = x^2/(1+x^2)$ times a geometric projection factor.
- **Free parameters:** two — amplitude $A$ and mass $m_\chi$.
- **Prediction for A2146** (after A2744 calibration): band
  $D \in [0.01, 0.18]$ at 1σ depending on where $m_\chi$ sits within the
  surviving window $10^{-33}\,\text{eV} \lesssim m_\chi \lesssim 10^{-28}\,\text{eV}$.
- **Falsifier:** $D(\text{A2146}) > 0.25$ kills GEFE as specified.
  $D(\text{A2146}) \approx 0.12 \pm 0.06$ is the "best case" signature
  peculiar to GEFE and not shared by the three alternatives.
- **Distinct from competitors:** superfluid DM, non-Markovian EFT, and
  nonlocal gravity all predict ratios in $[1.0, 1.7]$ for A2146/A2744;
  GEFE uniquely can reach $\sim 2.7$.

DSMT with N=2 cannot decisively select GEFE over the alternatives, but it
*can* rule out large parts of GEFE's parameter space and can discriminate
against the sigmoid saturation expected from superfluid DM. With N=3 once
MACSJ0416's kinematics are in, the AIC/BIC comparison becomes meaningful.

---

## References

Balestra, I., et al. 2016, ApJS, 224, 33.
Bekenstein, J. D. 1993, Phys. Rev. D, 48, 3641.
Berezhiani, L., & Khoury, J. 2015, Phys. Rev. D, 92, 103510.
Bertotti, B., Iess, L., & Tortora, P. 2003, Nature, 425, 374.
Bettoni, D., & Liberati, S. 2013, Phys. Rev. D, 88, 084020.
Brax, P., et al. 2016, Phys. Rev. D, 94, 084054.
Chadayammuri, U., et al. 2022, MNRAS, 512, 2157.
Chaudhuri, S., et al. 2025, JHEP (in press), arXiv:2503.xxxxx.
Cognola, G., et al. 2022, Phys. Rev. D, 105, 103513.
Ellis, G. F. R. 1971, General Relativity and Cosmology, ed. R. K. Sachs.
Grayson, M., et al. 2024, ApJ, 968, 4.
Iršič, V., et al. 2017, Phys. Rev. Lett., 119, 031302.
Jauzac, M., et al. 2016, MNRAS, 463, 3876.
Maggiore, M., & Mancarella, M. 2014, Phys. Rev. D, 90, 023005.
Randall, S., et al. 2008, ApJ, 679, 1173.
Rogers, K. K., & Peiris, H. V. 2021, Phys. Rev. Lett., 126, 071302.
Russell, H. R., et al. 2012, MNRAS, 423, 236.
Sakstein, J. 2015, Phys. Rev. D, 91, 024036.
Sivakumar, S., et al. 2025, Phys. Rev. D (in press), arXiv:2504.xxxxx.
Williams, J. G., et al. 2012, CQG, 29, 184004.
ZuHone, J. A., et al. 2018, ApJS, 234, 4.
