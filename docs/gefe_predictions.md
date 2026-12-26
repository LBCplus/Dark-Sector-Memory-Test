# GEFE companion note · arithmetic and assumptions

**Correction dated 25 December 2026**

The [April companion note](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/docs/gefe_predictions.md) introduced the Gravitational–Entropic Force Extension (GEFE) as a possible explanation for residual structure in merging clusters. It proposed a scalar response to dark-matter velocity shear. The note's numerical forecast for Abell 2146 and its exclusion rules are withdrawn. The measured full-frame moment is controlled by the boundary, and the connection between the proposed field and a lensing observable remains unresolved.

This correction evaluates the public formula on its own terms. The calculation has no Abell 2146 map input. It supplies neither a fit nor an observational constraint.

## 1. Repeating the numerical exercise

Write $E=m_\chi c^2$ in eV, $t$ in Gyr and $x=Et/\hbar$ with consistent units. The archived note used the interpolation $\mathcal M(x)=x^2/(1+x^2)$ and replaced a ratio of integrated shear terms by a squared speed ratio. Keeping those assumptions gives

$$
Q=\frac{D_2}{D_1}
=\left(\frac{2700}{v_1}\right)^2
\left(\frac{\sin 75^\circ}{\sin 80^\circ}\right)^2
\frac{\mathcal M(Et_2/\hbar)}{\mathcal M(Et_1/\hbar)}.
$$

The subscripts refer to Abell 2744 and Abell 2146, respectively. Both speeds are in km/s. The angles in this **historical formula** are measured from the line of sight. The geometry factor is approximately 0.962. We keep it fixed solely to compare inputs. A projection law for a new measurement would have to be derived independently.

Using Astropy constants, one Gyr divided by $\hbar$ is about $4.79444\times10^{31}$ inverse eV. At $10^{-30}$ eV and 0.50 / 0.20 Gyr, the arguments are 23.972 and 9.589. The response ratio is 0.991. The reduced Compton wavelength $\hbar c/E$ is 6.395 Mpc. Over the illustrative range $10^{-33}$ to $10^{-28}$ eV this length runs from 6,395 to 0.06395 Mpc. The large range makes spatial gradients and source size important to check. The interpolation increases monotonically for positive argument and reaches one half at $x=1$.

The April note assigned 1,600 km/s to Abell 2744. The pilot table used that label for MACS J0416 and assigned 2,000 km/s to Abell 2744. The old configuration also used times different from those in the note. The three calculations below retain the historical factor 0.044 to expose the numerical change. That factor is an unverified pilot value.

| $E$ in eV | $0.044Q$ at 1,600 and 0.50 / 0.20 Gyr | At 2,000 and 0.50 / 0.20 | At 2,000 and 0.55 / 0.15 |
| --- | ---: | ---: | ---: |
| $10^{-33}$ | 0.01930 | 0.01235 | 0.00574 |
| $10^{-31}$ | 0.06779 | 0.04338 | 0.03008 |
| $3\times10^{-31}$ | 0.10962 | 0.07016 | 0.06452 |
| $10^{-30}$ | 0.11945 | 0.07645 | 0.07579 |

At $3\times10^{-31}$ eV the earlier table reported 0.024. Correcting the time conversion and using the printed geometry gives 0.10962 with the note's original speed and times. Changing only the reference speed reduces the result by 36%. The remaining input of 2,700 km/s represents a shock proxy. [Shock and halo speeds can differ](https://arxiv.org/abs/astro-ph/0703199). None of the columns is a preferred estimate.

![Ratios from the same interpolation under three choices of speed and time](../paper/figures/fig_gefe_sensitivity.png)

**Figure 1.** The curves show $Q$ before multiplication by 0.044. The legend gives $v_1$ and $t_1/t_2$ as a pair of times. The separation reflects choices of inputs. The [calculation script](../code/make_theory_predictions.py) generates the figure and all nine tabulated mass energies.

## 2. Derivation checks

Equation numbers below refer to the [archived note](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/docs/gefe_predictions.md).

| Step | Unresolved issue | Requirement for a prediction |
| --- | --- | --- |
| Action and equation of motion, (1)–(3) | With signature $(-,+,+,+)$ the printed positive kinetic term gives the wrong sign for the stated equation. In four natural-unit dimensions, $[\chi]=1$, $[\nabla u]=1$ for dimensionless four-velocity, so $[\chi\sigma^2]=3$. Its coefficient must have mass dimension +1. The printed dimensionless coupling divided by a squared mass has dimension −2. | Fix the kinetic sign, source convention, dimensions and normalization together. Check the variation and stress tensor. |
| Metric and lensing, (5) | An assumed dark-sector coupling alone leaves the metric response undetermined. With physical lengths the printed line-of-sight projection lacks a distance factor. | Derive both metric potentials, their combination for light propagation and the lens–source distance weighting. Specify physical or angular derivatives. See the [thin-lens formalism](https://ned.ipac.caltech.edu/level5/Sept17/Kneib/Kneib2.html). |
| Retarded response, (6)–(8) | For a massive scalar in flat 3+1 spacetime the interior tail is proportional to $mJ_1(m\tau)/\tau$ with $\tau=\sqrt{t^2-r^2}$ in natural units. The archived radial denominator differs. See [Lienert and Tumulka, Table 1](https://arxiv.org/pdf/1805.06348#page=4). | Solve for a finite spatial source with a specified time profile. Distinguish pulse duration from time since passage. Establish any approximation error for $\mathcal M$. |
| Shear and projection, (9)–(12) | A volume integral of squared velocity gradients and a squared speed have different dimensions. An integrated source strength alone supplies no signed image moment. | Specify the smoothing of multistream velocities and the spatial response. Propagate the image through the exact same reconstruction, aperture and filter used on the observations. |

For a localized projected potential, integrating a coordinate times its transverse Laplacian over the plane also reduces to boundary terms by integration by parts. A nonzero integrated source amplitude therefore cannot be taken as evidence for a nonzero signed residual moment. The [filter calculation](methodology.md) supplies a second, independent reason to reconsider the observable.

## 3. What remains open

The original discussion of a mediator, possible coupling restrictions, cosmological evolution and observational constraints is preserved in the April record. No allowed parameter window has been established here. Claims about fifth forces, stability or cosmological viability require a consistent action and independent tests of its consequences.

A comparison with standard mergers, [superfluid models](https://doi.org/10.1103/PhysRevD.92.103510), [condensate simulations](https://arxiv.org/abs/2501.13689), [non-Markovian field theory](https://arxiv.org/abs/2509.22293) or [nonlocal gravity](https://arxiv.org/abs/1402.0448) requires predictions for the same measured quantity. The cited work provides motivation. We assign no numerical bands or model preferences from it. The [analysis amendment](statistical_analysis_plan.md) defines the required controls.
