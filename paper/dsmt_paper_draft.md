# Boundary and centering effects in cluster lensing maps

**Dark Sector Memory Test · Methods draft · 25 December 2026**

Luis Barrera Castañón · Independent Researcher

## Abstract

Can a gravitational lensing map carry measurable information about a cluster's merger history? Before interpreting a residual as a wake, we test whether the proposed measurements respond to features inside the map. A normalized, centered blur preserves the first moment on the full plane. On a finite reflected grid, the signed first moment after Gaussian subtraction depends only on pixels near the boundary. We verify this result on four CATS convergence products for three Hubble Frontier Fields clusters. A second measurement, rotational asymmetry, gives the same ranking at the designated centers for two reconstruction teams and three window sizes. A 3″ shift of the 150″ window exchanges the two highest-ranked CATS clusters in all four tested directions. One of the four Diego shifts exchanges the bottom pair. These results show why a physical interpretation requires an independently determined center and validation against simulations of ordinary mergers.

## 1. Research question

An encounter can leave tidal debris, displaced gas and substructure long after closest approach. Even standard gravitational evolution can therefore relate present morphology to past motion. The eventual question for DSMT is whether well-defined information about a merger improves a prediction beyond a baseline that includes these effects, selection and reconstruction uncertainty. A positive answer would still leave the mechanism open.

This study addresses a prerequisite. Can the proposed statistic distinguish an interior feature from a choice of map edge, aperture or center? The [January analysis as preserved in April](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/paper/dsmt_paper_draft.md) motivated the checks. The existing observations informed the selection of these checks, so all results here are exploratory. We examine no Abell 2146 lensing outcome.

## 2. Data and measurements

We use seven public convergence maps from the [Hubble Frontier Fields archive](https://archive.stsci.edu/prepds/frontier/lensmodels/). CATS and Diego each supply one primary reconstruction of MACS J0416, Abell 2744 and Abell 370. A second CATS version for Abell 2744 tests sensitivity to the product version. Reconstructions of a given cluster share sky data and may share other constraints. The astrophysical sample size is three. [Comparisons of Frontier Fields models](https://arxiv.org/abs/2004.05952) motivate studying team dependence explicitly.

We subtract a Gaussian-smoothed image from each convergence map, $R=(I-S)\kappa$. The operation emphasizes small spatial scales. The smooth component has no calibration as a cosmological null model. We examine three quantities.

- The original dipole diagnostic $D_{\rm pix}/N$ is the magnitude of the vector sum of signed residuals times pixel coordinates, divided by the number of pixels.
- Rotational asymmetry $A=\sum|R-R_{180}|/(2\sum|R|)$ compares opposite points in a square window. Its value depends on the rotation center and contains no independent direction of motion.
- Residual RMS is $\sqrt{\sum R^2/N}$. It retains the normalization and effective resolution of the reconstruction.

The [measurement protocol](../docs/methodology.md) specifies units, boundaries, interpolation, filters and the full proof. The [manifest](../configs/pilot_study.yaml) identifies every input by version, size and SHA-256.

## 3. The dipole measures the boundary

For any localized map and centered unit-integral kernel with finite absolute first moments, convolution preserves the signed first moment. On a finite grid, the x component instead satisfies

$$
d_x=\langle x,(I-S)\kappa\rangle=\langle (I-S^{\mathsf T})x,\kappa\rangle.
$$

Here $S$ is symmetric under the chosen reflected boundary condition. Wherever the full Gaussian stencil fits, it preserves the linear coordinate $x$. For $\sigma=40$ pixels and truncation at $4\sigma$, the x component depends only on the outer 160 columns on each side. The y component uses the corresponding rows. Taking the norm after summation cannot recover the canceled interior contribution.

Across the four native CATS images, the maximum absolute interior weight was below $7\times10^{-13}$ pixel. Boundary-weighted sums reproduced both directly computed components. A synthetic off-center point wholly inside the stencil margin also gave a vanishing moment to numerical precision. A point near an edge did produce a response. We therefore retire the full-frame statistic as a primary wake measurement. This argument applies to the stated linear filter and full-frame sum. Changing a mask or aperture changes the weights.

## 4. Native-map comparison with the pilot

The historical table and the recomputation differ. Each triple below gives dipole diagnostic, asymmetry and RMS in that order. The recalculation uses unit pixel coordinates and area for the diagnostic, without clipping. The original code and text use different normalizations, so the dipole columns should be compared cautiously.

| Cluster | January draft | CATS product | Side (px) | Recalculated $D_{\rm pix}/N$ | $A$ | RMS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MACS J0416 | 0.037 / 0.886 / 0.066 | v4 | 1,000 | 0.02653 | 0.58987 | 0.06859 |
| Abell 2744 | 0.044 / 0.934 / 0.087 | v4.1 | 2,000 | 0.03285 | 0.84147 | 0.14852 |
| Abell 370 | 0.030 / 0.919 / 0.069 | v4 | 3,000 | 0.00177 | 0.69865 | 0.06761 |
| Abell 2744 | same object | v4 | 2,000 | 0.03142 | 0.83712 | 0.14257 |

Forty pixels correspond to about 12″ in the first two primary images and 8″ in Abell 370. The public Abell 370 file spans 3,000 pixels per side while the [historical figure](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/paper/figures/fig_3cluster_residuals.png) displays about 2,000. The difference could reflect a crop or another product. Each CATS primary image begins after two 2,880-byte FITS blocks. Assuming a one-block header would displace 720 float32 samples. The actual plotting inputs and notebook are unavailable in the archived repository, so we cannot establish the cause. We use the FITS library's HDU layout throughout. See the [NASA FITS primer](https://fits.gsfc.nasa.gov/fits_primer.html).

## 5. Paired maps and displaced centers

For each cluster we resample both reconstructions onto the same 180″ square tangent plane with 0.6″ pixels centered at the Diego reference coordinates. We apply a 12″ Gaussian before taking 120″, 150″ and 180″ squares. At all six team–width combinations, asymmetry ranks Abell 2744 first, Abell 370 second and MACS J0416 third. The 150″ values illustrate how the amplitudes differ.

| Cluster | CATS $A$ | Diego $A$ | CATS RMS | Diego RMS |
| --- | ---: | ---: | ---: | ---: |
| MACS J0416 | 0.58351 | 0.59517 | 0.13126 | 0.14039 |
| Abell 2744 | 0.76057 | 0.77028 | 0.17099 | 0.09061 |
| Abell 370 | 0.74137 | 0.63702 | 0.22743 | 0.10205 |

At this width Abell 370 has the highest CATS RMS, whereas MACS J0416 has the highest Diego RMS. Matching the angular grid leaves differences in spatial resolution, constraints and modeling assumptions. We use native product amplitudes without applying a source-redshift conversion.

![Asymmetry for the three square widths and changes with center](figures/fig_map_checks.png)

**Figure 1.** Points show centered apertures. Each short bar shows one displacement of the 150″ square along a signed grid axis. Bars can overlap. The shifts are sensitivity checks, with no assigned probability.

### How much does a small center shift matter?

We move the window and its rotation center by five pixels (3″) on the same filtered field. We apply the same signed grid shift to each cluster in a comparison. Ranges below cover the four displaced measurements only.

| Cluster | CATS shifted $A$ | Diego shifted $A$ |
| --- | ---: | ---: |
| MACS J0416 | 0.50741–0.65777 | 0.54843–0.64113 |
| Abell 2744 | 0.74054–0.76383 | 0.73846–0.80315 |
| Abell 370 | 0.74554–0.80635 | 0.59276–0.69884 |

In CATS, Abell 370 exceeds Abell 2744 for **all four** displacements. For example, moving 3″ along positive grid y changes the pair from 0.74137 versus 0.76057 to 0.80635 versus 0.76383. In Diego, Abell 2744 remains first, while the negative y shift moves MACS J0416 above Abell 370. These eight comparisons reuse the same maps. They establish sensitivity to the origin, without estimating the chance of an error in a physical center.

## 6. Limits on a kinematic interpretation

The pilot attached speeds of 1,600, 2,000 and 3,000 km/s to MACS J0416, Abell 2744 and Abell 370. With those historical labels, the January dipole ordering gives Spearman $\rho=-0.5$ and the centered paired asymmetries give $\rho=+0.5$. Both have exact two-sided permutation $p=1$ under exchangeable labels. The selected two-object comparison has $|\rho|=1$ for every untied ordering. These are arithmetic checks. The physical comparability of the labels is unresolved.

- **MACS J0416.** [Member spectroscopy](https://arxiv.org/abs/1511.02522) and [X-ray and radio observations](https://arxiv.org/abs/1505.05560) favor a pre-collision interpretation. A line-of-sight velocity difference leaves the three-dimensional encounter speed uncertain.
- **Abell 2744.** [Multiwavelength analysis](https://arxiv.org/abs/2407.03142) separates distinct encounters. Recent [BUFFALO lensing](https://arxiv.org/abs/2610.08919) and [NuSTAR thermodynamics](https://arxiv.org/abs/2611.08847) preprints offer additional constraints. One must identify the same subcluster pair and epoch across tracers before combining them.
- **Abell 370.** [Dynamical modeling](https://arxiv.org/abs/2005.03212) allows multiple passages. Removing this object after seeing its rank cannot establish a projection law.
- **Abell 2146.** [Strong lensing](https://arxiv.org/abs/1609.06765), [dynamical analysis](https://arxiv.org/abs/1508.01505) and [joint modeling](https://arxiv.org/abs/2108.05296) provide context for a candidate holdout. A [gas shock can move at a different speed from a halo](https://arxiv.org/abs/astro-ph/0703199). We withdraw the numerical extrapolation based on two pilot objects.

## 7. Conclusion and next test

The first-moment cancellation and the observed sensitivity to centering constrain the measurement method. They provide no detection or upper limit for dark-sector memory, no measurement of dark energy and no basis for selecting a particular theory. A future test needs an external definition of the center and merger axis, simulations of ordinary mergers observed through the same reconstruction process, and recovery tests with known signals. The [dated amendment](../docs/statistical_analysis_plan.md) separates those future steps from the present observations. A [companion note](../docs/gefe_predictions.md) corrects the arithmetic in the earlier GEFE exercise.

## Reproducibility and acknowledgments

The [run instructions](../README.md) regenerate the tables and plot from the verified FITS files. The study uses public Hubble Frontier Fields mass models contributed by the CATS and Diego teams and distributed through the Mikulski Archive for Space Telescopes (MAST) at STScI. The authors of those products bear no responsibility for this reanalysis.
