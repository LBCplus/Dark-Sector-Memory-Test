# Measurement protocol

Updated 25 December 2026. This document describes the calculations in the [methods manuscript](../paper/dsmt_paper.md). The [earlier protocol](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/docs/methodology.md) is retained for comparison.

## Input selection

The [manifest](../configs/pilot_study.yaml) is the sole configuration for this analysis. Each row names one uncompressed `kappa.fits` image from the [Frontier Fields archive](https://archive.stsci.edu/prepds/frontier/lensmodels/). The loader verifies the entire file, reads the primary HDU through Astropy, retains its world coordinate system (WCS) and casts the image to float64. It rejects nonfinite data and incomplete sky coverage. We retain all finite values, including those above 10. The analysis uses no masks, clipping, inpainting, redshift conversion or peak normalization.

| Cluster | CATS | Diego | Grid center RA, Dec (degrees) |
| --- | --- | --- | --- |
| MACS J0416 | v4 | v4.1 | 64.036740, −24.074110 |
| Abell 2744 | v4.1 | v4.1 | 3.5874847, −30.389517 |
| Abell 370 | v4 | v4.1 | 39.969714, −1.5719062 |
| Abell S1063 | v4 | v4.1 | 342.183220, −44.530881 |
| MACS J0717 | v4 | v4.1 | 109.389250, 37.751425 |
| MACS J1149 | v4 | v4.1 | 177.398760, 22.398529 |

The CATS v4 Abell 2744 file serves only as a version check and a numerical diagnostic. Each of the 13 maps is processed at all seven settings, with 12 primary maps used for cross-team statistics. The Diego reference coordinates define a reproducible common origin for each pair. They carry no assumption about a physical center, subcluster position or direction of motion.

## Full native grids

Let $S$ be the separable SciPy Gaussian filter with `mode="reflect"` and `truncate=4.0`. Subtract the smoothed convergence from the original to form $R=(I-S)\kappa$. For comparison with the January pilot, use $\sigma=40$ native pixels, about 8″ for Abell 370 and Abell S1063, 32″ for MACS J0717 and 12″ for the others. Smoothing suppresses small-scale structure in the **smoothed image**. Subtraction emphasizes that structure in the **residual**. The residual also retains noise and features introduced by the lens model.

Let $N$ count pixels, $x_j=j-n_x/2$ and $y_i=i-n_y/2$ with zero-indexed columns and rows. Define

$$
d_x=\sum_{ij}x_j R_{ij},\qquad d_y=\sum_{ij}y_i R_{ij},\qquad D_{\rm pix}/N=\sqrt{d_x^2+d_y^2}/N.
$$

This diagnostic uses pixel coordinates and unit pixel area. For square pixels of width $s$ arcsec, the unnormalized angular integral is $s^3\sqrt{d_x^2+d_y^2}$ in arcsec³. The factor combines one coordinate and two dimensions of area. The archived draft divided by pixel count, while the original function returned the unnormalized integral. The precise normalization of the January table is uncertain.

### Why the signed first moment cancels

Assume both the map and kernel are integrable with finite absolute first moments. Substituting $x=u+v$ in the convolution integral gives

$$
\int x(G*\kappa)(x)\,d^2x
=\left(\int G\right)\left(\int u\kappa(u)\,d^2u\right)
+\left(\int vG(v)\,d^2v\right)\left(\int\kappa\right).
$$

For a centered, unit-integral kernel the second term vanishes and the first equals the original moment. Thus $\int xR(x)\,d^2x=0$ even for strongly asymmetric input. Taking the norm after summing leaves the cancellation intact.

On a finite grid the corresponding exact identity is

$$
\langle x,(I-S)\kappa\rangle=\langle x-S^{\mathsf T}x,\kappa\rangle.
$$

For this reflected symmetric filter, $S^{\mathsf T}=S$. A symmetric stencil preserves linear coordinates wherever the full kernel fits. With radius 160 pixels, only the outer 160 columns on either side contribute to the x component, and the analogous rows to the y component, up to rounding. The program checks both components against the one-dimensional boundary weights and requires the absolute interior weights to be below $10^{-9}$ pixel. A mask or a post-filter window replaces $x$ by $Wx$ in the identity. Moving or introducing a boundary can change the moment.

## Paired sky measurements

1. Construct a 300 × 300 tangent-plane grid at the Diego `CRVAL` for each cluster. Set `CRPIX` to (150.5, 150.5), the pixel increments to (−0.6″, +0.6″), and axes to RA–TAN and Dec–TAN. Use zero-based arguments for Astropy's pixel transformations.
2. Convert grid pixels to sky coordinates, then to each input's pixels. Bilinearly interpolate with `map_coordinates` in row, column order. Require every sample to lie inside the source map.
3. Apply the reflected Gaussian once on the entire 180″ field with $\sigma=12$″ (20 pixels). Extract centered squares of widths 120″, 150″ and 180″ **after** subtraction. The outer filter boundary can influence all three windows.
4. For the 150″ square also move the window and its rotation center together by five pixels along each signed axis. Keep the filtered field fixed. Positive grid x points toward decreasing RA, positive y toward increasing Dec. These offsets probe sensitivity, without a probability model for center error.
5. In each square $W$, rotate the subarray 180° about its geometric center and compute

$$
A=\frac{\sum_W |R-R_{180}|}{2\sum_W|R|},\qquad
{\rm RMS}=\sqrt{\frac{1}{N_W}\sum_W R^2}.
$$

The triangle inequality gives $0\le A\le1$ for nonzero support. Zero support is undefined and raises an error. Multiplication by a common positive factor cancels in $A$ but rescales RMS. Opposite signed deviations and displaced peaks can both produce large asymmetry. The statistic carries no direction of motion.

## What is matched

The two maps of each object share a sky footprint, angular sampling, rotation center and filter. Their effective resolution, modeling priors, correlated errors and available lens constraints can still differ. Angular matching across clusters does not fix a common physical scale. A version difference, a team difference and an aperture difference each probe a choice in the analysis. None increases the cluster count.

## Cross-team comparison

Pair primary rows by cluster, square width and signed offset. For each of the seven settings, compute Spearman correlation of the two lists of six asymmetries using average ranks for ties. Compute the median of the six absolute score differences. Repeat the correlation after omitting each of the six systems in turn and record the minimum and maximum. These ranges are sensitivity diagnostics. They are distinct from confidence intervals. The shifted cases move both the window and its rotation center, so they do not isolate those effects.

The diagnostic boundary check uses σ = 20 pixels on every common sky grid (80-pixel margins), and σ = 40 pixels on the seven native CATS grids (160-pixel margins). The absolute tolerance on either direct-minus-weighted component is 10⁻⁶ pixel-sum units. The checked fields are the whole grids before extracting windows. The [reference tables](../paper/tables/) include the numerical differences for each image.

See the [analysis amendment](statistical_analysis_plan.md) for the limits on interpretation and the criteria for a future test.
