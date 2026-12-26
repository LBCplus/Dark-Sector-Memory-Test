# Dark Sector Memory Test: Boundary effects, reconstruction dependence and rotational asymmetry in six gravitational lensing clusters

**Luis Barrera Castañón** · Independent Researcher

Methods preprint · Version 2.0.0 · 25 December 2026 · Not peer reviewed

## Abstract

We ask whether two proposed measurements of galaxy cluster morphology can distinguish structure inside a gravitational lensing map from the effects of its boundary and center. A centered, normalized blur preserves the signed first moment on the full plane. For a reflected, truncated Gaussian on a finite grid, the first moment of the residual depends only on edge pixels. We verify the identity on 13 convergence maps of the six Hubble Frontier Fields clusters. We then compare rotational asymmetry in paired CATS and Diego reconstructions. At fixed reference centers the two teams rank the six clusters similarly, with Spearman correlations of 0.943, 0.943 and 1.000 for square widths of 120″, 150″ and 180″. Translating the 150″ window and rotation center by 3″ along four grid directions gives correlations from 0.371 to 0.829. These exploratory results demonstrate that the boundary can determine a moment and that center selection can change the comparison between reconstructions. Neither statistic establishes a physical wake.

**Keywords** · gravitational lensing, galaxy clusters, image analysis, Hubble Frontier Fields

## 1. Research question

The Dark Sector Memory Test (DSMT) asks whether a cluster’s merger history improves predictions of its present lensing morphology beyond ordinary structure formation. Tidal debris, gas displacement and substructure can already encode past encounters. Before attributing a residual to an additional mechanism, we need to understand what the measurement responds to.

The Frontier Fields survey [1, 2] provides a useful control. Multiple teams reconstructed the same clusters with different methods and partly shared constraints [3–6]. By holding the sky footprint fixed, we can compare the effect of reconstruction and measurement choices on the same six systems.

The original DSMT pilot considered three clusters and selected a geometry split after inspection [8]. Here we broaden the methods comparison to the complete six-cluster survey. We report all seven window settings. No velocity labels enter the six-cluster analysis. Abell 2146 remains outside the study.

## 2. Cancellation of the signed first moment

Write κ for convergence, S for smoothing, and R = κ − Sκ for the residual. On the full plane let S be convolution with a kernel G of unit integral and zero first moment. Assume the kernel and map are absolutely integrable and have finite absolute first moments. With x = u + v, the first moment of their convolution separates into two terms.

$$
\int x(G*\kappa)(x)\,d^2x = \left(\int G\right)\left(\int u\kappa(u)\,d^2u\right) + \left(\int vG(v)\,d^2v\right)\left(\int\kappa\right).
$$

The second term is zero. The first equals the moment of the input, so the signed moment of R vanishes even for an asymmetric feature. Taking the norm after summation or dividing by pixel count leaves the cancellation intact.

### 2.1 The finite grid

On a rectangular image let x denote the column coordinate repeated over rows. The inner product is a sum over the entire image. The exact identity for a linear filter is

$$
d_x = \langle x,(I-S)\kappa\rangle = \langle (I-S^{\mathsf T})x,\kappa\rangle.
$$

For the separable, symmetric Gaussian with half-sample reflection used here, the filter equals its transpose. The stencil preserves a linear coordinate wherever it fits inside the map. With σ = 20 pixels and truncation at 4σ, only the first and last 80 columns carry x weights. Rows play the same role for y. A mask or a measurement window W replaces x by Wx and changes the boundary in this argument.

![Signed first-moment weight across the common 300-pixel field](figures/fig_boundary_response.png)

**Figure 1.** The x response of a unit point is independent of its row. Columns 80 through 219 have zero weight up to rounding. A feature wholly within the two-dimensional interior can have a vanishing vector moment even when displaced from the center.

### 2.2 Numerical check

Across all 13 aligned fields, the largest absolute interior weight was 2.14 × 10⁻¹⁴ pixel or less. Direct component sums and independent boundary-weighted sums agreed within 1.6 × 10⁻¹⁰ in pixel-sum units. The same identity held within 5 × 10⁻⁹ on seven native CATS products at σ = 40 pixels. These are numerical tolerances on this run, separate from astrophysical uncertainty.

## 3. Matched measurements

### 3.1 Archive products and coordinates

For each field we use one CATS map and one Diego v4.1 map from MAST [2]. We also process CATS v4 for Abell 2744 as a version check. The manifest records byte counts and SHA-256 digests for the 13 FITS images. We read the complete primary image as float64, retain finite amplitudes without clipping and reject missing coverage. We apply no source-redshift scaling.

**Table 1.** The Diego reference coordinates define the common tangent-plane origin. The last two columns give centered rotational asymmetry at 150″. Only primary maps enter the comparison.

| Cluster | CATS | RA (deg) | Dec (deg) | A, CATS | A, Diego |
| --- | --- | ---: | ---: | ---: | ---: |
| Abell 2744 | v4.1 | 3.587485 | −30.389517 | 0.76057 | 0.77028 |
| Abell 370 | v4 | 39.969714 | −1.571906 | 0.74137 | 0.63702 |
| Abell S1063 | v4 | 342.183220 | −44.530881 | 0.30025 | 0.46355 |
| MACS J0416 | v4 | 64.036740 | −24.074110 | 0.58351 | 0.59517 |
| MACS J0717 | v4 | 109.389250 | 37.751425 | 0.73540 | 0.72407 |
| MACS J1149 | v4 | 177.398760 | 22.398529 | 0.54031 | 0.57000 |

### 3.2 Resampling and filtering

We interpolate each reconstruction bilinearly onto a 300 × 300 tangent-plane grid with 0.6″ pixels. Increasing x points toward decreasing right ascension and increasing y toward increasing declination. The reference pixel is (150.5, 150.5) in FITS coordinates. The selected origin is reproducible but carries no physical interpretation as a mass or galaxy center.

We subtract a reflected Gaussian blur of σ = 12″ on the whole 180″ field before extracting any square. The three centered windows span 200, 250 and 300 pixels. For the 250-pixel square we also shift the window and its rotation center together by five pixels along each signed axis, retaining the same filtered field. This changes both the pixels included and their partners under rotation.

### 3.3 Rotational asymmetry

Following the rotational comparison used in morphology studies [7], we define a normalized statistic on signed residuals in each square. The rotation is about the square’s geometric center.

$$
A = \frac{\sum_W |R - R_{180}|}{2\sum_W |R|}.
$$

For nonzero support the triangle inequality gives 0 ≤ A ≤ 1. We reject zero support. A common positive scale factor cancels. A high value may reflect displaced structure or opposite signs in paired pixels. It does not specify a direction of motion.

## 4. How centering changes rank agreement

The 13 maps yield 91 measurements. We pair the 12 primary maps by cluster and setting, giving 42 comparisons. For each setting we rank the six clusters separately within each team and compute Spearman’s ρ across the two rank lists. We also compute the median absolute team difference in A. These summaries measure different properties.

![Paired asymmetry scores and rank sensitivity across seven window settings](figures/fig_six_clusters.png)

**Figure 2.** Panel A connects the two reconstructions of each cluster. In panel B, diamonds denote reference centers and circles denote displaced centers. The gray segments span the minimum to maximum correlations obtained by omitting one cluster at a time. They show dependence on individual systems and have no confidence-level interpretation.

**Table 2.** Each shift is common to all six clusters in the indicated grid direction. The last column is the range over six five-cluster comparisons.

| Width | Shift | Team ρ | Median absolute gap | Omit-one range |
| --- | --- | ---: | ---: | ---: |
| 120″ | Centered | 0.943 | 0.01388 | 0.90 to 1.00 |
| 150″ | Centered | 0.943 | 0.02067 | 0.90 to 1.00 |
| 180″ | Centered | 1.000 | 0.05002 | 1.00 to 1.00 |
| 150″ | +3″ x | 0.829 | 0.03914 | 0.70 to 1.00 |
| 150″ | −3″ x | 0.771 | 0.01451 | 0.60 to 0.90 |
| 150″ | +3″ y | 0.771 | 0.05335 | 0.60 to 0.90 |
| 150″ | −3″ y | 0.371 | 0.01540 | −0.10 to 0.90 |

At 180″ the ordering agrees exactly even though the median absolute gap is more than twice that at 150″. At the 150″ reference center, Abell S1063 has the largest gap, 0.16330. Its score remains the smallest in both reconstructions.

## 5. Interpretation and limitations

### 5.1 Why a small median gap can accompany different ranks

Under the −3″ y shift, the median gap is only 0.01540, yet the team correlation falls to 0.371. Abell 370 changes from first in CATS to fifth in Diego, while Abell S1063 remains last in both. Omitting Abell 370 raises the correlation to 0.90. Omitting Abell S1063 lowers it to −0.10. In that CATS setting, Abell 370 and MACS J0717 differ by just 0.00023 in A. Small changes can move an object several ranks when the scores are close.

The same-team version check has a more limited effect at the reference center. For Abell 2744, the 150″ CATS value is 0.76296 in v4 and 0.76057 in v4.1. One such comparison cannot bound model uncertainty for the other fields.

### 5.2 Limits on inference

The archive contains multiple products for the same sky. Different teams may use overlapping observational constraints. Resampling aligns angles and pixels while preserving differences in effective resolution, prior assumptions and correlated reconstruction errors. The common angle also corresponds to different physical lengths at different redshifts. The nominal window displacements have no assigned probability distribution.

The seven settings reuse six systems. The three additional clusters broaden an exploratory comparison after the original pilot. They do not constitute a blinded replication. We do not infer population correlations, a projection law, a dark-sector detection or an exclusion limit from these measurements. The earlier two-cluster extrapolation is withdrawn [8].

### 5.3 A future test

A physical comparison would require an externally estimated center and signed motion axis, a fixed physical aperture and a measurement with demonstrable response to interior structure. Ordinary merger simulations should pass through the same projection, selection, reconstruction and filtering operations. Randomized axes, null maps and known injections can then measure false alarms, bias and recovery. Freeze the prediction, test statistic and uncertainty model before examining a new system.

## 6. Conclusion

A centered Gaussian subtraction can remove the interior contribution to a full-field signed moment by construction. Rotational asymmetry retains information about structure but depends on centering and reconstruction choices. We recommend reporting both the score differences and the sensitivity of the ranks before attempting a kinematic interpretation.

## Data, software and acknowledgments

The [DSMT repository](https://github.com/LBCplus/Dark-Sector-Memory-Test) contains the source code, input manifest, reference CSV files, tests and measurement protocol. Version 2.0.0 uses Python 3.14.3, NumPy 2.4.4, SciPy 1.17.1, Astropy 7.2.0, Matplotlib 3.10.8 and PyYAML 6.0.3. The run instructions regenerate both figures and the numerical tables. The observations are available from MAST [2].

We used the CATS (PIs Natarajan and Kneib) and Diego models obtained from the Mikulski Archive for Space Telescopes (MAST). We acknowledge the wider Frontier Fields modeling effort, including Bradač, Merten and Zitrin, Sharon, Williams, Keeton, Bernstein and the GLAFIC group. The Hubble Space Telescope Frontier Fields program at the Space Telescope Science Institute (STScI) provided part of the funding for lens modeling. The Association of Universities for Research in Astronomy, Inc. operates STScI for NASA under contract NAS 5-26555. The archive lists team credits and the contributing observations [2].

**Research transparency.** AI assistance was used for software development, numerical checks, literature searches, drafting and figure preparation. This exploratory preprint has not undergone peer review. The theoretical companion note is separate from the observational analysis.

## References

[1] Lotz, J. M., et al. [The Frontier Fields: Survey Design](https://arxiv.org/abs/1605.06567). arXiv:1605.06567.

[2] Space Telescope Science Institute. [Hubble Frontier Fields lens models, team credits and input catalogs](https://archive.stsci.edu/prepds/frontier/lensmodels/). MAST. Products v4 and v4.1.

[3] Mahler, G., et al. [Strong lensing analysis of Abell 2744 with MUSE and Hubble Frontier Fields images](https://doi.org/10.1093/mnras/stx1971). MNRAS. doi:10.1093/mnras/stx1971.

[4] Diego, J. M., et al. [Free-form lensing of MACS J0416.1−2403](https://doi.org/10.1093/mnras/stu2660). MNRAS. doi:10.1093/mnras/stu2660.

[5] Vega-Ferrero, J., Diego, J. M., and Bernstein, G. M. [Probability of magnification in the Hubble Frontier Fields clusters](https://doi.org/10.1093/mnras/stz1217). MNRAS. doi:10.1093/mnras/stz1217.

[6] Raney, C. A., Keeton, C. R., Brennan, S., and Fan, H. [Systematic vs. statistical uncertainties in masses and magnifications of the Hubble Frontier Fields](https://doi.org/10.1093/mnras/staa921). MNRAS. doi:10.1093/mnras/staa921.

[7] Conselice, C. J., Bershady, M. A., and Jangren, A. [The asymmetry of galaxies](https://doi.org/10.1086/308300). ApJ. doi:10.1086/308300.

[8] Barrera Castañón, L. [DSMT three-cluster methods draft and pilot correction](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/c9ac4b4df9604243e900f54342bc3b98289c771d/paper/dsmt_paper_draft.md). GitHub revision c9ac4b4, 25 December 2026.
