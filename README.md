# Dark Sector Memory Test

**Boundary effects, reconstruction dependence and rotational asymmetry in six gravitational lensing clusters**

[Luis Barrera Castañón](CITATION.cff) · Independent Researcher · Methods preprint · v2.0.0 · 25 December 2026

[Read the PDF](paper/DSMT-six-clusters-v2.0.0.pdf) · [Manuscript](paper/dsmt_paper.md) · [Reference tables](paper/tables/) · [Methods](docs/methodology.md) · [Analysis plan](docs/statistical_analysis_plan.md)

## What can a lensing map tell us about a cluster’s past?

Before interpreting a residual as a merger wake, we checked how much the measurement depends on where the image ends and where the observer puts the center. The analysis uses **13 public convergence maps covering all six Hubble Frontier Fields clusters**. Two teams supply the primary maps. A second CATS reconstruction of Abell 2744 checks version dependence.

- **The map boundary controls the original signed moment.** Subtracting a centered Gaussian blur cancels the first moment of an isolated interior feature. The finite-grid identity is verified on all 13 common sky grids.
- **The rotation center changes the comparison.** In a centered 150″ square the two teams’ rankings have a Spearman correlation of 0.943. Moving each window and its rotation center 3″ gives correlations from 0.371 to 0.829 across four directions.
- **Rank agreement and score agreement differ.** In the 180″ square, rankings agree exactly while the median absolute difference in asymmetry is 0.05002.

![Scores for six clusters and the effect of centering on rank agreement](paper/figures/fig_six_clusters.png)

Gray segments span the correlations obtained by omitting one cluster at a time. The seven settings reuse the same six clusters. These are exploratory measurement checks. The study establishes neither a physical wake nor a dark-sector detection or limit. Abell 2146 remains outside the analysis.

## Reproduce the paper

From the repository root, use Python 3.14 and the pinned scientific packages. The reference run used Python 3.14.3.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s code -v
python code/download_and_analyze.py --summary
python code/download_and_analyze.py --download --analyze
```

The [manifest](configs/pilot_study.yaml) specifies 13 uncompressed FITS files (95,385,600 bytes in total). The program verifies file size and SHA-256 before analysis and refuses to overwrite a mismatched file. With local copies, use `--analyze --data-dir /path/to/maps`. Outputs go to `results/` unless `--output-dir` is set. Rerunning replaces the named outputs there. Raw FITS files are distributed by MAST.

| Output | Contents |
| --- | --- |
| `inputs.csv` | Verified products, archive URLs, release versions, sizes and hashes |
| [native.csv](paper/tables/native.csv) | Native-grid checks for seven CATS maps |
| [boundaries.csv](paper/tables/boundaries.csv) | Signed moments and errors on 13 aligned fields |
| [measurements.csv](paper/tables/measurements.csv) | 91 centered and displaced measurements including the alternate map |
| [pairs.csv](paper/tables/pairs.csv) | 42 primary CATS–Diego pairs |
| [sensitivity.csv](paper/tables/sensitivity.csv) | Seven rank correlations, median absolute differences and omission ranges |
| [legacy_ranks.csv](paper/tables/legacy_ranks.csv) | Historical three-cluster velocity labels only |
| [Boundary response](paper/figures/fig_boundary_response.png) and [six-cluster comparison](paper/figures/fig_six_clusters.png) | Figures 1 and 2 |

Floating-point roundoff can differ across platforms. The [protocol](docs/methodology.md) specifies image coordinates, thresholds and units. The prior `matched.csv` and `shifted.csv` now share one table, `measurements.csv`. Select zero offsets for centered windows and filter on `role=primary` for the cross-team analysis.

## Scope and history

The [three-cluster correction](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/c9ac4b4df9604243e900f54342bc3b98289c771d/paper/dsmt_paper_draft.md) and [April snapshot](https://github.com/LBCplus/Dark-Sector-Memory-Test/tree/9bdf1ea9251781a3826d07b4807d1109453f0526) preserve earlier findings. The January table could not be reproduced as written. The two figures linked in the output table above are the figures for this paper. Other PNGs are from historical or separate analyses.

The [GEFE arithmetic audit](docs/gefe_predictions.md) is a separate sensitivity exercise. Run `python code/make_theory_predictions.py` to reproduce it. The standalone `code/dsmt_analysis.py` demonstration uses synthetic inputs.

## Citation and data credits

Use [CITATION.cff](CITATION.cff) for the software. Cite the [MAST archive and applicable Frontier Fields teams](https://archive.stsci.edu/prepds/frontier/lensmodels/) separately. See the [paper’s references](paper/dsmt_paper.md#references) for the lensing analyses.

We used the CATS (PIs Natarajan and Kneib) and Diego models obtained from the Mikulski Archive for Space Telescopes (MAST). We acknowledge the wider Frontier Fields modeling effort, including Bradač, Merten and Zitrin, Sharon, Williams, Keeton, Bernstein and the GLAFIC group. The Hubble Space Telescope Frontier Fields program at the Space Telescope Science Institute (STScI) provided part of the funding for lens modeling. The Association of Universities for Research in Astronomy, Inc. operates STScI for NASA under contract NAS 5-26555. The archive lists team credits and the contributing observations.

© 2026 Luis Barrera Castañón · [MIT license](LICENSE) · Preprint, not peer reviewed.
