# Dark Sector Memory Test

**Can the history of a galaxy cluster merger help predict the lensing map we see today?**

DSMT studies that question by checking how measurements of cluster structure respond to the way a map is reconstructed and filtered. The current methods study uses three Hubble Frontier Fields clusters. It shows that the map boundary controls the original dipole and that the chosen center can change the asymmetry ranking. Whether merger history adds predictive information beyond standard structure formation remains open.

[Read the manuscript](paper/dsmt_paper_draft.md) · [Methods](docs/methodology.md) · [Amended analysis plan](docs/statistical_analysis_plan.md) · [GEFE calculation](docs/gefe_predictions.md)

## What changed on 25 December 2026

- **The original dipole depends on the map boundary.** After centered Gaussian subtraction, an isolated interior feature can give zero signed first moment. We retire this statistic as a primary indicator of a wake.
- **The center can change the result.** At the reference centers, both CATS and Diego give the same asymmetry ranking in three square windows. Moving the 150″ window by 3″ in any of four tested directions exchanges the top two CATS clusters. The map reconstructions and windows reuse the same three objects.
- **The pilot is exploratory.** The archived numerical table could not be reproduced from the named public maps with the stated filter. The pilot establishes neither a velocity trend nor a detection or exclusion of new physics. Abell 2146 stays outside this analysis.

![Rotational asymmetry of three clusters by window, reconstruction and center](paper/figures/fig_map_checks.png)

## Reproduce the study

Run from the repository root. The reference environment used Python 3.14.3. The requirements file pins the five direct scientific and configuration dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s code -v
python code/download_and_analyze.py --summary
python code/download_and_analyze.py --download --analyze
python code/make_theory_predictions.py
```

The download reads seven public FITS files from MAST (about 75 MB total), verifies byte counts and SHA-256 hashes, and leaves existing data in place. For offline use, pass `--analyze --data-dir /path/to/maps` with the exact files from [the manifest](configs/pilot_study.yaml). A different or incomplete file stops the run. The command uses the native convergence products without a source-redshift switch.

Both programs write to `results/` unless given `--output-dir`. Reruns replace their named outputs. The figure scripts leave the manuscript figures untouched.

| Output | Contents |
| --- | --- |
| `inputs.csv` | Seven verified products, archive URLs, versions, sizes and hashes |
| `native.csv` | Three full CATS maps and the alternate Abell 2744 version |
| `matched.csv` | Eighteen centered windows on paired sky grids |
| `shifted.csv` | Twenty-four additional measurements with displaced centers |
| `legacy_ranks.csv` | Six descriptive rank checks against the historical velocity labels |
| `gefe.csv` | Nine mass energies and three illustrative input choices |
| `fig_map_checks.png`, `fig_gefe_sensitivity.png` | Figures for the methods study and the arithmetic audit |

The manifest replaces the duplicate configuration and the old redshift-specific download helpers. Use `code/download_and_analyze.py` for public data. The standalone `code/dsmt_analysis.py` demonstration generates synthetic maps with an injected signal. Its output is separate from all observations.

## Data, history and credit

This work uses the [Hubble Frontier Fields lens models at MAST](https://archive.stsci.edu/prepds/frontier/lensmodels/), contributed by the CATS and Diego lens-model teams. Follow the archive's acknowledgments and team citation guidance when reusing these data. FITS files are excluded from this repository.

The [April 2026 snapshot](https://github.com/LBCplus/Dark-Sector-Memory-Test/tree/9bdf1ea9251781a3826d07b4807d1109453f0526) preserves the January pilot, its figures and the first GEFE companion note. Other PNGs in `paper/figures/` predate this revision and are historical. Only the two figures listed above describe the current analysis.

Luis Barrera Castañón · [Citation metadata](CITATION.cff) · [Software license](LICENSE)
