# DSMT statistical analysis plan

## Amendment dated 25 December 2026

**Status.** Version 2.0.0 extends the exploratory methods comparison to all six Frontier Fields systems after inspection of the three pilot clusters. The pilot, the geometry split, the matched-grid comparisons and the centering checks are exploratory. We have used no Abell 2146 outcome in this analysis. A future confirmatory test requires a separate, dated protocol frozen before examining new outcomes.

The [original plan](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/84732bbeedd3e7faaa674030499d6b850e2c8e46/docs/statistical_analysis_plan.md) and [April v1.1 plan](https://github.com/LBCplus/Dark-Sector-Memory-Test/blob/9bdf1ea9251781a3826d07b4807d1109453f0526/docs/statistical_analysis_plan.md) preserve the historical hypotheses, six metric tests, thresholds and model-selection proposals. This amendment supersedes their use for inference. It leaves those records available for audit.

## 1. What the pilot can answer

The unit is a physical cluster. Six systems enter the cross-team comparison. Only the original three enter the historical velocity-label calculation. Two reconstruction teams, alternative versions, nested windows and center offsets are repeated analyses. We report all such comparisons, including rank reversals. We make no selection based on which choice best matches a velocity ranking.

The primary result of this methods study is the full-frame first-moment cancellation and its finite-grid check. Rotational asymmetry and RMS describe sensitivity to reconstruction and measurement choices. See the [protocol](methodology.md). No hypothesis about a physical wake is tested with these data.

### Six-cluster descriptive comparison

The [measurement protocol](methodology.md) specifies all three centered widths and the four axial shifts. We show all results in the [sensitivity table](../paper/tables/sensitivity.csv), including the full six-system rank comparison and the range when omitting one cluster. Small samples, nested fields and shared constraints limit population inference. No significance threshold or selection rule was applied to these measurements. The following permutation calculation concerns only the original pilot.

## 2. Small-sample arithmetic

For the historical velocity labels only, compute Spearman correlation from average ranks. Enumerate every permutation of one label vector and count absolute correlations at least as large as observed, including the observed arrangement. This calculation assumes exchangeability for its mathematical reference distribution. Velocity proxies, projection effects and selection preclude interpreting it as a physical null.

With distinct ranks, the smallest attainable two-sided probability is $2/n!$, from a perfect ordering and its reverse.

| Independent systems | Smallest two-sided p |
| ---: | ---: |
| 2 | 1 |
| 3 | 0.33333 |
| 4 | 0.08333 |
| 5 | 0.01667 |
| 6 | 0.00278 |

An absolute correlation of 0.5 at $n=3$ gives $p=1$. The earlier 1/6 corresponds to one extreme ordering. A perfect two-system rank correlation is inevitable for distinct values. Selecting a pair after seeing its behavior adds a selection effect.

The software enumerates permutations through eight observations. For larger samples its generic correlation helper uses seeded Monte Carlo permutations with $(b+1)/(B+1)$, where $b$ counts extreme draws out of $B$. The pilot uses only enumeration. A permutation changes labels. A paired bootstrap resamples systems. A cosmological mock simulates physics and an observation process. They answer different questions.

At $n=3$ the probability of drawing three copies of a single observation in a paired bootstrap is $1/9$. Such draws have undefined correlation. We suppress bootstrap intervals through eight observations as a conservative reporting choice. The Fisher approximation at $n=5$ and population Pearson correlation 0.9 gives about 55% power for a two-sided 5% test. It is unsuitable for planning this discrete pilot rank test. No calibrated power or parameter limits follow from the pilot.

## 3. Requirements before a new outcome

1. **Specify the target.** Define the subcluster pair, merger stage, speed definition, epoch and angle convention. Estimate the joint uncertainty of motion and orientation from external information. Establish selection, exclusions and the handling of ambiguous axes before inspecting residuals.
2. **Choose a single directional measurement.** Establish the origin and direction independently of the filtered map. Define the aperture in physical units, smoothing, effective resolution, mask, source normalization and response to center error. A candidate is an equal-area contrast ahead of and behind the subcluster. Its sign, weights and spatial support still require validation. Asymmetry remains secondary.
3. **Calibrate on ordinary mergers.** Generate projected maps with known trajectories, orientation, baryonic physics and substructure. Apply matched selection, observational noise, lens reconstruction and the same filter. Include randomized directions, zero-signal controls and injections of known amplitude. Quantify bias, false positives, recovery and sensitivity to the boundary, resolution, center and team. Fix numerical acceptance thresholds using training simulations before applying them to independent validation simulations.
4. **Set the sample and analysis.** Estimate power by simulation with system-level resampling and the full selection procedure. Freeze a sample size, one primary comparison, a missing-data policy, a stopping rule, a threshold and a multiplicity plan. For a secondary family using Benjamini–Hochberg under appropriate dependence assumptions, find the largest $k$ with $p_{(k)}\le kq/m$ and reject through $k$. If none qualifies, reject none. Shared inputs require checking the dependence assumptions.
5. **Reserve new systems.** Keep Abell 2146 out of development. Before treating it as an independent test, verify the required maps, prior exposure, comparable kinematics and data quality. The [29 radio-relic mergers](https://arxiv.org/abs/2407.02557) are a possible sampling frame. [FLAMINGO](https://arxiv.org/abs/2604.24324) is a possible simulation source. Neither has been analyzed here.
6. **Freeze the comparison.** Archive the exact code revision, file digests, parameter choices, simulation seeds, prediction and rejection rule before evaluating a holdout. Split training and evaluation by physical system, keeping every projection and reconstruction of a system together.

## 4. Interpretation

Compare a standard merger model against a specified extension using the same selection, measured quantity, observational uncertainties and held-out systems. Require a quantitative prediction from each candidate, including a direction or spatial pattern, a scale, uncertainty and a result that would count against it. A flexible power law can interpolate two positive observations at distinct positive speeds. An information criterion cannot rescue that comparison. AIC and BIC impose different penalties and require a meaningful common likelihood.

If ordinary controls fail, center choices dominate, or known injections cannot be recovered, report the measurement limitation and redesign before using a holdout. If controls pass, assess incremental prediction on new systems. Only a further comparison with distinct, independently specified physical predictions could favor a mechanism. No such simulation suite, fitted theory comparison or prospective registration is reported in this amendment.
