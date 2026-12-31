# Features

English | [日本語](features.ja.md)

Every function of flexpyctt, by topic, with the R packages its results are compared with
numerically. A function is listed here only when that comparison is part of the test suite. How to
call each one is in the [user guide](guide.md); arguments and results are in the
[API reference](reference.md).

## Correlations

| Function | What it gives | Checked against |
|---|---|---|
| [`polychoric()`](reference.md#polychoric) | Polychoric / tetrachoric correlation matrices by two-step maximum likelihood; available-case missing data; lavaan's 2 x 2 zero-cell correction; smoothing of matrices that are not positive definite | lavaan `lavCor`, psych |

## Number of dimensions

| Function | What it gives | Checked against |
|---|---|---|
| [`parallel_analysis()`](reference.md#parallel_analysis) | Parallel analysis: polychoric or Pearson correlations, PCA or SMC eigenvalues, permutation or normal reference data, quantile or mean rule | EFAtools |
| [`velicer_map()`](reference.md#velicer_map) | Velicer's minimum average partial test, original and revised | psych, EFA.dimensions |
| [`empirical_kaiser()`](reference.md#empirical_kaiser) | The empirical Kaiser criterion | EFAtools |
| [`efa()`](reference.md#efa) | Exploratory factor analysis (ULS or ML) with fit indices; unrotated, or rotated by varimax, quartimax, oblimin, geomin or promax | psych, EFAtools, GPArotation |
| [`factor_rotation()`](reference.md#factor_rotation) | Rotation of any loading matrix: varimax, quartimax, oblimin, geomin (gradient projection) and promax, with Kaiser normalization and random starts; pattern, structure and factor correlations | GPArotation, `stats::varimax`, psych, base R |
| [`schmid_leiman()`](reference.md#schmid_leiman) | The Schmid–Leiman transformation of an oblique solution: loadings on a general factor and on group factors | psych |
| [`hull()`](reference.md#hull) | The Hull method (CAF, CFI or RMSEA) | EFAtools |
| [`comparison_data()`](reference.md#comparison_data) | Comparison data (Ruscio & Roche, 2012) | EFAtools |
| [`detect()`](reference.md#detect), [`exploratory_detect()`](reference.md#exploratory_detect) | Conditional covariances and the DETECT, ASSI and RATIO indices of a given partition; the partition that maximizes DETECT, cross-validated | sirt |
| [`dimtest()`](reference.md#dimtest) | DIMTEST with the bootstrap bias correction | a simulation study (type I error and power) |

## Classical item analysis

| Function | What it gives | Checked against |
|---|---|---|
| [`score_responses()`](reference.md#score_responses) | 0 / 1 scores from raw responses and an answer key | psych |
| [`item_analysis()`](reference.md#item_analysis) | Difficulty, item–total and item–rest correlations (point-biserial, or biserial / polyserial), alpha if deleted | psych, ltm, polycor |
| [`coefficient_alpha()`](reference.md#coefficient_alpha) | Alpha / KR-20, standardized alpha, Feldt's interval, alpha if deleted | psych, ltm |
| [`coefficient_omega()`](reference.md#coefficient_omega) | Omega total from one factor, on Pearson or polychoric correlations | psych, lavaan |
| [`distractor_analysis()`](reference.md#distractor_analysis) | Option statistics by score group | psych, base R |

## Reliability

| Function | What it gives | Checked against |
|---|---|---|
| [`split_half()`](reference.md#split_half) | The Spearman–Brown and Flanagan–Rulon coefficients of a split | psych, base R |
| [`guttman_lambda()`](reference.md#guttman_lambda) | Guttman's λ1–λ6, the best, worst and average split-half coefficient, and psych's λ5′ | psych |
| [`ten_berge_mu()`](reference.md#ten_berge_mu) | ten Berge and Zegers' series of lower bounds μ0 ≤ μ1 ≤ μ2 ≤ …, which starts at alpha and λ2 | psych |
| [`greatest_lower_bound()`](reference.md#greatest_lower_bound) | The greatest lower bound to reliability: a semidefinite programme, solved with a proven bound on the numerical error | psych `glb.algebraic()` (Rcsdp), base R |
| [`revelle_beta()`](reference.md#revelle_beta) | Revelle's beta, the worst split-half over splits of any sizes: exact up to 24 items, the HC-SVD search beyond | blox |
| [`reliability_standard_errors()`](reference.md#reliability_standard_errors) | Distribution-free standard errors and Wald intervals of λ1, λ2, alpha and the Spearman–Brown coefficient, and of each item's item–rest correlation and alpha if deleted (van der Ark, 2025) | the R code of van der Ark (2025), lavaan |
| [`bayesian_reliability()`](reference.md#bayesian_reliability) | Bayesian estimation of alpha, λ2, λ6 and omega (Pfadt et al., 2022): posterior means, credible intervals and draws, with R-hat and the effective sample size | Bayesrel, coda, base R, the numbers printed in Pfadt et al. (2022) |
| [`hierarchical_omega()`](reference.md#hierarchical_omega) | Hierarchical omega (the share of the total-score variance due to a general factor) and omega total of a model with several factors, from a Schmid–Leiman solution; the same by group factor; the explained common variance | psych, GPArotation, lavaan |

## Conditional standard error of measurement

| Function | What it gives | Checked against |
|---|---|---|
| [`conditional_sem()`](reference.md#conditional_sem) | The standard error of measurement at each total score: Lord's binomial error model, Keats' correction, the within-score-group analysis of variance (Feldt, Steffen & Gupta), the Feldt–Qualls part-test estimate, Mollenkopf's polynomial smoothing, Thorndike's half-test difference; score ± z·CSEM bands | csemTools |
| | Lord's compound binomial (strong true score) model; a bootstrap over items, also within strata | betafunctions, csemTools, base R |
| | With a raw-to-scale conversion, the CSEM and reliability of the scale scores: the binomial procedure of Brennan & Lee, the Feldt–Qualls approximation | csemTools, base R |

## DIF on observed scores

Every function takes the same arguments for the groups, the matching score, purification and the
adjustment of p-values, and returns a `DIFResult` (`delta_plot()`: a `DeltaPlotResult`).

| Function | What it gives | Checked against |
|---|---|---|
| [`mantel_haenszel()`](reference.md#mantel_haenszel) | Mantel–Haenszel χ², the common odds ratio, the ETS delta and the A / B / C classes | difR, `mantelhaen.test` |
| [`mantel()`](reference.md#mantel) | Mantel's test for ordered items and the Liu–Agresti cumulative odds ratio | difR |
| [`generalized_mantel_haenszel()`](reference.md#generalized_mantel_haenszel) | The generalized test for several groups and for nominal categories | difR, `mantelhaen.test` |
| [`logistic_dif()`](reference.md#logistic_dif) | Logistic regression: uniform and non-uniform DIF, Nagelkerke's ΔR² | difR |
| [`ordinal_logistic_dif()`](reference.md#ordinal_logistic_dif) | The same for ordered items with the proportional-odds model; Nagelkerke's or McKelvey–Zavoina's ΔR² | ordinal, MASS, VGAM, difR |
| [`standardization_dif()`](reference.md#standardization_dif) | STD P-DIF and the standardized odds ratio | difR |
| [`standardized_mean_difference()`](reference.md#standardized_mean_difference) | The SMD for ordered items with the Zwick–Thayer standard error | base R, difR |
| [`sibtest()`](reference.md#sibtest) | SIBTEST with the regression correction, for 0 / 1 or ordered items | mirt, difR |
| [`delta_plot()`](reference.md#delta_plot) | Angoff's delta plot with a fixed or a normal threshold | deltaPlotR |

## Related packages

- [flexpyirt](https://takuizum.github.io/flexpyirt/) fits IRT models and holds every analysis that
  needs a fitted model (item and model fit, DIF from a multiple-group model, linking, local
  dependence, rotation of loadings). It re-exports the functions for correlations, the number of
  dimensions, classical item analysis and the Mantel–Haenszel and logistic DIF functions.
- [flexpyequate](https://github.com/takuizum/flexpyequate) equates score distributions.
