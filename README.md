# flexpyctt

English | [日本語](https://github.com/takuizum/flexpyctt/blob/main/README.ja.md)

Item and test analysis that needs no fitted IRT model: polychoric correlations, tools for judging
the number of dimensions of a test, classical item analysis, reliability and the conditional
standard error of measurement, and DIF screening on observed scores. It depends on NumPy, SciPy
and pandas only (no JAX).

flexpyctt is the model-free companion of [flexpyirt](https://pypi.org/project/flexpyirt/), which
estimates IRT models. Installing flexpyirt installs flexpyctt as well; install flexpyctt alone when
you do not fit models.

- **Checked against R**: results are compared numerically with lavaan, psych, ltm, polycor,
  EFAtools, EFA.dimensions, sirt, difR, csemTools, betafunctions, mirt, deltaPlotR, blox, coda, Bayesrel, Rcsdp, ordinal, MASS and VGAM (see
  [accuracy and validation](https://takuizum.github.io/flexpyirt/accuracy/)).
- **Light**: no compilation step and no 64-bit configuration.

> Under development (0.x). The public API may change before 1.0.0.

**Documentation: <https://takuizum.github.io/flexpyctt/>**

## Features

| Feature | Details | Checked against |
|---|---|---|
| Polychoric correlations | `polychoric()`: polychoric / tetrachoric correlation matrices by two-step maximum likelihood, available-case missing data, lavaan's 2 x 2 zero-cell correction, smoothing of matrices that are not positive definite | lavaan `lavCor`, psych |
| Parallel analysis | `parallel_analysis()`: polychoric or Pearson correlations, PCA or SMC eigenvalues, permutation or normal reference data, quantile or mean rule | EFAtools |
| MAP and EKC | `velicer_map()` (original and revised), `empirical_kaiser()` | psych, EFA.dimensions, EFAtools |
| Factor analysis and Hull | `efa()` (unrotated ULS / ML), `hull()` | psych, EFAtools |
| Comparison data | `comparison_data()` (Ruscio & Roche, 2012) | EFAtools |
| DETECT | `detect()`, `exploratory_detect()` (conditional covariances, DETECT, ASSI, RATIO) | sirt |
| DIMTEST | `dimtest()` with bootstrap bias correction | simulation study |
| Classical item analysis | `score_responses()` (scoring with an answer key), `item_analysis()` (difficulty, item–total and item–rest correlations: point-biserial or biserial / polyserial), `coefficient_alpha()` (alpha / KR-20, standardized alpha, Feldt interval, alpha if deleted), `coefficient_omega()` (omega total, Pearson or polychoric), `split_half()` (Spearman–Brown and Flanagan–Rulon coefficients of a split), `guttman_lambda()` (Guttman's λ1–λ6, with the best, worst and average split-half, and psych's λ5′), `tenberge_mu()` (ten Berge and Zegers' series of lower bounds μ0 ≤ μ1 ≤ μ2 ≤ …, which starts at alpha and λ2), `greatest_lower_bound()` (the greatest lower bound to reliability, a semidefinite programme solved with a proven bound on its numerical error), `revelle_beta()` (Revelle's beta: the worst split-half over splits of any sizes, exact up to 24 items and by the HC-SVD search beyond), `reliability_standard_errors()` (distribution-free standard errors and Wald intervals of λ1, λ2, alpha and the Spearman–Brown coefficient, and of each item's item–rest correlation and alpha if deleted), `bayesian_reliability()` (Bayesian estimation after Pfadt et al., 2022: posterior means, credible intervals and draws of alpha, λ2, λ6 and omega, from the inverse Wishart posterior of the covariance matrix and a sampler for the one-factor model, with R-hat and the effective sample size), `distractor_analysis()` (option statistics by score group) | psych, ltm, polycor, blox, lavaan, the R code of van der Ark (2025); for `greatest_lower_bound()` psych `glb.algebraic()` (Rcsdp) and base R; for `bayesian_reliability()` Bayesrel, base R, coda and the numbers printed in Pfadt et al. (2022) |
| Conditional standard error of measurement | `conditional_sem()`: the standard error of measurement at each total score. Lord's binomial error model, Keats' correction, the within-score-group analysis of variance (Feldt, Steffen & Gupta), the Feldt–Qualls part-test estimate, Mollenkopf's polynomial smoothing, Thorndike's half-test difference; Lord's compound binomial (strong true score) model; a bootstrap over items, also within strata; score ± z·CSEM bands. With a raw-to-scale conversion, the CSEM and reliability of the scale scores (the binomial procedure of Brennan & Lee, the Feldt–Qualls approximation) | csemTools; betafunctions for Lord's $k$; base R for the binomial scale-score procedure |
| DIF on observed scores | `mantel_haenszel()` (χ², common odds ratio, ETS delta and A / B / C classes), `mantel()` (ordered items, Liu–Agresti odds ratio), `generalized_mantel_haenszel()` (several groups, nominal categories), `logistic_dif()` (uniform / non-uniform, Nagelkerke ΔR²), `ordinal_logistic_dif()` (the same for ordered items, proportional-odds model, Nagelkerke or McKelvey–Zavoina ΔR²), `standardization()` (STD P-DIF, standardized odds ratio), `standardized_mean_difference()` (SMD for ordered items, Zwick–Thayer standard error), `sibtest()` (SIBTEST with the regression correction, 0 / 1 or ordered items), `delta_plot()` (Angoff's delta plot, fixed or normal threshold); purification | difR, mirt, deltaPlotR, ordinal, MASS, VGAM, `mantelhaen.test` |

## Installation

Python 3.12 or later.

```bash
pip install flexpyctt  # or: uv add flexpyctt
```

## Quick start

Pass a DataFrame (or array) with one column per item and one row per respondent. Responses are
ordered category codes; missing responses are NaN.

```python
import numpy as np
import pandas as pd

from flexpyctt import empirical_kaiser, parallel_analysis, polychoric, velicer_map

# Simulate 10 binary items measuring two correlated factors.
rng = np.random.default_rng(1)
factors = rng.normal(size=(1000, 2))
factors[:, 1] = 0.3 * factors[:, 0] + np.sqrt(1 - 0.3**2) * factors[:, 1]
loadings = np.zeros((10, 2))
loadings[:5, 0] = loadings[5:, 1] = 0.75
latent = factors @ loadings.T + rng.normal(size=(1000, 10)) * np.sqrt(1 - 0.75**2)
df = pd.DataFrame(
    (latent > np.linspace(-0.8, 0.8, 10)).astype(int),
    columns=[f"q{j:02d}" for j in range(1, 11)],
)

pc = polychoric(df)  # tetrachoric here: every item is binary
print(pc.correlation.round(2))

pa = parallel_analysis(df, rng=0)  # rng: a seed or a numpy.random.Generator
print(pa.n_factors, velicer_map(pc).n_factors, empirical_kaiser(pc).n_factors)
```

Functions that draw random numbers take `rng` (an integer seed or a `numpy.random.Generator`), so
results are reproducible.

See the [user guide](https://takuizum.github.io/flexpyctt/guide/) and the
[API reference](https://takuizum.github.io/flexpyctt/reference/) for every function.

## License

MIT
