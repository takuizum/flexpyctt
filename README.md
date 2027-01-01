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
  EFAtools, GPArotation, EFA.dimensions, sirt, difR, csemTools, betafunctions, mirt, deltaPlotR, blox, coda, Bayesrel, Rcsdp, ordinal, MASS and VGAM (see
  [accuracy and validation](https://takuizum.github.io/flexpyirt/accuracy/)).
- **Light**: no compilation step and no 64-bit configuration.

> Under development (0.x). The public API may change before 1.0.0.

**Documentation: <https://takuizum.github.io/flexpyctt/>**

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

## Features

| Area | Functions |
|---|---|
| Correlations | `polychoric()` (polychoric / tetrachoric) |
| Number of dimensions | `parallel_analysis()`, `velicer_map()`, `empirical_kaiser()`, `efa()`, `factor_rotation()`, `schmid_leiman()`, `hull()`, `comparison_data()`, `detect()`, `exploratory_detect()`, `dimtest()` |
| Classical item analysis | `score_responses()`, `item_analysis()`, `coefficient_alpha()`, `coefficient_omega()`, `distractor_analysis()` |
| Reliability | `split_half()`, `guttman_lambda()`, `ten_berge_mu()`, `greatest_lower_bound()`, `revelle_beta()`, `reliability_standard_errors()`, `bayesian_reliability()`, `hierarchical_omega()` |
| Conditional standard error of measurement | `conditional_sem()` (binomial, ANOVA, part-test, smoothing, compound binomial and bootstrap estimates; scale scores) |
| DIF on observed scores | `mantel_haenszel()`, `mantel()`, `generalized_mantel_haenszel()`, `logistic_dif()`, `ordinal_logistic_dif()`, `standardization_dif()`, `standardized_mean_difference()`, `sibtest()`, `delta_plot()` |

What each function computes, and the R packages it is checked against, are in the
[feature list](https://takuizum.github.io/flexpyctt/features/).

## Documentation

- [User guide](https://takuizum.github.io/flexpyctt/guide/) — each function on simulated data: how to call it and how to read the result
- [Feature list](https://takuizum.github.io/flexpyctt/features/) — what each function computes and the R packages it is checked against
- [API reference](https://takuizum.github.io/flexpyctt/reference/) — arguments, results, errors and warnings of every public name

## License

MIT
