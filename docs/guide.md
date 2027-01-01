# User guide

English | [日本語](guide.ja.md)

flexpyctt is a package for item and test analysis that needs no fitted IRT model. This guide walks
through each function on simulated data: how to call it and how to read the result. Arguments and
return values are listed in the [API reference](reference.md). Fitting IRT models, and the analyses
that use a fitted model (local dependence, model-based parallel analysis, the dimensionality
report and so on), are in [flexpyirt](https://takuizum.github.io/flexpyirt/).

The code on this page runs from top to bottom as one script: later sections use the data and the
imports of earlier ones.

1. [Setup](#1-setup)
2. [Polychoric correlations](#2-polychoric-correlations)
3. [Number of dimensions](#3-number-of-dimensions)
4. [DETECT and DIMTEST](#4-detect-and-dimtest)
5. [Classical item analysis](#5-classical-item-analysis)
6. [Reliability bounds and the conditional standard error](#6-reliability-bounds-and-the-conditional-standard-error)
7. [Observed-score DIF](#7-observed-score-dif)
8. [Errors and warnings](#8-errors-and-warnings)

## 1. Setup

Pass a DataFrame (or array) with one row per respondent and one column per item. Responses are
ordered category codes; missing responses are NaN. Functions that draw random numbers take `rng`
(an integer seed or a `numpy.random.Generator`), so results are reproducible. There is no JAX and
no 64-bit setting.

The sections below use 12 binary items that measure one factor, answered by 1500 respondents.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
items = [f"q{j:02d}" for j in range(1, 13)]
theta = rng.normal(size=1500)
slopes = rng.uniform(0.8, 1.8, size=12)
difficulties = np.linspace(-1.5, 1.5, 12)
prob = 1 / (1 + np.exp(-slopes * (theta[:, None] - difficulties)))
df = pd.DataFrame((rng.random((1500, 12)) < prob).astype(int), columns=items)
print(df.head())
```

## 2. Polychoric correlations

`flexpyctt.polychoric(data)` estimates the polychoric correlation matrix of ordinal responses
(tetrachoric for binary items), the usual input to eigenvalue-based checks of dimensionality. It
uses two-step maximum likelihood (Olsson, 1979): thresholds from each item's marginal proportions,
then one correlation per pair of items.

```python
from flexpyctt import polychoric

pc = polychoric(df)
print(pc.correlation.iloc[:4, :4].round(3))
print(pc.thresholds[items[0]].round(3))
print(pc.n_obs.iloc[:2, :2])
```

- Responses are ordered codes in any numbering (`1..5`, `0, 10, 20`, ...); only their order
  matters. Missing responses (NaN) use available cases: thresholds from every response to the
  item, each pair from respondents who answered both.
- A 2 x 2 table with exactly one empty cell has its maximum at $|\rho| = 1$. By default 0.5 is
  moved into the empty cell's diagonal, keeping the margins, as lavaan does
  (`zero_cell_correction=0` turns it off). Remaining maxima at $|\rho| \to 1$ give a
  `HeywoodWarning` and are listed in `pc.at_boundary`.
- A matrix assembled from pairwise estimates need not be positive definite. It is then smoothed
  (psych's `cor.smooth` rule) with a `NotPositiveDefiniteWarning`; `pc.unsmoothed_correlation`
  keeps the pairwise estimates.
- `flexpyirt.polychoric()` is a JAX implementation of the same estimator with the same
  arguments and result; the two agree to about $10^{-9}$.

## 3. Number of dimensions

Before fitting a unidimensional model it is worth asking how many dimensions the responses
support. Each method below is a diagnostic with known biases, so look at several of them together.

```python
from flexpyctt import efa, empirical_kaiser, hull, parallel_analysis, velicer_map

pa = parallel_analysis(df, rng=0, n_replications=20)
print(pa.n_factors, pa.observed[:3].round(3), pa.reference[:3].round(3))
print(velicer_map(pc).n_factors, empirical_kaiser(pc).n_factors)
print(hull(pc, rng=4).n_factors)
print(efa(pc, n_factors=1).loadings.head(3).round(3))
```

- `parallel_analysis()` (Horn, 1965) counts the leading eigenvalues of the polychoric matrix
  above the 95th percentile of eigenvalues from reference data without common factors. By
  default the reference permutes each item's responses independently, which keeps the item
  marginals; `reference="normal"` uses normal data instead, and `eigen_type="smc"` uses the
  reduced matrix. Results depend on `rng`; use more replications (the default is 100) for a
  final analysis.
- `velicer_map()` minimizes the average partial correlation after removing $m$ principal
  components; the revised fourth-power version is the default (`power=2` for the original).
- `hull()` fits factor models with $0, 1, \dots, J$ factors (`efa()`, ULS or ML) and picks the
  number after which more factors add little fit relative to the degrees of freedom they use
  (Lorenzo-Seva, Timmerman & Kiers, 2011); it needs at least 6 items.
- `comparison_data()` (Ruscio & Roche, 2012) generates populations with $1, 2, \dots$ factors that
  reproduce the observed correlations and item distributions, and adds a factor while it makes
  the eigenvalues of samples from that population closer to the observed ones.
- `empirical_kaiser()` compares each eigenvalue with a sample-size-dependent reference
  (Braeken & van Assen, 2017).
- These count dimensions; they do not test whether a unidimensional IRT model fits. For that,
  fit the model with flexpyirt and use its local dependence statistics, `FitResult.m2()` and
  `FitResult.item_fit()` ([flexpyirt user guide](https://takuizum.github.io/flexpyirt/guide/)).

### Rotated loadings

An unrotated solution with several factors is hard to read: the first factor takes what all
items share and the others are contrasts. A rotation turns the same solution, with the same
fit, towards simple structure, where each item loads on few factors. The data here are nine
continuous items in three groups of three, which share a general factor.

```python
from flexpyctt import factor_rotation

scale_rng = np.random.default_rng(7)
general = scale_rng.normal(size=(1000, 1))
group = np.repeat(scale_rng.normal(size=(1000, 3)), 3, axis=1)
noise = scale_rng.normal(size=(1000, 9))
scale = pd.DataFrame(
    0.6 * general + 0.5 * group + 0.6 * noise, columns=[f"s{j}" for j in range(1, 10)]
)

solution = efa(scale.corr(), n_factors=3, rotation="oblimin")
print(solution.loadings.round(2))
print(solution.factor_correlations.round(2))
unrotated = efa(scale.corr(), n_factors=3)
varimax = factor_rotation(unrotated.loadings, method="varimax")
print(varimax.loadings.round(2).head(3), varimax.converged)
```

- `efa(..., rotation=...)` rotates the solution; without `rotation` the result is the unrotated
  one. With `"oblimin"` the three groups of items come out one per factor: `s1`–`s3` load 0.75 to
  0.80 on one factor and at most 0.07 in absolute value on the others.
- An oblique rotation (`"oblimin"`, `"geomin"`, `"promax"`) lets the factors correlate;
  `loadings` is then the pattern (the weights of the factors in the items), `factor_correlations`
  the correlations of the factors (here about 0.55, the general factor showing) and `structure`
  the correlations of items and factors. An orthogonal rotation (`"varimax"`, `"quartimax"`)
  keeps the factors uncorrelated, and what the items share then has to go into the loadings:
  with varimax `s1` loads 0.73 on its factor and about 0.2 on the other two.
- `factor_rotation()` rotates any loading matrix and has the options of each method (`gamma` of
  oblimin, `epsilon` of geomin, `power` of promax). Rotation criteria can have several local
  minima, more often geomin and with many factors: `n_starts=20, rng=0` tries random starts as
  well and keeps the best solution. Check `converged`.
- Kaiser normalization is off by default for every method (`normalize=True` turns it on),
  which is GPArotation's default but not that of `stats::varimax()` or of psych's `fa()` for
  varimax and promax. The order of the factors and their signs are fixed by a convention
  (decreasing sum of squared loadings, non-negative sums), so compare with other software after
  matching the factors.

## 4. DETECT and DIMTEST

DETECT (Zhang & Stout, 1999) looks at the covariance of item pairs among respondents with the
same total (or rest) score. Under essential unidimensionality these conditional covariances are
near zero; with several dimensions they are positive within clusters of items and negative
across them.

```python
from flexpyctt import detect, dimtest, exploratory_detect

halves = {item: ("A" if i < len(items) // 2 else "B") for i, item in enumerate(items)}
print(detect(df, halves).indices.round(3))
explore = exploratory_detect(df, max_clusters=3, rng=3)
print(explore.table.round(3))
test = dimtest(df, rng=5)
print(test.assessment_items, round(test.statistic, 3), round(test.p_value, 3))
```

- `detect()` scores a partition you supply (confirmatory DETECT); `exploratory_detect()`
  searches partitions on half of the respondents and reports them on both halves, so a
  partition that only fits the noise of the first half shows up as a low validation DETECT.
- A common reading: DETECT below 0.2 is essentially unidimensional, 0.2–0.4 weak, 0.4–1
  moderate and above 1 strong multidimensionality; ASSI above 0.25 or RATIO above 0.36 points to
  an approximately simple structure. For unidimensional data DETECT is close to zero or
  negative for every partition, as here.
- DETECT needs complete data. flexpyirt's `dimensionality()` includes the exploratory DETECT (validation half)
  among its unidimensionality checks.
- `dimtest()` (Stout, 1987; Stout, Froelich & Gao, 2001) turns the same idea into a test for
  binary items: it picks an assessment subtest on a third of the respondents and tests it on
  the rest. It is conservative, so a small $p$ is strong evidence of a second dimension and a
  large $p$ is only weak evidence for unidimensionality.

## 5. Classical item analysis

Before (or instead of) fitting an IRT model, classical item statistics show which items behave
badly.

```python
from flexpyctt import (
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)

# Raw multiple-choice answers: "B" is correct; wrong answers are spread over A, C and D.
choice_rng = np.random.default_rng(20)
wrong = choice_rng.choice(np.array(["A", "C", "D"]), size=df.shape)
raw = pd.DataFrame(np.where(df.to_numpy() == 1, "B", wrong), columns=items)
key = {item: "B" for item in items}

scores = score_responses(raw, key=key)
print(item_analysis(scores).round(3).head())
alpha = coefficient_alpha(scores)
print(round(alpha.alpha, 3), np.round(alpha.confidence_interval, 3))
print(alpha.summary(digits=3))
print(round(coefficient_omega(scores, correlation="polychoric").omega, 3))
options = distractor_analysis(raw, key=key)
print(options[options["item"] == items[0]].round(3))
```

- `score_responses()` turns chosen options into 0 / 1 scores. Options are compared with `==`, so
  the key must use the data's codes and types (`1` does not match `"1"`; a key option that nobody
  chose gives a warning). A missing response scores 0, or stays NaN with `missing="keep"`.
- `item_analysis()` gives one row per item: `difficulty` (the mean divided by the largest
  score: the proportion correct for 0 / 1 items), `item_total` and `item_rest` (the correlation
  with the total score and with the total of the other items; point-biserial for 0 / 1 items) and
  `alpha_if_deleted`. Read `item_rest`: `item_total` includes the item itself and is inflated
  for short tests. `correlation="polyserial"` reports polyserial (biserial for 0 / 1 items)
  correlations instead, by the two-step estimator.
- `coefficient_alpha()` is KR-20 for 0 / 1 items. It also gives standardized alpha, Feldt's
  confidence interval and alpha with each item left out (`alpha.if_deleted`).
- Every result object prints itself: `print(alpha)` gives one line, and `alpha.summary()` the
  single values followed by the tables, with `digits` decimal places. The attributes hold the
  same numbers at full precision.
- `coefficient_omega()` fits one factor (ULS) to the item correlations and reports omega total.
  Like psych's `omega()`, it reverses items that load negatively, with a warning and the items in
  `reversed_items`; reverse-score such items yourself if the total you report keeps them as scored.
  With `correlation="polychoric"` it describes the latent responses behind the categories rather
  than the observed sum score.
- Missing responses (NaN) are used pairwise by default: every covariance or correlation from the
  respondents who answered both items. `missing="listwise"` uses complete rows only.
- `distractor_analysis()` has one row per item and option. A working distractor is chosen less
  often in higher score groups (`proportion_group_1` is the lowest third) and has a negative
  `point_biserial` with the rest score; the key should show the opposite. Here the wrong answers
  were drawn at random, so the distractors of an item look alike.

## 6. Reliability bounds and the conditional standard error

Alpha is one of several lower bounds to the reliability of the total score, and a single
standard error of measurement hides that the error differs from score to score.

### Split-half coefficients and lower bounds

```python
from flexpyctt import (
    greatest_lower_bound,
    guttman_lambda,
    revelle_beta,
    split_half,
    ten_berge_mu,
)

half = split_half(df)
print(round(half.correlation, 3), round(half.spearman_brown, 3), round(half.guttman, 3))
bounds = guttman_lambda(df)
print(bounds.lambdas.round(3))
print(round(bounds.min_split_half, 3), round(bounds.mean_split_half, 3), bounds.max_split)
series = ten_berge_mu(df)
print(series.mu.round(3))
greatest = greatest_lower_bound(df)
print(round(greatest.glb, 3), greatest.converged, greatest.gap < 1e-10)
print(greatest.unique_variances.round(3).head(3))
worst = revelle_beta(df)
print(round(worst.beta, 3), worst.split, worst.exhaustive)
```

- `split_half()` splits the items in two (by default odd against even positions; `first_half`
  names another split) and reports the correlation of the two half scores, the Spearman–Brown
  coefficient and the Flanagan–Rulon / Guttman coefficient, which does not assume halves with
  equal variances. The value depends on the split.
- `guttman_lambda()` gives Guttman's six lower bounds. `lambda3` is coefficient alpha, `lambda2`
  is never below it, and `lambda4` is the largest split-half coefficient over all splits into
  halves (here 0.786 against an alpha of 0.761), with the split in `max_split`. The largest
  split capitalizes on chance: with many items and few respondents it can overestimate the
  reliability, so read it next to `mean_split_half` and `min_split_half`. Beyond 20 items the
  splits are sampled (`rng`) and `exhaustive` is `False`. `lambda5_prime` is a coefficient that
  psych reports next to `lambda5`; it is not a lower bound and can exceed the reliability.
- `ten_berge_mu()` gives ten Berge and Zegers' series of lower bounds: `mu0` is alpha, `mu1` is
  `lambda2`, and every further step uses higher powers of the covariances and is never below
  the step before. Here the series is 0.761, 0.763, 0.764, 0.764: after `mu2` the third decimal
  no longer moves, which is the usual picture.
- `greatest_lower_bound()` gives the greatest lower bound (glb): the smallest reliability that
  the covariance matrix allows when the errors are only taken to be uncorrelated. It looks for
  the largest error variances (`unique_variances`) that leave a positive semidefinite
  covariance matrix for the true scores. No bound computed from the covariance matrix alone
  can be higher, so the bounds are ordered alpha ≤ `lambda2` ≤ `mu2` ≤ … ≤ glb, and `lambda4`,
  `lambda5` and `lambda6` are not above the glb either: here 0.761, 0.763, 0.764 and a glb of
  0.791 (`lambda4` is 0.786). `gap` is a proven limit on the numerical error of the value, and
  `converged` says whether it came below the tolerance. Read the glb with care: in a sample it
  overestimates the glb of the population, the more so with many items and few respondents.
  With only the first 100 respondents of these data it is 0.846. With no more respondents than
  items it is 1.
- `revelle_beta()` gives Revelle's beta, the worst split-half coefficient: the smallest mean
  absolute correlation between two sets of items, over the mean absolute entry of the
  correlation matrix, across the splits of the items into two sets of any sizes. Read it next
  to alpha. When all items correlate equally, beta equals the standardized alpha; a beta well
  below alpha says that the total score is less saturated with one general factor than alpha
  suggests, and `split` shows where the items part. Here beta is 0.609 against an alpha of
  0.761, and the worst split sets `q12` against the other eleven items: one item that is less
  related to the rest, not two clusters. Beta is not `min_split_half` of `guttman_lambda()`,
  which only looks at halves of equal size and works on the covariance matrix; beta uses the
  correlation matrix, so it is about the standardized items, and it takes absolute
  correlations, so reverse-keyed items need not be rescored. Up to 24 items every split is
  examined and beta is exact (`exhaustive` is `True`); beyond that the HC-SVD search of Bauer
  (2026) is used, and the value is then an upper bound of beta, usually equal or close to it.

### Hierarchical omega

Alpha and the bounds above say how reliable the total score is, not whether it measures one
thing. When the items form groups, part of the reliable variance belongs to the group factors.
Hierarchical omega separates the two.

```python
from flexpyctt import hierarchical_omega, schmid_leiman

hier = hierarchical_omega(scale, n_factors=3)
print(round(hier.omega_hierarchical, 3), round(hier.omega_total, 3))
print(round(coefficient_alpha(scale).alpha, 3), round(hier.explained_common_variance, 3))
print(hier.table.round(2).head(4))
print(hier.group.round(3))
transformed = schmid_leiman(solution.loadings, factor_correlations=solution.factor_correlations)
print(transformed.second_order_loadings.round(3))
```

- `hierarchical_omega()` fits `n_factors` factors, rotates them obliquely, fits one general
  factor to the correlations of the factors and, by the Schmid–Leiman transformation, gives
  every item a loading on the general factor (`general`) and on group factors that are
  uncorrelated with it and with each other (`table`).
- `omega_total` is the share of the variance of the total score due to all common factors: the
  reliability of the total under the factor model. `omega_hierarchical` is the share due to the
  general factor alone. Here they are 0.910 and 0.712, with an alpha of 0.862: the total is
  reliable, about 71% of its variance comes from what all nine items share, and about 20%
  is reliable variance of the three groups. Alpha is no substitute for either: it is below
  the reliability, as a lower bound is, and above $\omega_h$ because it counts
  the group factors too.
- `explained_common_variance` (0.549) is the general factor's share of the common variance of
  the items. `group` repeats the coefficients for the items of each group factor: a subscale
  of three items has an `omega_total` of about 0.83, of which 0.46 is due to the general factor
  and 0.37 to its own group factor.
- A high $\omega_h$ supports reporting one total score; a low one with a high $\omega_t$ says
  that subscale scores carry much of the information. $\omega_h$ is not a lower bound to
  reliability, and the coefficients depend on the number of factors and on the rotation: fix
  the number of factors with the tools of section 3, and see whether the conclusion survives
  another rotation (`rotation="geomin"`) or several starts (`n_starts`).
- Three or more group factors identify the general factor. With two a warning says that the
  second-order loadings were set equal; with one, `omega_total` is `coefficient_omega()`.
  Items that load negatively on the general factor are reversed in the sums and listed in
  `reversed_items`. For ordered or 0 / 1 items, `correlation="polychoric"` works on the
  polychoric matrix; the coefficients are then those of the underlying continuous items.
- `schmid_leiman()` does the transformation alone, from the pattern and factor correlations of
  any oblique solution; `second_order_loadings` are the loadings of the three factors on the
  general factor (here about 0.74 each).

### Standard errors and Bayesian estimation

```python
from flexpyctt import bayesian_reliability, reliability_standard_errors

errors = reliability_standard_errors(df)
print(errors.table.round(3))
print(errors.item_rest.round(3).tail(2))
posterior = bayesian_reliability(df, rng=1)
print(posterior.table.round(3))
print(round(posterior.probability("alpha", lower=0.75), 3))
```

- `reliability_standard_errors()` adds a standard error and a confidence interval to
  `lambda1`, `lambda2`, alpha and the Spearman–Brown coefficient of the split (`table`), and to
  each item's item–rest correlation (`item_rest`) and alpha without the item
  (`alpha_if_deleted`). Here alpha is 0.761 with a standard error of 0.009 and a 95% interval of
  0.744 to 0.777: with another sample of 1,500 respondents alpha would typically differ by
  about 0.01, so a difference in the third decimal between two forms means nothing, and the
  item–rest correlation of `q12`, 0.313, has an interval of 0.270 to 0.356. The standard errors
  (van der Ark, 2025) assume only that respondents are a random sample; they do not assume
  normal scores or the ANOVA model behind Feldt's interval in `coefficient_alpha()`, which is
  0.742 to 0.778 here. The interval is the estimate plus or minus $z$ standard errors, which is
  accurate in large samples: with around 100 respondents, or a coefficient close to 1, it
  covers less often than its level, and it is not cut off at 1. Only complete rows are used.
  `lambda4`, `lambda5`, `lambda6` and beta get no standard error: each takes a maximum or
  minimum over the data (the best split, the item with the largest covariances, the worst
  split), and the method does not apply to such coefficients.
- `bayesian_reliability()` estimates alpha, `lambda2` and omega (and `lambda6` on request) the
  Bayesian way (Pfadt et al., 2022): it draws from the posterior distribution of each
  coefficient, and `table` summarizes the draws by their mean, median, standard deviation and a
  credible interval. Here the posterior mean of alpha is 0.760 with a 95% interval of 0.742 to
  0.777, next to the Wald interval of 0.744 to 0.777 from `reliability_standard_errors()` and
  Feldt's 0.742 to 0.778: with 1,500 respondents the three agree. They do not mean the same
  thing. A confidence interval describes a procedure over repeated samples; the credible
  interval says where the coefficient lies with 95% probability given these data, the model
  and the priors. So the draws answer direct questions: `probability("alpha", lower=0.75)` is
  0.867, the posterior probability that alpha exceeds 0.75. The price is a model: the item
  scores are taken to be multivariate normal (0 / 1 items such as these are not; the Wald
  interval assumes no distribution), and weak priors, which pull the estimates down a little
  when respondents are few. The default interval is the highest posterior density interval,
  the shortest one with 95% of the draws; `interval="equal_tailed"` cuts 2.5% from each side.
  The numbers come from random draws: fix `rng` to reproduce them, expect the third decimal of
  an interval limit to move between seeds, and look at `diagnostics`, where `rhat` near 1 says
  that the chains agree and `mcse` is the Monte Carlo error of the mean. Omega here is that of
  a one-factor model for the items as scored, not the omega of `coefficient_omega()`, which is
  for the standardized items. Only complete rows are used.

### Conditional standard error of measurement

```python
from flexpyctt import conditional_sem

csem = conditional_sem(df, method="keats", confidence_level=0.95)
print(csem.table.round(3))
print(round(csem.sem, 3), round(csem.reliability, 3))

strong = conditional_sem(df, method="compound_binomial")
boot = conditional_sem(df, method="bootstrap", n_replications=500, rng=1)
print(round(strong.lord_k, 3), round(strong.sem, 3), round(boot.sem, 3))

conversion = [round(20 + 40 * (x / 12) ** 0.5) for x in range(13)]
scaled = conditional_sem(df, scale=conversion)
print(scaled.table.round(3))
print(round(scaled.scale_sem, 3), round(scaled.scale_reliability, 3))
```

- `conditional_sem()` gives the standard error of measurement at each total score. `"lord"`
  (the default) is the binomial error for 0 / 1 items; `"keats"` rescales it so that its average
  agrees with a reliability coefficient (alpha unless `reliability` is given); `"anova"`,
  `"feldt_qualls"`, `"mollenkopf"` and `"thorndike"` work from the variance between items or
  between parts of the test (`parts`) and also take ordered items. The error is largest in the
  middle of the scale and 0 at the extreme scores of 0 / 1 items.
- `confidence_level` adds `lower` and `upper`, the score plus or minus $z$ times its CSEM. The
  band is not cut off at the ends of the scale. `csem.sem` is the overall standard error the
  conditional values average to.
- `"compound_binomial"` is Lord's strong true score model: the items may differ in difficulty,
  which makes the error smaller than the binomial one by the factor $1-2k/J$ (`lord_k` is
  $k$). `"bootstrap"` resamples the items `n_replications` times and takes the variance of each
  respondent's total; `strata` resamples within sets of items (content areas, item formats),
  and `rng` makes the result reproducible. For 0 / 1 items without strata it estimates the
  same quantity as `"lord"`, so its use is with strata and with ordered items.
- `scale` takes a raw-to-scale conversion and adds `scale` and `scale_csem` to the table, with
  `scale_sem` and `scale_reliability` for the scale scores. With `"lord"` the binomial
  distribution of the raw score is mapped through the conversion (`scale_method="binomial"`);
  with the other methods the raw-score CSEM is multiplied by the slope of the conversion over
  `half_width` raw scores to either side (`scale_method="slope"`). Where the conversion is
  steep the scale scores are less precise, and a rounded conversion adds error of its own
  that only `"binomial"` shows.

## 7. Observed-score DIF

flexpyctt screens items for DIF without fitting an IRT model: respondents are matched on their
total score (or on `anchor_items`, or an external `matching` variable) and the groups are compared
at each score. `mantel_haenszel()` gives the Mantel–Haenszel $\chi^2$, the common odds ratio
$\hat\alpha_{MH}$, the ETS delta $\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$ and the ETS classes A / B / C;
`logistic_dif()` tests uniform and non-uniform DIF with nested logistic regressions and reports
Nagelkerke's $\Delta R^2$. `mantel()` (ordered polytomous items) and
`generalized_mantel_haenszel()` (several focal groups, or unordered categories) take the same
arguments. With `purify=True`, flagged items are removed from the matching score and the tests
are repeated until the flagged set repeats.

```python
from flexpyctt import logistic_dif, mantel_haenszel

# 20 binary items; the focal group has a lower mean, and items q03 and q07 are harder for it
# (uniform DIF).
dif_rng = np.random.default_rng(7)
dif_theta = np.concatenate([dif_rng.normal(0.0, 1.0, 1200), dif_rng.normal(-0.5, 1.0, 800)])
dif_group = np.repeat(["ref", "focal"], [1200, 800])
dif_shift = np.where(dif_group[:, None] == "focal", np.isin(np.arange(20), [2, 6]) * 0.8, 0.0)
dif_prob = 1 / (1 + np.exp(-1.2 * (dif_theta[:, None] - np.linspace(-1.5, 1.5, 20) - dif_shift)))
dif_df = pd.DataFrame(
    (dif_rng.random((2000, 20)) < dif_prob).astype(int),
    columns=[f"q{j:02d}" for j in range(1, 21)],
)

mh = mantel_haenszel(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(mh.table[["item", "chi2", "delta", "ets_class", "adj_p", "flagged"]].round(3).head(8))
print(mh.flagged_items, mh.n_iter, mh.converged)
lr = logistic_dif(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(lr.table.loc[lr.table["flagged"], ["item", "chi2", "delta_r2", "jodoin_gierl_class"]])
```

- $\Delta_{MH}<0$ means the item is harder for the focal group at the same total score. Class C
  (here q03 and q07) needs $|\Delta_{MH}|\ge1.5$ and significantly above 1; class A means
  $|\Delta_{MH}|<1$ or not significant. `classification="effect_size"` uses the thresholds only.
- Matching is on the observed total, so with large group differences in ability and few items
  some items without DIF can be flagged (q17 here, with a negligible effect size): read the
  effect sizes, not only the p-values.
- The matching items must be complete: drop rows with missing responses first.

For items with more than two ordered categories, `ordinal_logistic_dif()` does what
`logistic_dif()` does, with the proportional-odds model in place of the logistic regression. It
takes the same arguments and returns the same columns.

```python
from flexpyctt import ordinal_logistic_dif

# 12 items scored 0-3; item r05 is harder for the focal group at every step (uniform DIF).
ord_rng = np.random.default_rng(11)
ord_group = np.repeat(["ref", "focal"], [900, 600])
ord_theta = ord_rng.normal(np.where(ord_group == "focal", -0.3, 0.0), 1.0)
ord_shift = np.where(ord_group[:, None] == "focal", (np.arange(12) == 4) * 0.7, 0.0)
ord_eta = 1.3 * (ord_theta[:, None] - np.linspace(-1.0, 1.0, 12) - ord_shift)
ord_u = ord_rng.random((1500, 12))
ord_df = pd.DataFrame(
    sum((ord_u < 1 / (1 + np.exp(cut - ord_eta))).astype(int) for cut in (-1.2, 0.0, 1.2)),
    columns=[f"r{j:02d}" for j in range(1, 13)],
)

olr = ordinal_logistic_dif(ord_df, group=ord_group, focal="focal", purify=True, p_adjust="holm")
print(olr.table.loc[olr.table["flagged"], ["item", "chi2", "df", "delta_r2", "adj_p"]].round(4))
uni = ordinal_logistic_dif(
    ord_df, group=ord_group, focal="focal", kind="uniform", purify=True, p_adjust="holm"
)
print(uni.table.loc[uni.table["flagged"], ["item", "group_coefficient", "group_coefficient_se"]])
```

- The model is $\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S+\beta_2G+\beta_3SG$ for each
  category $c_k$ above the lowest. `kind="both"` (the default) tests $\beta_2$ and $\beta_3$
  together; `"uniform"` tests $\beta_2$ alone, and its `group_coefficient` is then the log
  cumulative odds ratio of the focal against the reference group at the same matching score
  (here about −0.8 for r05: harder for the focal group).
- The categories are the scores that occur, in increasing order; they need not be 0, 1, 2, ….
  On 0 / 1 items the function returns the table of `logistic_dif()`.
- `delta_r2` is the change in Nagelkerke's $R^2$; `pseudo_r2="mckelvey_zavoina"` gives the change
  in the share of latent variance explained, which Zumbo (1999) proposes for ordinal items.

Four more tools look at the same question from other sides.

```python
from flexpyctt import delta_plot, sibtest, standardization_dif

std = standardization_dif(dif_df, group=dif_group, focal="focal", purify=True)
print(std.table.loc[std.table["flagged"], ["item", "std_p_dif", "delta", "effect_size_class"]])
sib = sibtest(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(sib.table.loc[sib.table["flagged"], ["item", "beta", "se", "adj_p"]].round(3))
plot = delta_plot(dif_df, group=dif_group, focal="focal", purify=True)
print(plot.table.loc[plot.table["flagged"], ["item", "delta_reference", "delta_focal", "distance"]])
print(round(plot.intercept, 3), round(plot.slope, 3), round(plot.threshold, 3))
```

- `standardization_dif()` (0 / 1 items) is descriptive: `std_p_dif` is the difference in proportion
  correct between the focal respondents and reference respondents with the same scores, on the
  proportion scale (here −0.16 for q03 and q07). It has no test: an item is flagged when
  $|\text{STD P-DIF}|$ exceeds `threshold` (0.1), and the classes are A below 0.05 and C from 0.1.
  `standardized_mean_difference()` is the same index for ordered items, with a standard error
  and a $z$ test.
- `sibtest()` matches on the other items and corrects the comparison for the difference in
  ability between the groups, which the Mantel–Haenszel test does not do. Its sign is the other
  way round: $\hat\beta>0$ favours the reference group. It takes ordered items as well.
- `delta_plot()` uses no matching score. It compares the items' difficulties in the two groups
  on the delta scale and flags items far from the major axis of the plot (`distance`; negative:
  harder for the focal group than the other items predict). It needs few respondents, but when
  the items differ in discrimination it can mistake a difference in ability for DIF, so use it
  for small samples and prefer the matched methods otherwise.
- The signs differ between the tools: `delta` ($\Delta_{MH}$), `std_p_dif`, `smd` and `distance`
  are negative, and `beta` is positive, when the item is harder for the focal group.

## 8. Errors and warnings

Every exception flexpyctt raises on purpose derives from `FlexpycttError`, and every warning from
`FlexpycttWarning` (`flexpyctt.errors`).

- `SpecificationError` (also a `ValueError`): the request is inconsistent with itself or with the
  data, e.g. an option outside its range, non-numeric responses, or an item with a single observed
  category. Raised before any computation starts.
- `ConvergenceWarning`: estimation stopped without meeting the convergence criterion (e.g.
  `max_iter` reached).
- `HeywoodWarning`: a boundary solution was reached (e.g. a correlation at 1 or a uniqueness at
  its bound).
- `NotPositiveDefiniteWarning`: a correlation matrix (e.g. a pairwise polychoric matrix) was not
  positive definite and was smoothed, or a covariance matrix was singular (`guttman_lambda()`
  then leaves `lambda6` undefined, and `greatest_lower_bound()` sets the unique variances of
  the linearly dependent items to 0).

flexpyirt re-exports the same classes from `flexpyirt.errors`.
