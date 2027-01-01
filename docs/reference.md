# API reference

English | [日本語](reference.ja.md)

The public API of flexpyctt (everything importable with `from flexpyctt import ...`). For the
workflow see the [user guide](guide.md). The docstrings carry the same information plus the
formulas and sources (`help(flexpyctt.polychoric)` and so on).

Apart from the first one or two, arguments of public functions are keyword-only (after `*`).
Functions that draw random numbers take `rng` (an integer seed or a `numpy.random.Generator`).
[flexpyirt](https://takuizum.github.io/flexpyirt/) re-exports the names listed here under the same names, except `polychoric`:
`flexpyirt.polychoric` is a JAX implementation of the same estimator.

Results are immutable dataclasses named `...Result`. Read their attributes, `print()` one for a
one-line description, or call `result.summary(digits=4)` for a plain-text summary: the single
values first, then the tables, with `digits` decimal places. `score_responses`, `item_analysis`
and `distractor_analysis` return a DataFrame.

- **Correlations**: [`polychoric`](#polychoric), [`PolychoricResult`](#polychoricresult)
- **Number of dimensions**: [`parallel_analysis`](#parallel_analysis), [`ParallelAnalysisResult`](#parallelanalysisresult), [`velicer_map`](#velicer_map), [`MAPResult`](#mapresult), [`empirical_kaiser`](#empirical_kaiser), [`EmpiricalKaiserResult`](#empiricalkaiserresult), [`efa`](#efa), [`EFAResult`](#efaresult), [`factor_rotation`](#factor_rotation), [`RotationResult`](#rotationresult), [`schmid_leiman`](#schmid_leiman), [`SchmidLeimanResult`](#schmidleimanresult), [`hull`](#hull), [`HullResult`](#hullresult), [`comparison_data`](#comparison_data), [`ComparisonDataResult`](#comparisondataresult), [`detect`](#detect), [`DetectResult`](#detectresult), [`exploratory_detect`](#exploratory_detect), [`ExploratoryDetectResult`](#exploratorydetectresult), [`dimtest`](#dimtest), [`DimtestResult`](#dimtestresult)
- **Classical item analysis**: [`score_responses`](#score_responses), [`item_analysis`](#item_analysis), [`coefficient_alpha`](#coefficient_alpha), [`AlphaResult`](#alpharesult), [`coefficient_omega`](#coefficient_omega), [`OmegaResult`](#omegaresult), [`distractor_analysis`](#distractor_analysis)
- **Reliability**: [`split_half`](#split_half), [`SplitHalfResult`](#splithalfresult), [`guttman_lambda`](#guttman_lambda), [`GuttmanResult`](#guttmanresult), [`ten_berge_mu`](#ten_berge_mu), [`TenBergeMuResult`](#tenbergemuresult), [`greatest_lower_bound`](#greatest_lower_bound), [`GreatestLowerBoundResult`](#greatestlowerboundresult), [`revelle_beta`](#revelle_beta), [`RevelleBetaResult`](#revellebetaresult), [`reliability_standard_errors`](#reliability_standard_errors), [`ReliabilitySEResult`](#reliabilityseresult), [`bayesian_reliability`](#bayesian_reliability), [`BayesianReliabilityResult`](#bayesianreliabilityresult), [`BayesianReliabilityPrior`](#bayesianreliabilityprior), [`hierarchical_omega`](#hierarchical_omega), [`HierarchicalOmegaResult`](#hierarchicalomegaresult)
- **Conditional standard error of measurement**: [`conditional_sem`](#conditional_sem), [`CSEMResult`](#csemresult)
- **Differential item functioning (observed scores)**: [`mantel_haenszel`](#mantel_haenszel), [`mantel`](#mantel), [`generalized_mantel_haenszel`](#generalized_mantel_haenszel), [`logistic_dif`](#logistic_dif), [`ordinal_logistic_dif`](#ordinal_logistic_dif), [`standardization_dif`](#standardization_dif), [`standardized_mean_difference`](#standardized_mean_difference), [`sibtest`](#sibtest), [`DIFResult`](#difresult), [`delta_plot`](#delta_plot), [`DeltaPlotResult`](#deltaplotresult)
- **Exceptions and warnings**: [`flexpyctt.errors`](#flexpyctterrors)

---

## Correlations

Import: `from flexpyctt import polychoric`.

### `polychoric`

```text
polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10,
           max_iter=100) -> PolychoricResult
```

Polychoric correlation matrix (tetrachoric for binary items) of ordinal responses, by two-step
maximum likelihood ([guide section 2](guide.md#2-polychoric-correlations)): each item's
thresholds come from its marginal proportions, then each pair's correlation maximizes the
likelihood of the pair's table under a discretized bivariate normal (Olsson, 1979). The
bivariate normal probabilities use Owen's (1956) $T$ function. Agrees with lavaan's `lavCor` on
ordered variables.

`flexpyirt.polychoric` has the same arguments and result and computes the same estimator with JAX
(bivariate normal probabilities by Genz's, 2004, algorithm); it also raises `PrecisionError` when
JAX's 64-bit mode is disabled. The two agree to about $10^{-9}$.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | One row per respondent, one column per item. Ordered category codes (any numbers; ascending order is the category order); missing as NaN. Each item needs at least two observed categories; unobserved codes are not categories |
| `smooth` | bool | Smooth a matrix that is not positive definite (psych's `cor.smooth` rule) with a `NotPositiveDefiniteWarning` (default `True`) |
| `zero_cell_correction` | float | For a 2 x 2 table with exactly one empty cell, add this to the diagonal containing the empty cell and subtract it from the other diagonal, keeping the margins (lavaan's default rule). Without it the estimate is $\pm 1$. `0` disables it (default `0.5`) |
| `tol` | float | Convergence criterion on the gradient per observation (default `1e-10`) |
| `max_iter` | int | Maximum Newton iterations per pair (default `100`) |

Missing responses use available cases: thresholds use every observed response to the item, and a
pair's table uses respondents who answered both items.

**Returns**: [`PolychoricResult`](#polychoricresult)

**Raises**: `SpecificationError` (non-numeric data, fewer
than two items, an item with one observed category, a pair with no respondent answering both, or
one item constant among those who did).

**Warns**: `HeywoodWarning` (a pair's likelihood is largest at $|\rho| \to 1$),
`ConvergenceWarning` (a pair did not converge), `NotPositiveDefiniteWarning` (the matrix was
smoothed).

### `PolychoricResult`

Returned by `polychoric()`. Immutable.

| Attribute | Type | Description |
|---|---|---|
| `correlation` | DataFrame | Item x item correlation matrix (smoothed when `smooth=True` and needed) |
| `unsmoothed_correlation` | DataFrame | The pairwise estimates before smoothing |
| `thresholds` | dict[str, ndarray] | Per item, the $K - 1$ thresholds $\tau_k = \Phi^{-1}(P(Y \le k))$ of its $K$ observed categories |
| `categories` | dict[str, ndarray] | Per item, the observed response values in ascending order |
| `n_obs` | DataFrame | Respondents with both responses observed (diagonal: responses to the item) |
| `converged`, `at_boundary`, `zero_cell_corrected` | DataFrame (bool) | Per pair: convergence, maximum at $\lvert\rho\rvert \to 1$ (the estimate is then $\pm\tanh 8$), whether `zero_cell_correction` was applied |
| `smoothed` | bool | Whether smoothing changed the matrix |
| `min_eigenvalue` | float | Smallest eigenvalue of `unsmoothed_correlation` |
| `n_items` | int | Property: the number of items (there is no single number of respondents; `n_obs` is the table per pair) |

## Number of dimensions

These answer "how many dimensions?" as diagnostics; combine several rather than trusting one
([guide section 3](guide.md#3-number-of-dimensions)).

The tools that need a fitted model (`model_parallel_analysis`, `dimensionality`, the local
dependence statistics) are in [flexpyirt](https://takuizum.github.io/flexpyirt/reference/).

### `parallel_analysis`

```text
parallel_analysis(data, *, rng, correlation="polychoric", eigen_type="pca",
                  reference="permutation", n_replications=100, quantile=0.95,
                  zero_cell_correction=0.5) -> ParallelAnalysisResult
```

Horn's (1965) parallel analysis: the leading eigenvalues of the observed correlation matrix that
exceed the `quantile` (Glorfeld, 1995) of eigenvalues from reference data without common factors
are counted.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | Respondents x items (ordered codes, or continuous scores for `correlation="pearson"`); NaN is missing |
| `rng` | int / `numpy.random.Generator` | Seed or generator for the reference data, e.g. `rng=0` |
| `correlation` | `"polychoric"` / `"pearson"` | Correlation of the data and of permutation replications (both smoothed when not positive definite) |
| `eigen_type` | `"pca"` / `"smc"` | Eigenvalues of the correlation matrix, or of the reduced matrix with squared multiple correlations on the diagonal |
| `reference` | `"permutation"` / `"normal"` | Permute each item independently (keeps the marginals; Garrido, Abad & Ponsoda, 2013), or i.i.d. normal data of the same size (Pearson) |
| `n_replications` | int | Number of reference data sets (default `100`) |
| `quantile` | float / None | Quantile in (0, 1) of the reference eigenvalues (default `0.95`); `None` uses the mean |
| `zero_cell_correction` | float | Passed to `polychoric()` |

**Returns**: [`ParallelAnalysisResult`](#parallelanalysisresult)

**Raises**: `SpecificationError` (invalid options or data, fewer than 3 items).

**Warns**: `FlexpyirtWarning` when permutation replications had to be skipped (missing data
leaving a permuted pair without usable responses).

### `ParallelAnalysisResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Number of leading observed eigenvalues above `reference` |
| `observed` | ndarray | Observed eigenvalues, descending |
| `reference`, `reference_mean` | ndarray | Reference quantile (or mean) and mean per position |
| `replications` | ndarray | `(n_replications - n_skipped, p)` reference eigenvalues |
| `correlation` | DataFrame | The observed correlation matrix |
| `eigen_type`, `reference_kind`, `correlation_kind`, `quantile`, `n_skipped` | | Settings used and skipped replications |
| `n_items`, `n_obs` | int | Items and respondents (rows of the data) |

### `velicer_map`

```text
velicer_map(correlation, *, power=4) -> MAPResult
```

Velicer's minimum average partial test: after partialling out the first $m$ principal
components, the average of the off-diagonal partial correlations raised to `power` is minimized
over $m = 0, \dots, p - 1$. `power=2` is the original test (Velicer, 1976), `power=4` the revised
one (Velicer, Eaton & Fava, 2000). `correlation` is a matrix (DataFrame / array) or a
`PolychoricResult`.

### `MAPResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | The minimizing $m$ |
| `statistic` | ndarray | Average partial correlation statistic for $m = 0, \dots, p - 1$ (NaN once a partial variance is 0) |
| `power` | int | 2 or 4 |
| `n_items` | int | Number of variables |

### `empirical_kaiser`

```text
empirical_kaiser(correlation, *, n_obs=None) -> EmpiricalKaiserResult
```

Empirical Kaiser criterion (Braeken & van Assen, 2017): the $j$-th eigenvalue is compared with
$\max\{(1+\sqrt{p/n})^2 (p-\sum_{i<j}\lambda_i)/(p-j+1),\ 1\}$. `n_obs` is required unless
`correlation` is a `PolychoricResult` (whose smallest pairwise $n$ is used).

### `EmpiricalKaiserResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Number of leading eigenvalues above the reference |
| `eigenvalues`, `reference` | ndarray | Eigenvalues and reference values |
| `n_obs` | int | Sample size used |
| `n_items` | int | Number of variables |

### `efa`

```text
efa(correlation, *, n_factors, method="uls", n_obs=None, rotation="none",
    normalize=False, n_starts=1, rng=None) -> EFAResult
```

Exploratory factor analysis of a correlation matrix (DataFrame, array or `PolychoricResult`) by
ULS (minres; Harman & Jones, 1966) or ML (Jöreskog, 1967), minimizing over the uniquenesses from
$1 - \mathrm{SMC}$ within $[0.005, \max(1, \mathrm{SMC})]$, as psych's `fa(rotate = "none")` and
EFAtools' `EFA(rotation = "none")`. With `n_obs` (default for a `PolychoricResult`: its smallest
pairwise $n$) the fit includes the Bartlett-corrected $\chi^2$, its $p$-value, CFI and RMSEA; CAF
and $df$ are always reported. Warns `HeywoodWarning` when a uniqueness reaches its bound and
`ConvergenceWarning` when the solution is not a minimum.

`converged` says whether the returned uniquenesses are a minimum of the bounded problem: the
gradient of the objective is zero (to $10^{-5}$) at every uniqueness inside the bounds, and a
uniqueness on a bound may keep a gradient that points outwards, so a Heywood case can be
converged. It does not depend on the message the optimizer ended with. (In 0.1 it was the
optimizer's own flag, which was sometimes false at a minimum and, rarely, true away from one;
the loadings are the same.)

`rotation` is `"none"` (the default: the unrotated solution, as before), `"varimax"`,
`"quartimax"`, `"oblimin"`, `"geomin"` or `"promax"`; `normalize`, `n_starts` and `rng` are those
of [`factor_rotation`](#factor_rotation), which does the rotation with its defaults for the other
options. `loadings` is then the rotated pattern, `rotated` holds the whole
[`RotationResult`](#rotationresult), and uniquenesses, communalities and fit are those of the
unrotated solution, which a rotation does not change.

### `EFAResult`

| Attribute | Type | Description |
|---|---|---|
| `loadings` | DataFrame | Loadings: unrotated, with columns signed to non-negative sums, or the rotated pattern |
| `uniquenesses`, `communalities` | Series | $\psi_i$ and $h_i^2$ |
| `fit` | dict | `caf`, `df` and, with `n_obs`, `chi2`, `p`, `cfi`, `rmsea` |
| `method`, `heywood`, `objective` | | Estimator and diagnostics of the factor analysis |
| `converged` | bool | Whether the solution is a minimum (the projected gradient is zero to $10^{-5}$) |
| `rotation` | str | The rotation (`"none"` without one) |
| `rotated` | RotationResult or None | The rotation in full; `None` without one |
| `factor_correlations`, `structure` | DataFrame | Properties: $\Phi$ (the identity when unrotated or rotated orthogonally) and the structure $L\Phi$ |
| `n_items`, `n_obs` | int, int or None | Variables, and the sample size used for the fit indices (`None` when it was not given) |

### `factor_rotation`

```text
factor_rotation(loadings, *, method="oblimin", normalize=False, gamma=0.0,
                epsilon=0.01, power=4.0, n_starts=1, rng=None,
                max_iter=10000, tol=1e-10) -> RotationResult
```

Rotates a matrix of loadings $A$ (items × factors; for example `efa(...).loadings`) to simple
structure. The rotation matrix $M$ gives the pattern $L=AM$, the factor correlations
$\Phi=(M^\top M)^{-1}$ and the structure $L\Phi$; $L\Phi L^\top=AA^\top$, so the fit of the factor
model does not change. `method`:

| `method` | Kind | Criterion minimized |
|---|---|---|
| `"varimax"` | orthogonal | $-\tfrac14\sum_r\sum_i(l_{ir}^2-\overline{l^2_{\cdot r}})^2$ (Kaiser, 1958) |
| `"quartimax"` | orthogonal | $-\tfrac14\sum_{i,r}l_{ir}^4$ |
| `"oblimin"` | oblique | $\tfrac14\sum_{r\ne s}\bigl(\sum_i l_{ir}^2l_{is}^2-\tfrac{\gamma}{p}\sum_i l_{ir}^2\sum_i l_{is}^2\bigr)$; `gamma=0` (the default) is quartimin |
| `"geomin"` | oblique | $\sum_i\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$ with `epsilon` (default 0.01) |
| `"promax"` | oblique | none: varimax to $V$, then the least-squares fit to the target $V\circ\lvert V\rvert^{m-1}$ with $m$ = `power` (Hendrickson & White, 1964) |

The four criteria are minimized by the gradient projection algorithm (Jennrich, 2001, 2002;
Bernaards & Jennrich, 2005) until the projected gradient is below `tol`. These are GPArotation's
`Varimax()`, `quartimax()`, `oblimin(gam = )` and `geominQ(delta = )`; promax is psych's
`Promax()`.

- `normalize=True` applies Kaiser normalization: the rotation is found for the loadings with each
  row divided by the root of its communality and applied to the loadings as given. The default
  is `False` for every method. R's defaults differ by function: `stats::varimax()` and psych's
  `fa(rotate = "varimax")` normalize, GPArotation does not. For promax, `normalize=True` is
  psych's `kaiser(rotate = "Promax")`, which is the `rotate = "promax"` of its `fa()`;
  `stats::promax()` normalizes in its varimax step only and is reproduced by neither setting.
- Rotation criteria have local minima. The first start is the loadings as given, so the default
  `n_starts=1` is deterministic; with `n_starts` above 1 the other starts are random orthogonal
  matrices (`rng`) and the solution with the smallest criterion is kept. psych's `fa()` takes
  the best of 20 random starts by default.
- The order and signs of rotated factors are arbitrary: each factor is reflected so that its
  loadings sum to a non-negative number, and the factors are ordered by decreasing sum of
  squared loadings and named `F1`, `F2`, …
- With one factor there is nothing to rotate. Warns `ConvergenceWarning` when a rotation does
  not converge in `max_iter` iterations.

### `RotationResult`

| Attribute | Type | Description |
|---|---|---|
| `loadings` | DataFrame | The pattern $L$ (items × factors) |
| `factor_correlations` | DataFrame | $\Phi$; the identity for an orthogonal rotation |
| `structure` | DataFrame | $L\Phi$, the correlations of items and factors |
| `rotation_matrix` | DataFrame | $M$, with $L=AM$ |
| `criterion` | float | The criterion at the solution (of the normalized loadings with `normalize=True`; of the varimax step for promax) |
| `converged`, `n_iter` | bool, int | Of the start that was kept |
| `method`, `normalize`, `n_starts` | | As given |
| `n_items`, `n_factors` | int | Size of the loading matrix |

### `schmid_leiman`

```text
schmid_leiman(loadings, *, factor_correlations) -> SchmidLeimanResult
```

The Schmid–Leiman transformation (Schmid & Leiman, 1957) of an oblique solution: the pattern $F$
(`loadings`) and the factor correlations $\Phi$, for example the `loadings` and
`factor_correlations` of `efa(..., rotation="oblimin")`. One second-order general factor is
fitted to $\Phi$ (ULS, loadings $\boldsymbol\gamma$), and the items get loadings on that general
factor and on group factors that are all uncorrelated:
$\mathbf g=F\boldsymbol\gamma$ and $F^*=F\operatorname{diag}(\sqrt{1-\gamma_r^2})$. This is psych's
`schmid()`.

- With three factors the second-order model is just identified. With two it is not: the two
  second-order loadings are set equal in absolute value, $\sqrt{\lvert\phi_{12}\rvert}$ (psych's
  `option = "equal"`), with a `FlexpycttWarning`. With one factor it is the general factor.
- The general factor is signed so that its loadings sum to a non-negative number.
- With uncorrelated factors there is no general factor and its loadings are zero.
- Warns `HeywoodWarning` when the second-order solution is at a bound (a first-order factor that
  the general factor explains completely; its group loadings are then zero).

### `SchmidLeimanResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | Per item: `general`, one column per group factor (named as the columns of `loadings`), `communality` and `uniqueness` of the first-order solution, and `general_share`, $g_j^2$ over the communality |
| `second_order_loadings` | Series | $\boldsymbol\gamma$, the loadings of the first-order factors on the general factor |
| `heywood`, `converged` | bool | Of the second-order factor analysis |
| `n_items`, `n_factors` | int | Size of the loading matrix |

### `hull`

```text
hull(correlation, *, n_obs=None, max_factors=None, rng=None, method="uls",
     fit_index="caf", n_replications=1000) -> HullResult
```

Hull method (Lorenzo-Seva, Timmerman & Kiers, 2011), as EFAtools' `HULL()`: solutions with
$k = 0, \dots, J$ factors are placed by fit (CAF, CFI or $1-$RMSEA) and degrees of freedom; on the
upper convex boundary the selected $k$ maximizes the scree ratio
$st_k = \frac{(f_k - f_{k-1})/(df_k - df_{k-1})}{(f_{k+1} - f_k)/(df_{k+1} - df_k)}$. By default
$J$ is one more than parallel analysis (needs `rng` and `n_obs`), capped for positive degrees of
freedom. At least 6 variables.

### `HullResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Selected number of factors |
| `table` | DataFrame | `n_factors`, `fit`, `df`, `st`, `on_hull`, `heywood`, `converged` per $k$ |
| `fit_index`, `method`, `max_factors` | | Settings used |
| `n_items`, `n_obs` | int, int or None | Variables, and the sample size used (`None` when it was not given) |

### `comparison_data`

```text
comparison_data(data, *, rng, max_factors=None, n_population=10000, n_replications=500,
                alpha=0.30, max_iter=50) -> ComparisonDataResult
```

Comparison-data method (Ruscio & Roche, 2012), as EFAtools' `CD()`. For $k = 1, 2, \dots$ a
population with $k$ common factors that reproduces the observed Pearson correlations and every
variable's distribution is generated (Ruscio & Kaczetow, 2008); `n_replications` samples of the
data's size are drawn and the RMSE between their eigenvalues and the observed ones is recorded. A
factor is added while a one-sided Mann–Whitney test at `alpha` says it lowers the RMSE. Complete
numeric data.

*Deprecated*: until 0.1 `n_replications` was called `n_samples`. The former keyword is still
accepted, with a `DeprecationWarning`, and will be removed in 0.3; passing both raises
`SpecificationError`.

### `ComparisonDataResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Suggested number of factors |
| `rmse` | DataFrame | Eigenvalue RMSE per sample (rows) and tested $k$ (columns) |
| `p_values` | Series | Rank-sum $p$ for $k$ vs $k - 1$ ($k \ge 2$) |
| `population_rmse` | Series | How well each population reproduces the observed correlations |
| `max_factors` | int | Largest $k$ that could be tested |
| `n_items`, `n_obs` | int | Variables and respondents |

### `detect`

```text
detect(data, clusters) -> DetectResult
```

Confirmatory DETECT (Zhang & Stout, 1999) for a given partition of the items. The conditional
covariance of each pair is the average of its covariances given the total score and given the
rest score; DETECT $= 100 \times$ the mean of $\delta_{ij}\,\mathrm{ccov}_{ij}$ ($\delta = 1$
within a cluster, $-1$ across), with ASSI and RATIO (Zhang, 2007). `data` must be complete
numeric item scores; `clusters` is a mapping item → label or labels in column order. A common
reading (Jang & Roussos, 2007; Zhang, 2007): DETECT $< 0.2$ essentially unidimensional,
$0.2$–$0.4$ weak, $0.4$–$1$ moderate, $> 1$ strong; ASSI $> 0.25$ or RATIO $> 0.36$ an essential
deviation for the partition.

### `DetectResult`

| Attribute | Type | Description |
|---|---|---|
| `indices` | DataFrame | Rows `DETECT`, `ASSI`, `RATIO`, `MADCOV100`, `MCOV100`; columns `unweighted`, `weighted` |
| `detect`, `assi`, `ratio` | float | Unweighted indices |
| `conditional_covariance` | DataFrame | Item x item conditional covariances |
| `clusters` | Series | Partition used |
| `n_obs` | int | Respondents |
| `n_items` | int | Items |

### `exploratory_detect`

```text
exploratory_detect(data, *, max_clusters=4, rng=None,
                   estimation_rows=None) -> ExploratoryDetectResult
```

Splits the rows into an estimation half and a validation half (`rng` for a random split, or
`estimation_rows`), clusters the items on the estimation half by Ward's method on
$\max(\mathrm{ccov}) - \mathrm{ccov}$, and reports DETECT, ASSI and RATIO of every partition
into $2, \dots,$ `max_clusters` clusters on both halves.

### `ExploratoryDetectResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | Per number of clusters: `cluster_sizes` and `DETECT` / `ASSI` / `RATIO` on the estimation and validation halves |
| `clusters` | dict[int, Series] | Partition for each number of clusters |
| `n_clusters` | int | Number of clusters with the largest estimation-half DETECT |
| `estimation_rows`, `validation_rows` | ndarray | Row positions of the halves |
| `n_items`, `n_obs` | int | Items and respondents (both halves) |

### `dimtest`

```text
dimtest(data, *, rng, assessment_items=None, training_fraction=1/3, n_replications=100,
        min_group=20, max_assessment_size=None) -> DimtestResult
```

DIMTEST (Stout, 1987; Nandakumar & Stout, 1993; Stout, Froelich & Gao, 2001) for complete binary
data. The items are split into an assessment subtest (AT) and a partitioning subtest (PT); given
the PT score, the AT items' covariances are near zero under essential unidimensionality. Their
standardized sum $T_L$ is corrected by its mean in $B$ = `n_replications` unidimensional data
sets generated from kernel-smoothed item response functions,
$T = (T_L - \bar T_G)/\sqrt{1 + 1/B}$, and $p = 1 - \Phi(T)$. Without `assessment_items` the AT is chosen by conditional covariances
(DETECT) on a random `training_fraction` of the respondents and the test uses the rest. The test
is conservative (type I error below the nominal level in simulations): a small $p$ is strong
evidence of a second dimension, a large $p$ only weak evidence for unidimensionality.

*Deprecated*: until 0.1 `n_replications` was called `n_bootstrap`. The former keyword is still
accepted, with a `DeprecationWarning`, and will be removed in 0.3; passing both raises
`SpecificationError`.

### `DimtestResult`

| Attribute | Type | Description |
|---|---|---|
| `statistic`, `p_value` | float | $T$ and $1 - \Phi(T)$ |
| `t_l`, `t_g` | float, ndarray | $T_L$ and the bootstrap $T_L$ values |
| `assessment_items`, `partitioning_items` | list[str] | AT and PT |
| `n_groups` | int | PT-score groups used |
| `training_rows`, `test_rows` | ndarray | Rows used to choose the AT and to test |
| `n_items`, `n_obs` | int | Items (AT and PT together) and respondents (training and test rows together) |

## Classical item analysis

Import: `from flexpyctt import item_analysis, ...`. Model-free item statistics, coefficient alpha
and omega, and option analysis ([guide section 5](guide.md#5-classical-item-analysis)). Missing
responses are NaN.

### `score_responses`

```text
score_responses(data, *, key, missing="incorrect") -> DataFrame
```

Score raw responses with an answer key: 1 if the respondent chose the item's keyed option, else 0
(psych's `score.multiple.choice(score = FALSE)`).

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | One row per respondent, one column per item; chosen options in any codes (numbers or strings); NaN / None is missing |
| `key` | mapping / Series / sequence | Correct option per item (by item name, or in column order). Compared with `==`, so the key must use the data's codes and types |
| `missing` | `"incorrect"` / `"keep"` | Score a missing response 0 (integer result) or keep it NaN (float result) (default `"incorrect"`) |

**Raises**: `SpecificationError` (the key does not name exactly the data's items, or a key entry
is missing). **Warns**: `FlexpycttWarning` (nobody chose some item's keyed option, often a key in
the wrong codes).

### `item_analysis`

```text
item_analysis(data, *, correlation="pearson", missing="pairwise") -> DataFrame
```

One row per item: `item`, `n` (observed scores), `n_categories` (distinct observed scores),
`mean`, `sd` ($n-1$ denominator), `difficulty` (mean divided by the largest observed score, so
an item whose top category nobody reached is divided by a smaller maximum; the proportion correct
for 0 / 1 items), `item_total`, `item_rest` (correlation with the total score
and with the total of the other items) and `alpha_if_deleted` (NaN with two items).

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | Item scores (0 / 1 or ordered category scores, at least 0); at least two items |
| `correlation` | `"pearson"` / `"polyserial"` | Pearson (point-biserial for 0 / 1 items) or polyserial (biserial for 0 / 1 items) correlations; the polyserial is the two-step estimator $r\,\sigma_j/\sum_k\phi(\tau_{jk})$ (Olsson, Drasgow & Dorans, 1982), polycor's `polyserial(ML = FALSE)` (default `"pearson"`) |
| `missing` | `"pairwise"` / `"listwise"` | Pairwise-complete covariances and each item's observed scores, or complete rows only (default `"pairwise"`) |

The correlations are computed from the item covariance matrix $C$:
$c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ and its counterpart without item $j$, which equal the
Pearson correlations with the total and rest scores on complete data. With missing data psych's
`alpha()` reports the same `r.drop`, but its `raw.r` correlates with each respondent's sum of
observed scores.

**Raises**: `SpecificationError` (non-numeric or negative scores, a constant item, a pair of items
with fewer than two joint observations). **Warns**: `HeywoodWarning` (a polyserial estimate
outside $[-1, 1]$, set to $\pm1$).

### `coefficient_alpha`

```text
coefficient_alpha(data, *, missing="pairwise", confidence_level=0.95) -> AlphaResult
```

Coefficient alpha (Cronbach, 1951; KR-20 for 0 / 1 items),
$\alpha=\frac{k}{k-1}\bigl(1-\operatorname{tr}C/\mathbf 1^\top C\mathbf 1\bigr)$, standardized alpha
from the correlation matrix, and Feldt's interval
$\bigl[1-(1-\alpha)F_{1-\gamma/2},\,1-(1-\alpha)F_{\gamma/2}\bigr]$ with $F$ quantiles on
$(n-1,(n-1)(k-1))$ degrees of freedom (Feldt, Woodruff & Salih, 1987). Agrees with psych's
`alpha()`. `missing` as in `item_analysis()`; under `"pairwise"` the Feldt $n$ is the number of
respondents with at least one response.

### `AlphaResult`

| Attribute | Type | Description |
|---|---|---|
| `alpha`, `standardized_alpha` | float | Alpha and standardized alpha |
| `confidence_interval`, `confidence_level` | tuple, float | Feldt's (lower, upper) interval and its level |
| `n_items`, `n_obs` | int | Items and respondents used (rows without any response are dropped; psych counts every row) |
| `if_deleted` | DataFrame | Per item, `alpha` and `standardized_alpha` without it (NaN with two items) |

### `coefficient_omega`

```text
coefficient_omega(data, *, correlation="pearson") -> OmegaResult
```

Omega total of a one-factor model: ULS (minres) loadings $\lambda_j$ fitted to the item
correlation matrix $R$, and $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$ with
$s_j=\operatorname{sign}(\lambda_j)$ (McDonald, 1999; Revelle & Zinbarg, 2009), psych's
`omega(nfactors = 1)$omega.tot` with its default `flip = TRUE`. Items that load negatively are
thus reversed (with a `FlexpycttWarning` and listed in `reversed_items`); reverse-score or drop
them first to get the omega of the total as scored. `correlation` is
`"pearson"` (pairwise-complete) or `"polychoric"` ([`polychoric`](#polychoric) with its defaults);
a matrix that is not positive definite is smoothed with a `NotPositiveDefiniteWarning`. At least
three items. Hierarchical omega and the omega total of a model with several factors are in
[`hierarchical_omega`](#hierarchical_omega).

### `OmegaResult`

| Attribute | Type | Description |
|---|---|---|
| `omega` | float | $\omega_t$ |
| `loadings`, `uniquenesses` | Series | One-factor loadings (signed to a non-negative sum) and $1-\lambda_j^2$ |
| `correlation` | DataFrame | The correlation matrix the factor was fitted to (items as scored) |
| `reversed_items` | tuple of str | Items with a negative loading, reversed before computing `omega` |
| `n_items`, `n_obs` | int | Items and respondents used (rows without any response are dropped) |

### `distractor_analysis`

```text
distractor_analysis(data, *, key, n_groups=3) -> DataFrame
```

Option analysis of multiple-choice responses. Responses are scored with `key` (missing scores 0)
to give the total score $T$. One row per item and option (observed options and the key):
`item`, `option`, `is_key`, `n`, `proportion` (of the item's respondents), `point_biserial`
(choosing the option against the rest score $T - x_j$), `mean_score` (mean $T$ of those who chose
it) and `proportion_group_1` ... `proportion_group_<n_groups>`: the proportion choosing it in
total-score groups from low to high, cut at the quantiles of $T$ as R's
`cut(T, quantile(T, 0:G / G), include.lowest = TRUE)` (ties stay in one group). Raises
`SpecificationError` when the quantiles are not distinct (use fewer groups).

## Reliability

Import: `from flexpyctt import split_half, ...`. Coefficients for the reliability of the total
score beyond alpha and omega: split-half coefficients and lower bounds, with their standard errors
and a Bayesian estimate
([guide section 6](guide.md#6-reliability-bounds-and-the-conditional-standard-error)). Missing
responses are NaN; `missing` says which respondents a function uses.

### `split_half`

```text
split_half(data, *, first_half=None, missing="pairwise") -> SplitHalfResult
```

Split-half reliability of the total score for one split of the items. With half scores $A$ and
$B$ and $X=A+B$ (variances and covariance from the item covariance matrix):
$r_{AB}=\sigma_{AB}/(\sigma_A\sigma_B)$, the Spearman–Brown coefficient
$\rho_{SB}=2r_{AB}/(1+r_{AB})$, and the Flanagan–Rulon / Guttman coefficient
$\lambda_4=4\sigma_{AB}/\sigma_X^2$, which does not assume halves with equal variances
($\lambda_4\le\rho_{SB}$).

| Argument | Default | Description |
|---|---|---|
| `first_half` | `None` | Items of the first half; the others form the second. Default: items in odd positions against items in even positions |
| `missing` | `"pairwise"` | `"pairwise"` (pairwise-complete covariances) or `"listwise"` |

### `SplitHalfResult`

| Attribute | Type | Description |
|---|---|---|
| `correlation` | float | $r_{AB}$ |
| `spearman_brown` | float | $\rho_{SB}$ |
| `guttman` | float | $\lambda_4$ of the split |
| `halves` | tuple of list[str] | The items of the two halves |
| `n_items`, `n_obs` | int | Items and respondents used |

### `guttman_lambda`

```text
guttman_lambda(data, *, missing="pairwise", max_splits=100_000, rng=None) -> GuttmanResult
```

Guttman's (1945) six lower bounds to the reliability of the total score, from the item
covariance matrix $C$ ($\sigma_X^2=\mathbf 1^\top C\mathbf 1$, $k$ items):
$\lambda_1=1-\operatorname{tr}C/\sigma_X^2$;
$\lambda_2=\lambda_1+\sqrt{\tfrac{k}{k-1}\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$;
$\lambda_3=\tfrac{k}{k-1}\lambda_1$ (coefficient alpha);
$\lambda_4=\max 4\sigma_{AB}/\sigma_X^2$ over the splits into halves of $\lfloor k/2\rfloor$ and
$\lceil k/2\rceil$ items;
$\lambda_5=\lambda_1+2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$;
$\lambda_6=1-\sum_j e_j^2/\sigma_X^2$ with $e_j^2=1/(C^{-1})_{jj}$.

| Argument | Default | Description |
|---|---|---|
| `missing` | `"pairwise"` | `"pairwise"` or `"listwise"` |
| `max_splits` | `100_000` | Largest number of splits to examine. With more distinct splits (more than 20 items), this many random splits are examined instead and `lambda4` is the largest coefficient found |
| `rng` | `None` | Generator or seed, used only when the splits are sampled |

The maximized $\lambda_4$ capitalizes on chance in a sample and can overestimate the
reliability, the more so with many items and few respondents. `lambda6` is NaN, with a
`NotPositiveDefiniteWarning`, when the covariance matrix is not positive definite. psych:
`splitHalf(covar = TRUE)`, `guttman()`.

The result also has `lambda5_prime`, psych's modification of $\lambda_5$ (`lambda.5p` of
`guttman()`): $\lambda_5'=\lambda_1+\tfrac{k}{k-1}\,2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$.
It is **not a lower bound to reliability**: for $k$ parallel items with reliability 1 it is
$(k-1)/k+2/(k\sqrt{k-1})$, which is 1.5 for two items and 1.039 for four, and it can exceed
the [greatest lower bound](#greatest_lower_bound). It is reported because psych reports it.

### `GuttmanResult`

| Attribute | Type | Description |
|---|---|---|
| `lambda1` … `lambda6` | float | The six lower bounds |
| `lambdas` | Series | The same, indexed `lambda1` … `lambda6` |
| `min_split_half`, `mean_split_half` | float | Smallest and average split-half coefficient over the splits examined |
| `max_split`, `min_split` | tuple of list[str] | The splits with the largest and smallest coefficient |
| `n_splits`, `exhaustive` | int, bool | Splits examined, and whether they are all the distinct splits |
| `n_items`, `n_obs` | int | Items and respondents used |
| `lambda5_prime` | float | psych's $\lambda_5'$; not a lower bound, and not in `lambdas` |

### `ten_berge_mu`

```text
ten_berge_mu(data, *, max_order=3, missing="pairwise") -> TenBergeMuResult
```

ten Berge and Zegers' (1978) series of lower bounds to the reliability of the total score. With
$k$ items, the item covariance matrix $C$, $\sigma_X^2=\mathbf 1^\top C\mathbf 1$ and
$p_h=\sum_{i\ne j}c_{ij}^{2^h}$,

$$\mu_r=\frac{1}{\sigma_X^2}\Bigl(p_0+\bigl(p_1+\bigl(p_2+\dots+\bigl(p_{r-1}+
\bigl(\tfrac{k}{k-1}p_r\bigr)^{1/2}\bigr)^{1/2}\dots\bigr)^{1/2}\bigr)^{1/2}\Bigr).$$

$\mu_0$ is coefficient alpha, $\mu_1$ is Guttman's $\lambda_2$, and
$\mu_0\le\mu_1\le\mu_2\le\dots$; none exceeds the
[greatest lower bound](#greatest_lower_bound). The series gains little after $\mu_2$.

| Argument | Default | Description |
|---|---|---|
| `max_order` | `3` | The largest $r$; the result holds $\mu_0,\dots,\mu_r$ |
| `missing` | `"pairwise"` | `"pairwise"` or `"listwise"` |

psych: `tenberge()` ($\mu_0$ to $\mu_3$).

### `TenBergeMuResult`

| Attribute | Type | Description |
|---|---|---|
| `mu` | Series | $\mu_0,\dots,\mu_r$, indexed `mu0` … `mu<r>` |
| `n_items`, `n_obs` | int | Items and respondents used |

### `greatest_lower_bound`

```text
greatest_lower_bound(data, *, missing="listwise", tol=1e-10,
                     max_iter=500) -> GreatestLowerBoundResult
```

The greatest lower bound (glb) to the reliability of the total score. The reliability is
$1-\sum_j\theta_j/\sigma_X^2$ for the unknown error variances $\theta_j$, and classical test
theory restricts them only by $\theta_j\ge0$ and by a positive semidefinite covariance matrix
of the true scores, $C-\operatorname{diag}(\boldsymbol\theta)$. The smallest reliability
compatible with the item covariance matrix $C$ is therefore

$$\mathrm{glb}=1-\frac{1}{\sigma_X^2}\max_{\mathbf u}\Bigl\{\sum_ju_j:\ C-\operatorname{diag}(\mathbf u)\succeq0,\ \mathbf u\ge\mathbf 0\Bigr\}$$

(Jackson & Agunwamba, 1977; Bentler & Woodward, 1980; ten Berge, Snijders & Zegers, 1981):
constrained minimum-trace factor analysis. No lower bound computed from $C$ alone
($\lambda_1$–$\lambda_6$, alpha, $\mu_r$) is larger.

| Argument | Default | Description |
|---|---|---|
| `missing` | `"listwise"` | `"listwise"`, or `"pairwise"` when the pairwise-complete covariance matrix is positive semidefinite (otherwise `SpecificationError`) |
| `tol` | `1e-10` | Largest `gap` at which the iteration stops |
| `max_iter` | `500` | Largest number of Newton steps |

- **How it is solved.** The problem is a semidefinite programme. It is solved by a barrier
  method: Newton steps on
  $\sum_ju_j+\mu\log\det(C-\operatorname{diag}\mathbf u)+\mu\sum_j\log u_j$ for decreasing
  $\mu$, on the items scaled to unit variance. Every iterate satisfies the constraints, and
  each comes with a feasible point of the dual programme, whose value is an upper limit for
  $\sum_ju_j$. `gap` is the distance between the two divided by $\sigma_X^2$, so the exact glb
  lies between `glb - gap` and `glb`.
- **Sampling bias.** The glb of a sample overestimates the glb of the population, because the
  maximization capitalizes on chance. The bias grows with the number of items and shrinks
  slowly with the number of respondents (Shapiro & ten Berge, 2000; ten Berge & Sočan, 2004);
  with no more respondents than items the glb is 1. No bias correction is applied.
- **Boundary solutions.** A unique variance near 0 (an item whose variance is all true
  variance) or equal to the item's variance (an item uncorrelated with the others) is a
  solution like any other and raises no warning.
- **Singular covariance matrix.** With linearly dependent items the unique variances of the
  items in a dependency are 0, the others are found from the rest of the problem, and a
  `NotPositiveDefiniteWarning` is raised. A `ConvergenceWarning` is raised when `gap` did not
  reach `tol`; the result then still holds a feasible solution and its gap.
- **How it was checked.** Against psych's `glb.algebraic()`, which solves the same programme
  with the R package Rcsdp, against a solution of the dual programme by another algorithm
  written in base R, and against closed forms and the other bounds. psych's `glb.fa()` is an
  approximation by factor analysis and gives other values.

### `GreatestLowerBoundResult`

| Attribute | Type | Description |
|---|---|---|
| `glb` | float | The greatest lower bound, $1-\sum_ju_j/\sigma_X^2$; the exact value is in `[glb - gap, glb]` |
| `unique_variances` | Series | $\mathbf u$, one value per item: the largest error variances compatible with $C$ |
| `gap` | float | Duality gap over $\sigma_X^2$: a proven limit on how far `glb` is above the exact value |
| `min_eigenvalue` | float | Smallest eigenvalue of $C-\operatorname{diag}(\mathbf u)$ (0 or above, up to rounding) |
| `converged` | bool | Whether `gap` reached `tol` |
| `n_iter` | int | Newton steps taken |
| `n_items`, `n_obs` | int | Items and respondents used |

### `revelle_beta`

```text
revelle_beta(data, *, missing="pairwise", method="auto", max_splits=10_000_000,
             hadamard_power=2) -> RevelleBetaResult
```

Revelle's (1979) beta, the worst split-half coefficient, as defined by Bauer (2026). With $p$
items, item correlation matrix $R$ and a split of the items into sets $j$ and $j'$ of $p_j$ and
$p_{j'}$ items (any sizes):
$\beta=\min_{(j,j')}\dfrac{\lVert R_{jj'}\rVert_{1,1}/(p_jp_{j'})}{\lVert R\rVert_{1,1}/p^2}$,
the mean absolute correlation between the two sets over the mean absolute entry of $R$ (its
unit diagonal included), minimized over all $2^{p-1}-1$ splits. When all correlations are equal,
beta equals the standardized alpha; it falls below alpha as the items form clusters that are
only weakly related, or when one item is only weakly related to the rest.

| Argument | Default | Description |
|---|---|---|
| `missing` | `"pairwise"` | `"pairwise"` (pairwise-complete covariances, scaled to correlations) or `"listwise"` |
| `method` | `"auto"` | `"exhaustive"`: every split, so beta is exact. `"hcsvd"`: the candidate splits of HC-SVD (Bauer, 2026). `"auto"`: exhaustive when there are at most `max_splits` splits, HC-SVD otherwise |
| `max_splits` | `10_000_000` | Largest number of splits to enumerate (24 items have 8,388,607). Above it `"auto"` switches to HC-SVD and `"exhaustive"` raises |
| `hadamard_power` | `2` | Element-wise power of the correlation matrix whose sparse eigenvectors give the HC-SVD candidates |

- Beta is not `guttman_lambda().min_split_half`. That is the smallest
  $4\sigma_{AB}/\sigma_X^2$ over splits into halves of equal size on the covariance matrix
  (psych's `splitHalf()$minrb`); beta is defined on the correlation matrix, so it is the
  coefficient of the standardized items, and its two sets can have any sizes.
- The definition uses absolute correlations: reversing an item changes neither beta nor the
  worst split, so reverse-keyed items need not be rescored here, and negative correlations
  count with their size.
- The HC-SVD search takes the zero against non-zero components of sparse approximations of the
  eigenvectors of the correlation matrix as candidate splits, and then moves single items
  between the two sets while that lowers the coefficient. It is guaranteed to find the worst
  split only under a condition that cannot be checked without knowing that split (Bauer, 2026,
  Theorem 2.2): in general its value is an upper bound of beta, usually equal or close to it,
  and `exhaustive` is `False`.

blox: `bd.approx()` with `hc.beta()`.

### `RevelleBetaResult`

| Attribute | Type | Description |
|---|---|---|
| `beta` | float | The smallest split coefficient found: beta when `exhaustive`, otherwise a value not below it |
| `split` | tuple of list[str] | The two item sets of the worst split; the first holds the first item |
| `between_correlation` | float | Mean absolute correlation between the two sets of that split |
| `mean_correlation` | float | Mean absolute entry of the correlation matrix, its unit diagonal included |
| `n_splits`, `exhaustive` | int, bool | Splits evaluated (with HC-SVD, candidates, repeats included), and whether they are all the splits |
| `n_items`, `n_obs` | int | Items and respondents used |

### `reliability_standard_errors`

```text
reliability_standard_errors(data, *, first_half=None, missing="listwise",
                            confidence_level=0.95) -> ReliabilitySEResult
```

Distribution-free standard errors and Wald confidence intervals (van der Ark, 2025) of Guttman's
$\lambda_1$ and $\lambda_2$, coefficient alpha ($\lambda_3$) and the Spearman–Brown split-half
coefficient, and for each item of the item–rest correlation and of alpha without the item. The
frequencies $\mathbf n$ of the observed response patterns are taken to be multinomial and nothing
else is assumed. For a coefficient $\hat\theta = g(\mathbf n)$ with Jacobian $G$ the delta method
gives $\widehat{\operatorname{Var}}(\hat\theta) = G\,(D(\mathbf n) - \mathbf n \mathbf n^\top / N)\,
G^\top$; written per respondent, with $\mathbf z_n$ the centred item scores, $C$ the covariance
matrix and $\Gamma = \partial g / \partial C$,

$$\widehat{\mathrm{SE}}(\hat\theta) = \sqrt{\sum_n e_n^2 - \frac{1}{N} \Bigl(\sum_n e_n\Bigr)^2},
\qquad e_n = \frac{\mathbf z_n^\top \Gamma\, \mathbf z_n - \operatorname{tr}(\Gamma C)}{N - 1}.$$

With $k$ items, $t = \operatorname{tr} C$, $\sigma_X^2 = \mathbf 1^\top C \mathbf 1$, $C^*$ the
matrix $C$ with a zero diagonal and $q = \sqrt{\tfrac{k}{k-1} \sum_{i \ne j} c_{ij}^2}$,

$$\Gamma_{\lambda_1} = \frac{t}{\sigma_X^4} \mathbf 1 \mathbf 1^\top - \frac{1}{\sigma_X^2} I, \qquad
\Gamma_{\alpha} = \frac{k}{k-1} \Gamma_{\lambda_1}, \qquad
\Gamma_{\lambda_2} = \Gamma_{\lambda_1} + \frac{k}{k-1} \frac{C^*}{q\, \sigma_X^2}
- \frac{q}{\sigma_X^4} \mathbf 1 \mathbf 1^\top,$$

and for two scores $A$ and $B$ with correlation $r$ (the two halves, or an item and the sum of
the other items)

$$e_n^{(r)} = \frac{1}{N-1} \Bigl(\frac{a_n b_n}{S_A S_B} - \frac{r\, a_n^2}{2 S_A^2}
- \frac{r\, b_n^2}{2 S_B^2}\Bigr), \qquad e_n^{(\rho_{SB})} = \frac{2}{(1 + r)^2}\, e_n^{(r)},
\qquad \rho_{SB} = \frac{2r}{1 + r}.$$

The interval is $\hat\theta \pm z_{1-\gamma/2}\, \widehat{\mathrm{SE}}$; it is not cut off at 1.
The estimates equal those of [`guttman_lambda`](#guttman_lambda),
[`coefficient_alpha`](#coefficient_alpha), [`split_half`](#split_half) and
[`item_analysis`](#item_analysis) on complete data.

- `first_half`: the items of the first half of the split-half coefficient, as in `split_half()`
  (default: odd against even positions).
- `missing`: only `"listwise"`. The standard errors are derived for the frequencies of complete
  response patterns, so incomplete rows are dropped and `"pairwise"` raises.
- **Feldt's interval** in `coefficient_alpha()` assumes the ANOVA model behind alpha and normal
  scores; this interval assumes neither. For alpha the standard error is the asymptotically
  distribution-free one of Maydeu-Olivares, Coffman & Hartmann (2007).
- Both are large-sample results. With few respondents, or near the boundary of the parameter
  space (a coefficient close to 1, items with almost no variance), the Wald interval covers less
  often than its level.
- A standard error that is 0 (the estimate cannot vary, e.g. two halves that correlate 1) or not
  defined (NaN: a half-score correlation of $-1$, $\lambda_2$ when every covariance between
  items is 0, a rest score without variance) is returned as such with a `FlexpycttWarning`.
- $\lambda_4$, $\lambda_5$, $\lambda_6$ and Revelle's beta have no standard error: they take a
  maximum or minimum over the data, which the delta method does not allow.

Raises `SpecificationError` for fewer than two items, an item, a half score or a total score
without variance, fewer than two complete rows, a `first_half` that is not a proper subset of
the items, `missing` other than `"listwise"`, or a `confidence_level` outside (0, 1).

Checked against the author's R functions (`seFunctions.R` on the Open Science Framework,
osf.io/y3bae; agreement to $10^{-11}$ relative), the two-step procedure of the paper with a
numerical Jacobian (numDeriv) and lavaan's robust standard errors of the coefficients as defined
parameters of a saturated model.

### `ReliabilitySEResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per coefficient (`lambda1`, `lambda2`, `alpha`, `spearman_brown`): `estimate`, `se`, `lower`, `upper` |
| `item_rest` | DataFrame | One row per item, same columns: the correlation of the item with the sum of the other items |
| `alpha_if_deleted` | DataFrame | One row per item, same columns: alpha of the other items (NaN with two items) |
| `halves` | tuple of list[str] | The items of the two halves behind `spearman_brown` |
| `confidence_level` | float | Level of the intervals |
| `n_items`, `n_obs` | int | Items and respondents used (complete rows) |

### `bayesian_reliability`

```text
bayesian_reliability(data, *, coefficients=("alpha", "lambda2", "omega"), n_draws=1000,
                     n_chains=4, n_burn_in=200, thin=1, credible_level=0.95, interval="hpd",
                     missing="listwise", prior=None, rng=None) -> BayesianReliabilityResult
```

Bayesian estimation of single-test reliability coefficients (Pfadt et al., 2022): posterior
draws, posterior means and credible intervals of coefficient alpha, Guttman's $\lambda_2$ and
$\lambda_6$, and omega of a one-factor model. The item scores are taken to be multivariate
normal.

**Alpha, $\lambda_2$ and $\lambda_6$** are functions of the item covariance matrix $\Sigma$.
With the normal-inverse-Wishart prior $(\boldsymbol\mu, \Sigma) \sim NW^{-1}(\boldsymbol\mu_0,
\kappa_0, \Psi, \nu_0)$, $n$ respondents, item means $\bar{\mathbf x}$ and $S = \sum_i
(\mathbf x_i - \bar{\mathbf x})(\mathbf x_i - \bar{\mathbf x})^\top$,

$$\Sigma \mid X \sim W^{-1}(\Psi_n, \nu_n), \qquad
\Psi_n = \Psi + S + \frac{\kappa_0 n}{\kappa_0 + n}
(\bar{\mathbf x} - \boldsymbol\mu_0)(\bar{\mathbf x} - \boldsymbol\mu_0)^\top, \qquad
\nu_n = \nu_0 + n,$$

and every draw of $\Sigma$ gives one draw of each coefficient by the formulas of
[`guttman_lambda`](#guttman_lambda) (alpha is $\lambda_3$). These draws are independent.

**Omega** comes from the one-factor model $x_{ij} = \lambda_j f_i + \varepsilon_{ij}$ for the
scores centred at the item means, $f_i \sim N(0, \phi)$, $\varepsilon_{ij} \sim N(0, \psi_j)$,
with the priors $\phi \sim W^{-1}(R_0, p_0)$, $\psi_j^{-1} \sim \Gamma(\alpha_0, \beta_0)$ (shape
and rate) and $\lambda_j \mid \psi_j \sim N(\lambda_0, \psi_j h_0)$ (Lee, 2007). One sweep of the
sampler draws

$$\begin{aligned}
f_i &\sim N\Bigl(v \sum_j \lambda_j x_{ij} / \psi_j,\; v\Bigr), \quad
v = \Bigl(\phi^{-1} + \sum_j \lambda_j^2 / \psi_j\Bigr)^{-1}, \qquad
\mathbf f \leftarrow \mathbf f / \operatorname{sd}(\mathbf f), \\
\phi &\sim W^{-1}(\mathbf f^\top \mathbf f + R_0,\; n + p_0), \\
\psi_j^{-1} &\sim \Gamma\bigl(n / 2 + \alpha_0,\; \beta_j\bigr), \quad
\beta_j = \beta_0 + \tfrac12 \bigl(\mathbf x_j^\top \mathbf x_j - m_j^2 / a + \lambda_0^2 / h_0\bigr), \\
\lambda_j &\sim N\bigl(m_j \sqrt\phi,\; \psi_j a\bigr), \quad
a = (h_0^{-1} + \mathbf f^\top \mathbf f)^{-1}, \quad
m_j = a (\lambda_0 / h_0 + \mathbf f^\top \mathbf x_j),
\end{aligned}$$

and each kept sweep gives $\omega = (\sum_j \lambda_j)^2 / \bigl((\sum_j \lambda_j)^2 + \sum_j
\psi_j\bigr)$. Dividing the factor scores by their standard deviation fixes the metric of the
factor. It is the paper's device and not a draw from a conditional distribution, so the chain is
the published algorithm and not an exact Gibbs sampler. The chains start at draws from the
priors.

- `coefficients`: any of `"alpha"`, `"lambda2"`, `"lambda6"`, `"omega"`.
- `n_draws`, `n_chains`: draws kept per chain and number of chains (4,000 draws by default).
  The draws of the covariance matrix are independent and are only arranged in chains;
  `n_burn_in` and `thin` apply to the sampler for omega.
- `credible_level`, `interval`: the interval is the highest posterior density interval
  (`"hpd"`, the shortest interval that holds that share of the draws; it assumes one mode) or the
  equal-tailed interval (`"equal_tailed"`, between the $(1 \mp c) / 2$ quantiles).
- `missing`: only `"listwise"`. The posterior distribution and the sampler are for complete
  data, so incomplete rows are dropped and `"pairwise"` raises.
- `prior`: a [`BayesianReliabilityPrior`](#bayesianreliabilityprior); the defaults are the
  paper's. They are weak, but in small samples the posterior means lie below the sample
  estimates.
- `rng`: a `numpy.random.Generator` or a seed. The same seed gives the same draws, and the
  draws of alpha do not depend on whether omega is asked for.
- **How it differs from the other intervals.** A credible interval is a statement about the
  coefficient given these data, the normal model and the priors, and the draws answer questions
  such as "how probable is it that alpha exceeds 0.8?" (`probability()`). The Wald interval of
  [`reliability_standard_errors`](#reliability_standard_errors) assumes no distribution;
  Feldt's interval in [`coefficient_alpha`](#coefficient_alpha) assumes the ANOVA model with
  normal scores. Item scores with few categories are not normal: the paper treats them as
  continuous and names this as a limitation.
- **This omega is not [`coefficient_omega`](#coefficient_omega)**, which fits the correlation
  matrix by unweighted least squares and is for the standardized items; this one is for the sum
  of the items as scored. The priors are on the scale of the item scores, so omega changes
  slightly when the items are multiplied by a constant.
- An HPD limit is less stable than a posterior mean: with 4,000 draws its third decimal moves
  from run to run. `diagnostics` gives the Monte Carlo standard error of the mean.
- The greatest lower bound and $\lambda_4$ are not provided (the first needs a semidefinite
  programme for every draw; the paper found both strongly biased).

Raises `SpecificationError` for fewer than two items (three for omega), an item without
variance, too few complete rows, an unknown or repeated coefficient, a count or level outside its
range, `missing` other than `"listwise"`, an invalid prior, or a posterior scale matrix that is
not positive definite (with the default prior: no more complete rows than items, or linearly
dependent items). Warns `ConvergenceWarning` when split-$\hat R$ of a coefficient is above 1.1.

Checked against the authors' R package Bayesrel (`strel()`, 99,000 draws per case: posterior
mean, standard deviation and quantiles of alpha, $\lambda_2$ and omega within 5 Monte Carlo
standard errors, with its default priors and with others), base R (the posterior of the
covariance matrix; 400,000 draws of `rWishart()` for alpha, $\lambda_2$ and $\lambda_6$; a
sampler for omega written in R from the equations of the paper), coda (`HPDinterval()`) and the
numbers the paper prints for its example. Differences from Bayesrel: its $\lambda_6$ is that of
the correlation matrix of each draw, this one that of the covariance matrix (as in
`guttman_lambda()`); its defaults are 3 chains of 1,000 iterations with a burn-in of 50; it
imputes missing scores in the sampler; and it offers the greatest lower bound and $\lambda_4$,
which are not here.

### `BayesianReliabilityResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per coefficient: posterior `mean`, `median`, `sd`, and the limits `lower` and `upper` of the credible interval |
| `diagnostics` | DataFrame | One row per coefficient: split-$\hat R$ (`rhat`), effective sample size (`ess`) and Monte Carlo standard error of the mean (`mcse`), after Gelman et al. (2013) |
| `draws` | DataFrame | The posterior draws: one column per coefficient, rows indexed by `chain` and `draw` |
| `prior` | BayesianReliabilityPrior | The priors used, with the defaults filled in |
| `posterior_scale`, `posterior_df` | DataFrame, float | $\Psi_n$ and $\nu_n$ of the inverse Wishart posterior of the covariance matrix |
| `credible_level`, `interval` | float, str | Level and kind of the credible intervals |
| `n_chains`, `n_draws`, `n_burn_in`, `thin` | int | Chains, draws kept per chain, burn-in and thinning |
| `n_items`, `n_obs` | int | Items and respondents used (complete rows) |

`probability(coefficient, *, lower=-inf, upper=inf)` returns the posterior probability that the
coefficient lies between `lower` and `upper` (the share of the draws strictly between them).

### `BayesianReliabilityPrior`

```text
BayesianReliabilityPrior(covariance_scale=1e-10, covariance_df=None, mean=0.0,
                         mean_precision=1e-10, factor_scale=None, factor_df=None,
                         residual_shape=2.0, residual_rate=1.0, loading_mean=0.0,
                         loading_scale=1.0)
```

The prior distributions of [`bayesian_reliability`](#bayesian_reliability). The defaults are
those of Pfadt et al. (2022). The priors are on the scale of the item scores.

| Field | Symbol | Description |
|---|---|---|
| `covariance_scale` | $\Psi$ | Scale matrix of the inverse Wishart prior of the covariance matrix; a number $c$ means $c I_k$. The default $10^{-10}$ is the paper's $(\kappa_0^{-1} I_k)^{-1}$; `1.0` gives a prior scale of $I_k$ |
| `covariance_df` | $\nu_0$ | Its degrees of freedom, above $k - 1$ (default: the number of items $k$) |
| `mean`, `mean_precision` | $\boldsymbol\mu_0$, $\kappa_0$ | Prior means of the items (a number or one per item) and their weight in units of respondents |
| `factor_scale`, `factor_df` | $R_0$, $p_0$ | Inverse Wishart prior of the factor variance (defaults: $k$ and $k + 2$) |
| `residual_shape`, `residual_rate` | $\alpha_0$, $\beta_0$ | Gamma prior of the residual precisions $\psi_j^{-1}$ |
| `loading_mean`, `loading_scale` | $\lambda_0$, $h_0$ | Normal prior of the loadings, $N(\lambda_0, \psi_j h_0)$. A mean other than 0 removes the symmetry between the two signs of the factor: the posterior of omega can then have two modes, and a chain stays in the one it starts near |

### `hierarchical_omega`

```text
hierarchical_omega(data, *, n_factors=3, rotation="oblimin", method="uls",
                   correlation="pearson", missing="pairwise", normalize=False,
                   n_starts=1, rng=None) -> HierarchicalOmegaResult
```

Hierarchical omega $\omega_h$ and omega total $\omega_t$ from a Schmid–Leiman solution
(McDonald, 1999; Zinbarg, Revelle, Yovel & Li, 2005). `n_factors` factors are fitted to the item
correlation matrix $R$ ([`efa`](#efa)) and rotated obliquely
([`factor_rotation`](#factor_rotation)); [`schmid_leiman`](#schmid_leiman) then gives the loadings
$g_j$ on a general factor and $f^*_{jr}$ on the group factors. With $s_j=\operatorname{sign}(g_j)$
and $u_j^2$ the uniquenesses of the first-order solution,

$$
\omega_h=\frac{(\sum_j s_jg_j)^2}{\mathbf s^\top R\,\mathbf s},\qquad
\omega_t=1-\frac{\sum_j u_j^2}{\mathbf s^\top R\,\mathbf s},\qquad
\mathrm{ECV}=\frac{\sum_j g_j^2}{\sum_j g_j^2+\sum_{j,r}f^{*2}_{jr}} .
$$

$\omega_h$ is the share of the variance of the total score (of the standardized items) that is
due to the general factor; $\omega_t$ is the share due to all common factors, an estimate of the
reliability of the total when the factor model holds. $\omega_h$ is not a lower bound to
reliability: it says how far the total measures one thing. This is psych's
`omega(nfactors = , fm = "minres", rotate = "oblimin")` (`omega_h`, `omega.tot`, `ECV`,
`schmid$sl`, `omega.group`).

- `n_factors` (default 3) is the number of group factors. Three or more identify the general
  factor. With two it is not identified: the second-order loadings are set equal, with a
  `FlexpycttWarning`. With one, `omega_total` is [`coefficient_omega`](#coefficient_omega).
  The coefficients depend on this number: choose it as for any factor analysis.
- `rotation` is `"oblimin"` (quartimin, the default), `"geomin"` or `"promax"`; an orthogonal
  rotation leaves no general factor and is refused. `normalize`, `n_starts` and `rng` are those
  of [`factor_rotation`](#factor_rotation). `method` is `"uls"` or `"ml"`.
- `correlation` is `"pearson"` or `"polychoric"` ([`polychoric`](#polychoric) with its defaults;
  tetrachoric for 0 / 1 items); `missing` is `"pairwise"` or `"listwise"`. A matrix that is not
  positive definite is smoothed with a `NotPositiveDefiniteWarning`.
- Items that load negatively on the general factor are reversed in the sums ($s_j=-1$), with a
  `FlexpycttWarning`, and listed in `reversed_items`; the tables show the loadings of the items
  as scored.
- The rotation starts from the unrotated solution unless `n_starts` is given, and is run to
  convergence; psych's `omega()` stops its rotation at a looser tolerance, so the results agree
  with psych's to about $10^{-5}$.

### `HierarchicalOmegaResult`

| Attribute | Type | Description |
|---|---|---|
| `omega_hierarchical` | float | $\omega_h$ |
| `omega_total` | float | $\omega_t$ |
| `explained_common_variance` | float | ECV: the general factor's share of the common variance |
| `table` | DataFrame | The Schmid–Leiman loadings per item: `general`, the group factors, `communality`, `uniqueness`, `general_share` |
| `group` | DataFrame | Per group factor, for the items that load most on it: `n_items`, `omega_total`, `omega_general`, `omega_group` (the shares of the variance of their total due to all factors, to the general factor and to the group factor) |
| `loadings`, `factor_correlations` | DataFrame | The first-order oblique solution |
| `second_order_loadings` | Series | The loadings of the first-order factors on the general factor |
| `correlation` | DataFrame | The correlation matrix the factors were fitted to (items as scored) |
| `reversed_items` | tuple of str | Items reversed in the sums |
| `method`, `rotation` | str | As given |
| `converged`, `heywood` | bool | Whether every step converged; whether a uniqueness of the first- or second-order solution is at its bound |
| `n_factors`, `n_items`, `n_obs` | int | Group factors, items and respondents used |

## Conditional standard error of measurement

Import: `from flexpyctt import conditional_sem`. The standard error of measurement at each total
score, and at each scale score
([guide section 6](guide.md#6-reliability-bounds-and-the-conditional-standard-error)).

### `conditional_sem`

```text
conditional_sem(data, *, method="lord", parts=None, degree=2, reliability=None,
                confidence_level=None, strata=None, n_replications=1000, rng=None,
                scale=None, scale_method=None, half_width=None) -> CSEMResult
```

Conditional standard error of measurement (CSEM) at each total score $x$ of $J$ items:
$\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}$. Rows with a missing score are dropped (a total
score needs every item).

| `method` | $\hat\sigma^2_{E\mid x}$ | Items |
|---|---|---|
| `"lord"` | $x(J-x)/(J-1)$, the binomial error model (Lord, 1955) | 0 / 1 |
| `"keats"` | Lord's variance times $(1-\rho_{XX'})/(1-\mathrm{KR21})$ (Keats, 1957); $\rho_{XX'}$ is KR-20 unless `reliability` is given | 0 / 1 |
| `"compound_binomial"` | Lord's variance times $1-2k/J$, with Lord's $k=\dfrac{J^2(J-1)s_p^2}{2[\bar X(J-\bar X)-\sigma_X^2-Js_p^2]}$ from the variance $s_p^2$ of the item proportions correct: the strong true score model, in which the items differ in difficulty (Lord, 1965) | 0 / 1 |
| `"anova"` | $\frac{J}{J-1}\sum_j s^2_{j\mid x}$, the item variances among the respondents with total $x$ (Feldt, Steffen & Gupta, 1985) | any |
| `"feldt_qualls"` | Mean over the respondents with total $x$ of $\frac{k}{k-1}\sum_i[(X_{pi}-\bar X_{\cdot i})-(\bar X_{p\cdot}-\bar X_{\cdot\cdot})]^2$ from $k$ part scores (Feldt & Qualls, 1996) | any |
| `"mollenkopf"` | The same per-respondent estimates regressed on a polynomial of degree `degree` in the total score; negative fitted values become 0 (Mollenkopf, 1949) | any |
| `"thorndike"` | Variance of the difference between two half tests among the respondents with total $x$ (Thorndike, 1951) | any |
| `"bootstrap"` | Mean over the respondents with total $x$ of the variance of the total over `n_replications` resamples of the items (within each of the `strata`, if given), times $J_h/(J_h-1)$ per stratum of $J_h$ items. As `n_replications` grows it tends to $\sum_hJ_hs^2_{ph}$, the item-score variance of the respondent: Lord's value for 0 / 1 items without strata (Colton, Gao & Kolen, 1997; Brennan, 1998) | any |

With `scale`, a raw-to-scale conversion $s(x)$, the table also has the CSEM of the scale score:

| `scale_method` | $\mathrm{CSEM}_S(x)$ | With |
|---|---|---|
| `"binomial"` | $\sqrt{\frac{J}{J-1}\mathrm{Var}[s(X)]}$ with $X\sim\mathrm{Binomial}(J,x/J)$: the scale-score analogue of Lord's estimate (Brennan & Lee, 1999). For a linear conversion it is Lord's CSEM times the slope | `"lord"` |
| `"slope"` | $\bigl\lvert\frac{s(u)-s(l)}{u-l}\bigr\rvert\,\mathrm{CSEM}(x)$ with $u=\min(x+C,x_{\max})$, $l=\max(x-C,x_{\min})$, $C$ = `half_width` and $x_{\min}$, $x_{\max}$ the ends of the conversion: the approximation method of Feldt & Qualls (1998) | any `method` |

| Argument | Default | Description |
|---|---|---|
| `data` | | Respondents x items of item scores (DataFrame or array). At least two items |
| `method` | `"lord"` | The estimator, see above |
| `parts` | `None` | `"feldt_qualls"`, `"mollenkopf"`, `"thorndike"`: the items (names or 0-based positions) of each part. Every item is in exactly one part and the parts have equal length. Default: each item is its own part; `"thorndike"` needs exactly two parts and has no default |
| `degree` | `2` | `"mollenkopf"`: degree of the polynomial |
| `reliability` | `None` | `"keats"`: $\rho_{XX'}$ in [0, 1) |
| `confidence_level` | `None` | Adds the band $x\pm z\,\mathrm{CSEM}(x)$ to the table as `lower` and `upper` (not cut off at the ends of the score scale) |
| `strata` | `None` | `"bootstrap"`: the items (names or 0-based positions) of each stratum within which the items are resampled. Every item is in exactly one stratum, each stratum has at least two items, and the strata may differ in length. Default: one stratum |
| `n_replications` | `1000` | `"bootstrap"`: number of replications, at least 2 |
| `rng` | `None` | `"bootstrap"`: a `numpy.random.Generator` or an integer seed; the same seed gives the same result |
| `scale` | `None` | Raw-to-scale conversion: a mapping or Series from raw score to scale score, or a sequence read as the scale scores of the raw scores 0, 1, …. The raw scores must be consecutive integers and include every score of the table; the conversion may be non-linear and rounded |
| `scale_method` | `None` | `"binomial"` or `"slope"`, see above. Default: `"binomial"` with `method="lord"` (to which it is restricted), `"slope"` otherwise |
| `half_width` | `None` | `"slope"`: $C$, a positive integer. Default: 1.5 times the mean of the raw-score CSEMs of the table, rounded, at least 1 |

csemTools: `csemBinom()`, `csemFSG()`, `csemFeldtQualls()`, `csemMF()`, `csemThorndike()`,
`csemBoots()` (which does not apply $J/(J-1)$: its CSEM is $\sqrt{(J-1)/J}$ times
`"bootstrap"`) and `scaleCSEM(method = "approx")`. `"compound_binomial"` is not
`csemStrong()`, which computes another correction than Lord's $k$: its $k$ is that of
betafunctions' `Lords.k()` with the variance of the total taken with divisor $N$ (`Lords.k()`
uses $N-1$). `"binomial"` is checked against base R.

### `CSEMResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per total score (index `score`): `n`, `csem`, `lower` / `upper` with `confidence_level`, and `scale` / `scale_csem` with `scale`. `"lord"`, `"keats"` and `"compound_binomial"` list every score from 0 to $J$, the other methods the observed scores. `csem` is NaN for `"anova"` and `"thorndike"` at a score with a single respondent |
| `method` | str | The method used |
| `sem` | float | $\sqrt{\sum_x n_x\mathrm{CSEM}(x)^2/\sum_x n_x}$ over the scores with an estimate |
| `n_items`, `n_obs` | int | Items and complete respondents used |
| `reliability`, `kr21` | float or None | `"keats"`: the reliability used and KR-21 |
| `coefficients` | ndarray or None | `"mollenkopf"`: polynomial coefficients, constant first |
| `confidence_level` | float or None | Level of the band, if requested |
| `lord_k` | float or None | `"compound_binomial"`: Lord's $k$ |
| `n_replications` | int or None | `"bootstrap"`: number of replications |
| `scale_method` | str or None | With `scale`: `"binomial"` or `"slope"` |
| `scale_sem` | float or None | With `scale`: $\sqrt{\sum_x n_x\mathrm{CSEM}_S(x)^2/\sum_x n_x}$ over the scores with an estimate |
| `scale_reliability` | float or None | With `scale`: $1-\mathrm{scale\_sem}^2/\sigma_S^2$, with $\sigma_S^2$ the variance (divisor $N$) of the respondents' scale scores; NaN if they do not vary |

## Differential item functioning (observed scores)

Import: `from flexpyctt import mantel_haenszel, ...`. DIF screening without an IRT
model: respondents are matched on an observed score and the groups are compared within each
matching-score level. For DIF tests based on a fitted multiple-group model, see
flexpyirt's [`FitResult.dif`](https://takuizum.github.io/flexpyirt/reference/#fitresult).

Arguments shared by the functions (`standardization_dif` and `sibtest` list their differences):

| Argument | Default | Description |
|---|---|---|
| `data` | | Respondents x items (DataFrame or array). No missing values on the studied and matching items (drop those rows first) |
| `group` | | Group label of each respondent |
| `focal` | | Label of the focal group (`generalized_mantel_haenszel`: a list of labels). Every other respondent is in the reference group |
| `items` | `None` | Items to test (default: all) |
| `anchor_items` | `None` | Items whose total is the matching score (default: all). The studied item is always part of its own matching score |
| `matching` | `None` | An external matching variable (one value per respondent) instead of the total score; not with `anchor_items` or `purify` |
| `purify` | `False` | Purification: items flagged at one step leave the matching score of the next, until the flagged set repeats or `max_iter` is reached |
| `max_iter` | `10` | Maximum number of purification iterations |
| `p_adjust` | `"none"` | `"holm"` or `"BH"`: adjustment of the final p-values over the tested items. Purification uses unadjusted p-values |
| `alpha` | `0.05` | Significance level for `flagged`, purification and the ETS classes |

Each distinct matching-score value is a stratum (no thick matching).

### `mantel_haenszel`

```text
mantel_haenszel(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, p_adjust="none", alpha=0.05,
                continuity_correction=True, classification="ets") -> DIFResult
```

Mantel–Haenszel test for 0 / 1 items and two groups (Holland & Thayer, 1988). With $A_k, B_k$
the reference respondents answering correctly / incorrectly at matching score $k$, $C_k, D_k$
the focal ones and $T_k$ the number of respondents at $k$:

$$\chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-\tfrac12\big)^2}{\sum_k\operatorname{Var}(A_k)},\qquad
\hat\alpha_{MH}=\frac{\sum_kA_kD_k/T_k}{\sum_kB_kC_k/T_k},\qquad \Delta_{MH}=-2.35\ln\hat\alpha_{MH}.$$

$\hat\alpha_{MH}>1$ ($\Delta_{MH}<0$) means the item favours the reference group. The SE of
$\ln\hat\alpha_{MH}$ is Phillips & Holland's (1987). `continuity_correction=False` drops the
$\tfrac12$. ETS classes (`classification="ets"`): **A** if $\lvert\Delta_{MH}\rvert<1$ or
$\chi^2_{MH}$ is not significant (on `adj_p`, so B and C items are always `flagged`), **C** if
$\lvert\Delta_{MH}\rvert\ge1.5$ and significantly greater than 1 by a one-sided test
($(\lvert\Delta_{MH}\rvert-1)/SE>z_{1-\alpha}$, 1.645 at `alpha=0.05`), **B** otherwise;
`classification="effect_size"` uses the thresholds 1 and 1.5 only (the codes difR prints).

`table` columns: `item`, `chi2`, `odds_ratio`, `log_odds_ratio`, `log_odds_ratio_se`, `delta`,
`delta_se`, `ets_class`, `p`, `adj_p`, `flagged`.

### `mantel`

```text
mantel(data, *, group, focal, items=None, anchor_items=None, matching=None, purify=False,
       max_iter=10, p_adjust="none", alpha=0.05) -> DIFResult
```

Mantel's (1963) test for ordered polytomous items and two groups: the sum of the focal group's
item scores against its expectation given the matching score ($df=1$; for 0 / 1 items it is
$\chi^2_{MH}$ without continuity correction). The effect size is the Liu & Agresti (1996)
cumulative common odds ratio, oriented like $\hat\alpha_{MH}$ (above 1 favours the reference
group; equal to $\hat\alpha_{MH}$ for 0 / 1 items), with Liu & Agresti's (1996, eq. 3) SE of
its log, which is valid both with a few large strata and with many small ones (as total-score
matching usually gives).

`table` columns: `item`, `chi2`, `df`, `cumulative_odds_ratio`, `log_cumulative_odds_ratio`,
`log_cumulative_odds_ratio_se`, `p`, `adj_p`, `flagged`.

### `generalized_mantel_haenszel`

```text
generalized_mantel_haenszel(data, *, group, focal, items=None, anchor_items=None,
                            matching=None, purify=False, max_iter=10, p_adjust="none",
                            alpha=0.05) -> DIFResult
```

Generalized Mantel–Haenszel test (Somes, 1986; Penfield, 2001) for several focal groups
(`focal` is a list) and / or unordered categories: in each stratum the groups x categories table
is compared with its expectation given the margins, $df=(G-1)(C-1)$ for $G$ groups and $C$
observed categories. With one focal group and 0 / 1 items it is $\chi^2_{MH}$ without continuity
correction.

`table` columns: `item`, `chi2`, `df`, `p`, `adj_p`, `flagged`.

### `logistic_dif`

```text
logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
             purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
             test="likelihood_ratio") -> DIFResult
```

Logistic-regression DIF for 0 / 1 items and two groups (Swaminathan & Rogers, 1990). With $S$
the matching score and $G$ the focal indicator, the models
$\operatorname{logit}P(x=1)=\beta_0+\beta_1S$ $(M_0)$, $+\beta_2G$ $(M_1)$ and $+\beta_3SG$
$(M_2)$ are fitted by maximum likelihood. `kind="both"` compares $M_0$ with $M_2$ ($df=2$),
`"uniform"` $M_0$ with $M_1$, `"non_uniform"` $M_1$ with $M_2$ ($df=1$); `test` is
`"likelihood_ratio"` or `"wald"` (on the added coefficients of the larger model). The effect
size is the difference of Nagelkerke's $R^2$ (Zumbo, 1999), with classes A / B / C by Zumbo &
Thomas (cut points 0.13, 0.26) and Jodoin & Gierl (0.035, 0.07) on $\Delta R^2$ alone. An
external `matching` may be continuous.

`table` columns: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`, `jodoin_gierl_class`,
`group_coefficient`, `group_coefficient_se`, `interaction_coefficient`,
`interaction_coefficient_se` (of $G$ and $SG$ in the larger model; NaN without such a term), `p`,
`adj_p`, `flagged`. A `ConvergenceWarning` is issued when a regression does not converge (for
example under separation).

### `ordinal_logistic_dif`

```text
ordinal_logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
                     purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
                     test="likelihood_ratio", pseudo_r2="nagelkerke") -> DIFResult
```

Ordinal logistic-regression DIF for ordered items and two groups (Zumbo, 1999; French & Miller,
1996): `logistic_dif()` for items with more than two categories. With $c_0<\dots<c_{m-1}$ the
observed scores of the item, $S$ the matching score and $G$ the focal indicator, the
proportional-odds models $\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S$ $(M_0)$,
$+\beta_2G$ $(M_1)$ and $+\beta_3SG$ $(M_2)$, $k=1,\dots,m-1$, are fitted by maximum likelihood.
`kind` and `test` are those of `logistic_dif()`: `"both"` compares $M_0$ with $M_2$ ($df=2$),
`"uniform"` $M_0$ with $M_1$, `"non_uniform"` $M_1$ with $M_2$ ($df=1$), by the
likelihood-ratio statistic or the Wald statistic of the added coefficients in the larger model.
$\beta_2<0$ means that focal respondents have lower odds of reaching each category than
reference respondents with the same matching score (at $S=0$ when the model has the
interaction): the item is harder for them. The coefficients have the sign of `MASS::polr()` and
`ordinal::clm()`, whose thresholds are $-\alpha_k$; standard errors and the Wald statistic use
the observed information, as those two (VGAM and difR use the expected information, which gives
Wald statistics a few percent away).

The categories of an item are its distinct observed scores in increasing order: the scores need
not be $0,\dots,m-1$, only their order enters the item's model, and a score nobody obtained is
not a category. With two categories the result is that of `logistic_dif()`. An external
`matching` may be continuous.

`pseudo_r2` chooses the effect size `delta_r2`, the difference between the two models:
`"nagelkerke"` (default; Nagelkerke's $R^2$ against the model with thresholds only, as
`logistic_dif()`) or `"mckelvey_zavoina"`
($\widehat{\operatorname{Var}}(\hat\eta)/[\widehat{\operatorname{Var}}(\hat\eta)+\pi^2/3]$ with
$\hat\eta$ the linear predictor without the thresholds; the measure Zumbo, 1999, proposes for
ordinal items). The second is not bound to grow when a term is added, so its difference can be
slightly negative. Classes A / B / C by Zumbo & Thomas (cut points 0.13, 0.26) and Jodoin &
Gierl (0.035, 0.07; derived for 0 / 1 items) on $\Delta R^2$ alone.

`table` columns, as `logistic_dif()`: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`,
`jodoin_gierl_class`, `group_coefficient`, `group_coefficient_se`, `interaction_coefficient`,
`interaction_coefficient_se` (of $G$ and $SG$ in the larger model; NaN without such a term), `p`,
`adj_p`, `flagged`. A `ConvergenceWarning` is issued when a regression does not converge (for
example under separation); an item with a single observed score has NaN statistics and a
`FlexpycttWarning`.

Checked against `ordinal::clm()`, `MASS::polr()` and `VGAM::vglm()` (estimates, standard errors,
log-likelihoods), `DescTools::PseudoR2()` and `VGAM::R2latvar()` (the two $R^2$), and difR's
`difPolyLogistic()` (likelihood-ratio statistics, flags and purification). Two differences from
difR: its Wald statistic uses the expected information, and its `deltaR2` is another quantity
than either $R^2$ here.

### `standardization_dif`

```text
standardization_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, weights="focal", threshold=0.1) -> DIFResult
```

Standardization DIF for 0 / 1 items and two groups (Dorans & Kulick, 1986). With $P_{Fs}, P_{Rs}$
the proportions correct of the focal and reference respondents at matching score $s$,
$\mathrm{STD\ P\text{-}DIF}=\sum_sK_s(P_{Fs}-P_{Rs})/\sum_sK_s$ over the scores where both groups
occur; `weights` sets $K_s$ to the number of focal (`"focal"`), reference (`"reference"`) or all
(`"total"`) respondents at $s$. A negative value means the item is harder for the focal group.
`p_focal` and `p_reference` are $P_F$ and $P_R^{*}$, the reference proportion standardized to the
focal score distribution; `odds_ratio` is $[P_R^{*}/(1-P_R^{*})]/[P_F/(1-P_F)]$ and `delta` is
$-2.35$ times its log (Dorans & Holland, 1993). There is no test and no `p_adjust` or `alpha`: an
item is flagged, also in purification, when $\lvert\mathrm{STD\ P\text{-}DIF}\rvert>$ `threshold`.
Effect-size classes: A up to 0.05, B up to 0.10, C above (Dorans, Schmitt & Bleistein, 1992).
difR: `difStd()`.

`table` columns: `item`, `std_p_dif`, `p_focal`, `p_reference`, `odds_ratio`, `delta`,
`effect_size_class`, `flagged`.

### `standardized_mean_difference`

```text
standardized_mean_difference(data, *, group, focal, items=None, anchor_items=None,
                             matching=None, purify=False, max_iter=10, p_adjust="none",
                             alpha=0.05) -> DIFResult
```

Standardized mean difference for ordered items and two groups (Dorans & Schmitt, 1991), the
extension of STD P-DIF to item scores with more than two values. With $\bar x_{Fk}, \bar x_{Rk}$
the mean item scores at matching score $k$ and $w_k=n_{Fk}/\sum_kn_{Fk}$ over the scores where
both groups occur, $\mathrm{SMD}=\sum_kw_k(\bar x_{Fk}-\bar x_{Rk})$; a negative value means the
item is harder for the focal group. The standard error is Zwick & Thayer's (1996), from Mantel's
hypergeometric model: $\operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2(1/n_{Fk}+1/n_{Rk})^2
\operatorname{Var}(F_k)$, with $\operatorname{Var}(F_k)$ the variance of the focal score sum used
by `mantel`. `z` is $\mathrm{SMD}/SE$ with a two-sided normal `p`. `effect_size` is SMD divided
by the item's standard deviation over all respondents, with classes A ($\le0.17$ in absolute
value), B ($\le0.25$) and C (Zwick, Thayer & Mazzeo, 1997) on the effect size alone. For 0 / 1
items SMD equals `std_p_dif` of `standardization_dif` with the focal weights.

`table` columns: `item`, `smd`, `se`, `z`, `effect_size`, `effect_size_class`, `p`, `adj_p`,
`flagged`.

### `sibtest`

```text
sibtest(data, *, group, focal, items=None, anchor_items=None, purify=False, max_iter=10,
        p_adjust="none", alpha=0.05, min_count=5, weights="total",
        regression_correction=True) -> DIFResult
```

SIBTEST for uniform DIF, two groups, 0 / 1 or ordered items (Shealy & Stout, 1993; Chang, Mazzeo
& Roussos, 1996). Unlike the other functions, the matching score $X$ is the total of the anchor
items **without** the studied item (at least two other items), and there is no external
`matching`. With $\bar Y_{Rk}, \bar Y_{Fk}$ the mean studied score at $X=k$,
$\hat\beta=\sum_k\hat p_k(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk})$, its standard error is
$[\sum_k\hat p_k^2(s^2_{Rk}/N_{Rk}+s^2_{Fk}/N_{Fk})]^{1/2}$ and $\chi^2=(\hat\beta/SE)^2$ has 1
df. $\hat\beta>0$ means the item favours the reference group. The regression correction
(`regression_correction=True`) moves each mean to a common true score,
$\bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}(\hat V_k-\hat V_{gk})$, with
$\hat V_{gk}=[\bar X_g+\hat\rho_g(k-\bar X_g)]/n$ from coefficient alpha $\hat\rho_g$ of the $n$
matching items in group $g$, $\hat V_k$ the mean of the two groups and $\hat M_{gk}$ the slope
between the neighbouring scores. `weights` takes $\hat p_k$ from all respondents (`"total"`) or
from the focal group (`"focal"`).

A stratum is used when both groups have more than `min_count` respondents and a non-constant
studied score there, it is not the lowest or highest observed $X$, and (with the correction)
both groups occur at the two neighbouring scores. mirt: `SIBTEST()` (`Jmin`, `pk_focal`,
`correction`); difR: `difSIBTEST()`. mirt uses a mean of 0 for a group absent from a neighbouring
score; such strata are left out here. Crossing SIBTEST and item bundles are not implemented.

`table` columns: `item`, `beta`, `se`, `chi2`, `n_strata` (strata used), `p`, `adj_p`, `flagged`.
`beta` is NaN when no stratum can be used.

### `DIFResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per tested item (columns above); `flagged` is `adj_p < alpha` (`standardization_dif`: beyond `threshold`) |
| `flagged_items` | list[str] | Items flagged in `table` |
| `anchor_items` | list[str] | Items forming the matching score of the final step (empty with `matching`) |
| `n_iter`, `converged` | int, bool | Purification iterations and whether the flagged set repeated (`ConvergenceWarning` otherwise) |
| `flag_history` | DataFrame | Items flagged (unadjusted $p<$ `alpha`; `standardization_dif`: beyond `threshold`) at each step; row 0 is the first test |
| `method` | str | `"mantel_haenszel"`, `"mantel"`, `"generalized_mantel_haenszel"`, `"logistic"`, `"ordinal_logistic"`, `"standardization"`, `"standardized_mean_difference"` or `"sibtest"` |

### `delta_plot`

```text
delta_plot(data, *, group, focal, items=None, threshold="normal", purify=False,
           purification="ipp1", max_iter=10, alpha=0.05,
           proportion_range=(0.001, 0.999)) -> DeltaPlotResult
```

Angoff's delta plot for 0 / 1 items and two groups (Angoff & Ford, 1973). There is no matching
score: each item's proportion correct in a group becomes $\Delta=4\Phi^{-1}(1-p)+13$, the points
$(\Delta_R,\Delta_F)$ are summarized by their major axis $\Delta_F=a+b\Delta_R$, and an item is
flagged when its perpendicular distance $D_j=(b\Delta_{Rj}-\Delta_{Fj}+a)/\sqrt{b^2+1}$ exceeds the
threshold in absolute value. $D_j>0$: easier for the focal group than the axis predicts.
Missing responses are NaN; each proportion uses the respondents who answered the item.

| Argument | Default | Description |
|---|---|---|
| `items` | `None` | Items to analyse (default: all); at least three |
| `threshold` | `"normal"` | A fixed threshold (1.5 is the classical choice), or `"normal"`: $z_{1-\alpha/2}\hat\sigma_D$ with $\hat\sigma_D^2=\mathbf c^\top S\mathbf c$, $\mathbf c=(b,-1)^\top/\sqrt{b^2+1}$, $S$ the covariance matrix of the deltas (Magis & Facon, 2012) |
| `purify` | `False` | Refit the axis to the items not flagged until the flagged set repeats |
| `purification` | `"ipp1"` | The normal threshold during purification (Magis & Facon, 2013): `"ipp1"` keeps the first one; `"ipp2"` recomputes it with the new axis and $S$ of all items; `"ipp3"` with the new axis and $S$ of the items not flagged |
| `max_iter` | `10` | Maximum number of purification iterations |
| `alpha` | `0.05` | Level of the normal threshold |
| `proportion_range` | `(0.001, 0.999)` | Proportions are moved into this range, so that 0 and 1 have a finite delta |

The method does not separate DIF from a difference in ability unless the items differ little in
discrimination; it is meant for small samples. deltaPlotR: `deltaPlot()`; difR: `difTID()`.

### `DeltaPlotResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per item: `item`, `p_reference`, `p_focal`, `delta_reference`, `delta_focal`, `distance`, `flagged` |
| `flagged_items` | list[str] | Items flagged in `table` |
| `intercept`, `slope` | float | The final major axis |
| `threshold` | float | The final threshold on $\lvert D_j\rvert$ |
| `anchor_items` | list[str] | Items the final axis was fitted to |
| `n_iter`, `converged` | int, bool | Purification iterations and whether the flagged set repeated (`ConvergenceWarning` otherwise) |
| `flag_history` | DataFrame | Items flagged at each step; row 0 is the first fit |

---

## Exceptions and warnings

### `flexpyctt.errors`

Import with `from flexpyctt.errors import ...`.

#### `FlexpycttError`

Base class of every exception flexpyctt raises on purpose.

#### `SpecificationError`

The request is inconsistent with itself or with the data: an option outside its range, non-numeric
responses, an item with a single observed category and so on. Raised before any computation
starts. Subclass of `FlexpycttError` and `ValueError`.

#### `FlexpycttWarning`

Base class of every warning flexpyctt emits (subclass of `UserWarning`).

#### `ConvergenceWarning`

Estimation stopped without meeting the convergence criterion (e.g. `max_iter` reached).

#### `HeywoodWarning`

A boundary solution was reached (e.g. a correlation at 1 or a uniqueness at its bound).

#### `NotPositiveDefiniteWarning`

A correlation matrix (e.g. a pairwise polychoric matrix) was not positive definite and was smoothed
to a positive definite matrix; or, from `guttman_lambda`, the item covariance matrix was singular
and `lambda6` was not computed; or, from `greatest_lower_bound`, the item covariance matrix was
singular and the unique variances of the linearly dependent items are 0.
