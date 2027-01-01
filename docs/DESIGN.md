# flexpyctt design

English | [日本語](DESIGN.ja.md)

The design of flexpyctt: what each tool computes, the formulas, the decisions and how the results
are checked. These sections were written in flexpyirt's design document while the tools lived
there, and moved here on 2026-11-27. A reference written "flexpyirt §x" points to
[flexpyirt's DESIGN.md](https://github.com/takuizum/flexpyirt/blob/develop/docs/dev/DESIGN.md); "V24" and the like are validation cases (§10), whose
numbers are shared with flexpyirt.

## 1. Scope and principles

- **Scope.** Item and test analysis that needs no fitted IRT model: polychoric correlations (§2),
  the number of dimensions (§3, §5, §6), DETECT (§4), DIMTEST (§7), observed-score DIF (§8),
  classical item analysis (§9), the conditional standard error of measurement (§11) and lower bounds to reliability and hierarchical omega (§12). A tool that needs a fitted model (a `FitResult`) belongs in
  flexpyirt: local dependence, the jackknife slope index, model-based parallel analysis and the
  `dimensionality()` ensemble are there (flexpyirt §16.11, §16.12, §16.17). The plan that these
  tools came from is flexpyirt §16.8.
- **No JAX.** flexpyctt imports NumPy, SciPy and pandas only, never JAX or flexpyirt, and has no
  64-bit setting to check (NumPy is float64). CI asserts that JAX is not installed.
- **Random numbers.** A function that draws random numbers takes `rng`, a
  `numpy.random.Generator` or an integer seed; `rng` is required where the result depends on it.
- **Errors and warnings.** `flexpyctt.errors` defines `FlexpycttError`, `SpecificationError`,
  `FlexpycttWarning`, `ConvergenceWarning`, `HeywoodWarning` and `NotPositiveDefiniteWarning`.
  flexpyirt re-exports the same class objects, so catching flexpyirt's classes also catches what
  a flexpyctt function raises (flexpyirt §16.18).
- **Compatibility with flexpyirt.** flexpyirt requires `flexpyctt>=0.X,<0.(X+1)` and re-exports
  the public names. A patch release keeps the public API and the four private helpers that
  flexpyirt imports (`correlation._coerce_ordinal`; `dimensionality._observed_correlation`,
  `_eigenvalues`, `_descending_eigenvalues`); a change to them needs a minor release
  (flexpyirt §16.24).
- **Names made consistent in 0.2.** The number of simulated or resampled data sets is
  `n_replications` everywhere: `dimtest(n_bootstrap=)` and `comparison_data(n_samples=)` of 0.1
  were renamed (`parallel_analysis()` and `hull()` had the name already). The former keywords are
  accepted in 0.2 with a `DeprecationWarning` (`_validation.renamed_arguments()`; both names
  together are a `SpecificationError`) and removed in 0.3. No result class had a field under
  either name. The result classes of 0.1 that lacked `n_items` / `n_obs` got them as last
  fields with the default `None` (`EmpiricalKaiserResult`, `MAPResult`,
  `ParallelAnalysisResult`, `DetectResult`, `ExploratoryDetectResult`, `EFAResult`, `HullResult`,
  `ComparisonDataResult`, `DimtestResult`, `OmegaResult`); `n_obs` of `EFAResult` and `HullResult`
  is `None` when no sample size was given, `MAPResult` has no `n_obs` (the function does not
  take one), and `PolychoricResult`, which flexpyirt builds itself and whose `n_obs` is the
  table per pair, got `n_items` as a property. `RotationResult` and `SchmidLeimanResult` start
  from a loading matrix and know no sample size; `DIFResult` and `DeltaPlotResult` are left as
  they are (which items and respondents to count is a decision of its own).
- **Modules.** `correlation` (`polychoric`, `PolychoricResult`, `smooth_correlation`),
  `_polychoric` (kernels), `dimensionality` (the tools of §3–§7 and their result classes), `_efa`,
  `_rotation`, `_detect`, `_dimtest`, `_comparison_data`, `dif` (§8), `item_analysis` (§9), `measurement_error` (§11), `reliability` (§12), `errors`.

## 2. Polychoric correlations: the NumPy implementation

`polychoric()` implements the estimator defined in flexpyirt §16.9 (two-step maximum likelihood;
the same options, defaults, warnings and `PolychoricResult`). flexpyirt has a JAX implementation
of the same estimator; the two differ in how they compute $\Phi_2$ and the derivatives:

- $\Phi_2$ by Owen's (1956) $T$ function (`scipy.special.owens_t`):
  $\Phi_2(h,k;\rho)=\tfrac12\Phi(h)+\tfrac12\Phi(k)-T(h,a_h)-T(k,a_k)-\beta$ with
  $a_h=(k-\rho h)/(h\sqrt{1-\rho^2})$, $a_k=(h-\rho k)/(k\sqrt{1-\rho^2})$, $\beta=0$ if
  $hk>0$ or ($hk=0$ and $h+k\ge0$), else $\tfrac12$; $\Phi_2(0,0;\rho)=\tfrac14+
  \arcsin\rho/(2\pi)$; infinite limits are exact. This is independent of the JAX kernel's
  Genz (2004) quadrature, so the agreement of the two is a real check.
- Newton's method in $z=\operatorname{atanh}\rho$ for all pairs at once (array operations,
  no Python loop over pairs), with the analytic derivatives
  $\partial_\rho\pi_{ab}=\Delta\phi_2$ (Plackett, 1954) and
  $\partial_\rho\phi_2=\phi_2\,[\rho/s+(hk(1+\rho^2)-\rho(h^2+k^2))/s^2]$, $s=1-\rho^2$; the
  same step rule (Newton when concave, else a half step along the gradient; steps clipped to
  $\pm2$; step halving), bound $|z|\le8$, convergence criterion and boundary check as flexpyirt §16.9.

## 3. Parallel analysis, MAP and EKC (`parallel_analysis()`, `velicer_map()`, `empirical_kaiser()`; V25)

In `dimensionality.py` (NumPy for the $p\times p$ linear algebra and for the random reference
data, which is drawn from `rng`). These are D2 of the plan in flexpyirt §16.8. All three answer
question (A) of that plan (how many dimensions) and return frozen results with `n_factors`. Matrix inputs (DataFrame, array or
`PolychoricResult`) must be square, finite, symmetric, unit-diagonal, $p\ge3$.
**Counting**: leading eigenvalues strictly above the reference, stopping at the first miss
(psych's and EFAtools' sequential rule). **SMC eigenvalues**: $R$ with $h_j=1-1/(R^{-1})_{jj}$
on the diagonal (Humphreys & Ilgen, 1969); the EFA-communality variant of psych /
EFAtools waits for the EFA bridge (D5). **Parallel analysis references**: `"permutation"`
(default) permutes each item independently with `rng` (`(R, p, N)` permutations drawn at once by
`Generator.permuted`), so marginals and missingness are kept, then recomputes the correlation with
the validated `polychoric()` (or pairwise Pearson) per replication, warnings silenced; a
replication whose permuted pair is not estimable (missing data) is skipped and counted, with a
`FlexpyirtWarning`, and fewer than two usable replications raise `SpecificationError`.
`"normal"`: i.i.d. $N(0,1)$ data of the same $N\times p$ (rows of incomplete data count),
Pearson correlations, computed in chunks of replications. Quantiles use NumPy's default (linear interpolation, R's
type 7). Default quantile 0.95 (Glorfeld, 1995), PCA eigenvalues and the permutation
reference with polychoric correlations, following Garrido, Abad & Ponsoda (2013).
**MAP**: $f_m$ for $m=0,\dots,p-1$ with principal-component loadings
$V_m\Lambda_m^{1/2}$ (negative eigenvalues clipped at 0); power 4 is elementwise (O'Connor,
2000), and the default because the revised test is the recommended one (Velicer, Eaton &
Fava, 2000). The loop stops with NaN once a partial variance is $\le10^{-10}$ and the minimum
ignores NaN. EFA.dimensions' fourth-power statistic is a matrix power (documented, not
followed). **EKC**: Braeken & van Assen (2017) as in EFAtools (observed eigenvalues in the
remaining-variance term); with a `PolychoricResult` and no `n_obs`, the smallest pairwise
$n$ is used (conservative under missing data).
**Validation (V25)**: `validation/r/m5_dimensionality_reference.R` feeds the six lavaan
polychoric matrices of V24 to EFAtools 1.1.0 (`EKC`), psych 2.6.9 (`vss()$map`),
EFA.dimensions 0.1.9.3 (`MAP`) and an independent R implementation of both MAP powers, plus
`eigen()` for PCA / SMC eigenvalues: all agree to $10^{-11}$, including the selected numbers of
factors. Normal reference eigenvalues (3 sizes x PCA / SMC, 20000 data sets each) agree with
EFAtools' `PARALLEL` within Monte Carlo error ($|z|\le4.5$ for the means with a fixed key,
$6\times10^{-3}$ for the 95th percentiles). The permutation path is checked by properties
(independent permutations, recovery of two factors, reproducibility by key).

## 4. DETECT (`detect()`, `exploratory_detect()`; V27)

In `_detect.py` (NumPy). D4 of the plan in flexpyirt §16.8.
**Conditional covariances**: Zhang & Stout (1999): for each pair the ML covariance within
groups of equal total score $S$ and within groups of equal rest score $S-X_i-X_j$, each
averaged with the group proportions, then the two averaged (the total-score estimate is biased
negatively, the rest-score one positively). Groups are formed with `np.unique` and
`np.bincount`, one pass per pair. Raw item scores are used (polytomous items allowed);
complete data are required (the scores are undefined otherwise), so `dimensionality()`
reports DETECT as unavailable with missing data. **Indices** (sirt's `detect.index`):
DETECT $=100\,\overline{\delta\,\mathrm{ccov}}$, ASSI, RATIO, MADCOV100, MCOV100, unweighted
and weighted by $\sqrt{n_{ij}}$ (identical with complete data; kept for sirt's layout). The
smoothed (kernel) conditional covariances of sirt's default `conf.detect` are not
implemented. **Exploratory**: rows split into halves (`floor(N/2)` estimation rows drawn with
`rng`, or given), Ward clustering of the estimation-half matrix
$d=\max(\mathrm{ccov})-\mathrm{ccov}$ (the maximum includes the zero diagonal, as sirt's
`create.ccov`). R's `hclust(method = "ward.D")` applies the Lance–Williams Ward update to $d$;
SciPy's `"ward"` applies it to squared distances, so SciPy gets $\sqrt d$ (merge heights are
R's after squaring). `cutree` labels clusters by first appearance; flexpyirt relabels SciPy's
`fcluster` output the same way. Each partition $k=2..$`max_clusters` is scored on both halves;
`n_clusters` maximizes the estimation-half DETECT (sirt's choice). Zhang & Stout's genetic
partition search is not implemented. **Thresholds** (docstrings, guide): DETECT $<0.2$ / $0.4$
/ $1$, ASSI $0.25$, RATIO $0.36$ (Jang & Roussos, 2007; Zhang, 2007; flexpyirt §16.8 had 0.1 / 0.5 / 1,
corrected here). **Ensemble**: `dimensionality()` adds the validation-half DETECT of the selected
partition as a question-(B) row (supports when $<$ `detect_threshold` $=0.2$), available
without `fit`; the key is split three ways (parallel analysis, model-based PA, DETECT).
**Validation (V27)**: `validation/r/m5_detect_reference.R` (sirt 4.2.133): simulated
two-dimensional (true and wrong partitions), unidimensional and Science (polytomous) data with
`conf.detect(use_sum_score = TRUE, bias_corr = TRUE, smooth = FALSE)`, and a three-cluster data
set with `expl.detect(use_sum_score = TRUE, estsample = )`: conditional covariances,
all five indices (both weightings), partitions and both halves' indices agree to
$10^{-12}$ (observed $10^{-14}$), and Ward merge heights to $10^{-12}$. With the default
`smooth = TRUE`, sirt's `conf.detect(use_sum_score = TRUE)` standardizes the total score and then
subtracts raw item scores for the rest score, so its rest-score groups are wrong (DETECT 6.73
instead of 1.60 for `sim_2d`); recorded on the accuracy page, not followed.

## 5. EFA, rotations and the Hull method (`efa()`, `factor_rotation()`, `schmid_leiman()`, `hull()`; V28, V70)

In `_efa.py` (NumPy / SciPy). D5 of the plan in flexpyirt §16.8.
**Estimation**: unrotated solutions from the uniquenesses $\Psi$, minimized by SciPy L-BFGS-B
(`ftol=1e-15`, `gtol=1e-11`) from $\psi_i=1-\mathrm{SMC}_i$ within $[0.005,\max(1,\mathrm{SMC})]$
(psych / EFAtools' bounds). ULS: $F=\tfrac12\lVert R-\Psi-\Lambda\Lambda^\top\rVert_F^2$, with
$\Lambda$ the leading eigenvectors of $R-\Psi$ scaled by $\sqrt{\max(\lambda,0)}$, gradient
$\operatorname{diag}(\Lambda\Lambda^\top+\Psi-R)$ (psych's `FAgr.minres`, which is the exact
gradient of this $F$); this is psych's minres and EFAtools' ULS (psych's `fit.residuals` sums
only off-diagonal residuals, which has the same minimizer in the interior). ML: Jöreskog's
concentrated discrepancy on the eigenvalues of $\Psi^{-1/2}R\Psi^{-1/2}$ with gradient
$\operatorname{diag}(\Lambda\Lambda^\top+\Psi-R)/\psi^2$ (psych's `FAfn` / `FAgr`). Columns are
signed to non-negative sums; rotations are below. A uniqueness at the floor is a Heywood case
(`HeywoodWarning` from `efa()`). The tolerances are tighter than R's `optim()` defaults, so the
flexpyirt objective is never above EFAtools' at its solution (checked in the tests).
**Convergence** (issue #21): `converged` is decided at the returned point and not from the
optimizer's message. It is true when the projected gradient
$g^P_i=\psi_i-\min\{\max(\psi_i-g_i,\,l),\,u\}$ ($g=\partial F/\partial\psi$, bounds $[l,u]$) has
$\max_i\lvert g^P_i\rvert\le10^{-5}$ (`_efa.is_stationary()`): the gradient vanishes at every
uniqueness inside the bounds, and one on a bound may keep a gradient that points out of the
feasible region, so a Heywood case is converged when these (Karush–Kuhn–Tucker) conditions hold.
Until 0.1 the flag was SciPy's `success`, which was wrong both ways. L-BFGS-B searches along a line
on function values, which resolve the gradient to about $\sqrt{\varepsilon}\approx10^{-8}$, and
with `ftol=1e-15` it often ends with `ABNORMAL` at the minimum: in 4,906 solutions of simulated
matrices (5–40 items, ULS and ML) 193 were reported as failures, every one with
$\max\lvert g^P\rvert\le3\times10^{-6}$ and no restart lowering the objective by more than
$3\times10^{-9}$. Five were reported as successes ("relative reduction of F") with
$\max\lvert g^P\rvert$ between $10^{-3}$ and $10^{-2}$, all with few degrees of freedom; a restart
lowers their objective, so they are now `converged=False` with a `ConvergenceWarning`. The
tolerance $10^{-5}$ lies between the two groups (runs cut short after 5 or 15 iterations are
above it whenever a restart moves the objective by more than $3\times10^{-9}$). The fix changes
the flag and the warnings only: loadings, uniquenesses, objective and the iteration count are
bit-identical. `coefficient_omega()`, `hull()` (its `converged` column), `schmid_leiman()` and
`hierarchical_omega()` take the flag from the same function. Restarting a run that stopped short
would change loadings and is not done.
**Fit indices** (EFAtools' `.gof`): CAF $=1-$KMO of the residual matrix with unit diagonal;
$\chi^2$ with Bartlett's multiplier $N-1-(2p+5)/6-2k/3$ and its $p$; CFI and RMSEA from the
uncorrected $F(N-1)$ and the null $-\log|R|(N-1)$, $df_0=p(p-1)/2$; $df=((p-k)^2-(p+k))/2$.
**Hull** (EFAtools' `HULL` / `.hull_calc`): rows $k=0..J$ with fit CAF, CFI or $1-$RMSEA
($k=0$: $1-$KMO($R$), 0, $1-$RMSEA$_0$; $df_0$); drop solutions whose fit does not increase,
remove interior points on or below the chord of their neighbours until none is, scree values
$st$ on the remaining interior, select the largest $st$ (fewer than three hull points: the best
fit, with a warning). Default $J$: one more than parallel analysis with SMC eigenvalues of normal
data and the mean rule (EFAtools' `efa_parallel` defaults, here 1000 replications drawn with `rng`),
capped at the largest $k$ with $df>0$ and raised to at least $\min(3,\text{cap})$; with
`max_factors` given, $J$ is taken as is. At least 6 variables. The table records `heywood` and
`converged` per solution, and a `HeywoodWarning` is emitted when the selected one is
inadmissible (as EFAtools). **Ensemble**: `dimensionality()` adds Hull (CAF, ULS, default $J$ from a
fourth split of the key) to question (A) when there are at least 6 items.
**Validation (V28)**: `validation/r/m5_efa_hull_reference.R` (EFAtools 1.1.0, psych 2.6.9) on the
V24 polychoric matrices with $\ge6$ variables and two simulated Pearson matrices (3 factors,
$N=500$; 2 weak factors, $N=300$): every $k\le J$ with ULS and ML — implied
$\Lambda\Lambda^\top$ and communalities to $10^{-4}$ (observed $\le7\times10^{-5}$, the largest at
Heywood solutions), CAF / CFI / RMSEA to $2\times10^{-4}$, $\chi^2$ to $10^{-4}$ relative, $df$
exactly; psych's `fa()` on the 3-factor matrix to $10^{-4}$. Hull for every matrix x estimator x
fit index with EFAtools' recorded $J$: the selected $k$ and the hull membership identical, the
fit values to $10^{-5}$ (observed $\le1.4\times10^{-6}$), $st$ to 1% relative (a ratio of small
differences; observed $\le3.5\times10^{-3}$ absolute). Comparison data is §6.

**Rotations (`factor_rotation()`, `efa(rotation=)`; V70).** Added on 2026-12-31, in `_rotation.py`
(NumPy). **API decisions.** (1) A function of its own, `factor_rotation(loadings, *, method=...)`
→ `RotationResult`, rotates any loading matrix; `efa()` gets `rotation="none"` (the default, which
returns exactly what it returned before), `normalize`, `n_starts` and `rng`, and calls the same
kernel. The name is not `rotate`: flexpyirt re-exports flexpyctt's public names and has a
`rotate` of its own. (2) `EFAResult` gets two fields at the end, `rotation: str = "none"` and
`rotated: RotationResult | None = None`, and the properties `factor_correlations` and
`structure`; with a rotation, `loadings` holds the rotated pattern (the unrotated loadings are
`loadings @ inv(rotated.rotation_matrix)`); `uniquenesses`, `communalities`, `fit`, `converged`
and `heywood` describe the extraction and do not depend on the rotation. (3) The options that
belong to one criterion (`gamma`, `epsilon`, `power`) and `tol` / `max_iter` are arguments of
`factor_rotation()` only; `efa()` uses their defaults.
**Notation.** $A$ ($p\times k$) is the unrotated matrix, $M$ the rotation matrix, $L=AM$ the
rotated pattern, $\Phi=(M^\top M)^{-1}$ the factor correlations and $S=L\Phi$ the structure
matrix. For an orthogonal rotation $M$ is orthogonal and $\Phi=I$. (stats' `rotmat` is this
$M$; GPArotation's `Th` is $T$ with $M=T$ for orthogonal and $M=(T^\top)^{-1}$ for oblique
rotations.)
**Criteria** (minimized; $L^{\circ2}$ is the elementwise square):

| `method` | Kind | $Q(L)$ | $\partial Q/\partial L$ | Source |
|---|---|---|---|---|
| `"varimax"` | orthogonal | $-\tfrac14\sum_r\sum_i(l_{ir}^2-\overline{l^2_{\cdot r}})^2$ | $-L\circ(L^{\circ2}-\mathbf 1\,\overline{l^2}^{\top})$ | Kaiser (1958) |
| `"quartimax"` | orthogonal | $-\tfrac14\sum_{i,r}l_{ir}^4$ | $-L^{\circ3}$ | Neuhaus & Wrigley (1954) |
| `"oblimin"` | oblique | $\tfrac14\sum_{r\ne s}\bigl(\sum_il_{ir}^2l_{is}^2-\tfrac{\gamma}{p}\sum_il_{ir}^2\sum_il_{is}^2\bigr)$ | $L\circ\bigl((I-\tfrac{\gamma}{p}\mathbf 1\mathbf 1^\top)L^{\circ2}N\bigr)$, $N=\mathbf 1\mathbf 1^\top-I$ | Jennrich (1979); $\gamma=0$ (the default) is quartimin (Carroll, 1953) |
| `"geomin"` | oblique | $\sum_i\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$ | $\tfrac2k\,L\circ(L^{\circ2}+\epsilon)^{\circ-1}\circ\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$ | Yates (1987); Browne (2001); $\epsilon=0.01$ |
| `"promax"` | oblique | varimax, then the power target | — | Hendrickson & White (1964) |

**Algorithm**: gradient projection (Jennrich, 2001, 2002; Bernaards & Jennrich, 2005).
Orthogonal: $L=AT$, $G=A^\top\partial Q/\partial L$, $G_p=G-T\,\mathrm{sym}(T^\top G)$, and
$T-\alpha G_p$ is mapped back to an orthogonal matrix by its polar factor ($UV^\top$ of the
singular value decomposition). Oblique: $L=A(T^\top)^{-1}$ with unit-length columns of $T$,
$G=-(L^\top\,\partial Q/\partial L\,T^{-1})^\top$, $G_p=G-T\operatorname{diag}(T^\top G)$, and
$T-\alpha G_p$ is mapped back by scaling its columns. $\alpha$ doubles at the start of an
iteration and is halved up to ten times until $Q$ falls by $\tfrac12\alpha\lVert G_p\rVert^2$.
Converged when $\lVert G_p\rVert_F<$ `tol` (default $10^{-10}$; `max_iter` 10,000; a
`ConvergenceWarning` otherwise). **A change to the published algorithm**: once the predicted
fall $\tfrac12\alpha\lVert G_p\rVert^2$ is below $10^{-13}\max(1,|Q|)$, the values of $Q$
cannot tell a good step from a bad one (rounding), and the published rule then accepts steps
at random and stalls at $\lVert G_p\rVert\approx10^{-8}$ (GPArotation with `eps = 1e-8` does not
converge in 3,000 iterations on 48 of the 84 V70 problems). From there a step is accepted when it reduces
$\lVert G_p\rVert$. On 1,200 random problems (8–20 items, 2–4 factors, four criteria, with and
without normalization) every one converged to $10^{-10}$, the median in 24–53 iterations.
**Promax**: varimax loadings $V=AT$; target $P=V\circ|V|^{m-1}$ ($m$ = `power`, default 4);
$U=(V^\top V)^{-1}V^\top P$, its columns scaled by $\sqrt{\operatorname{diag}((U^\top U)^{-1})}$
so that $\Phi$ has a unit diagonal; $M=TU$. The reported criterion value, convergence and
iterations are those of the varimax step.
**Kaiser normalization** (`normalize`, default `False`): the rows of $A$ are divided by
$\sqrt{h_i^2}$, the rotation matrix is found for that matrix and applied to $A$ (Kaiser, 1958);
the criterion value is that of the normalized loadings. The rule is the same for every
method, promax included: both of its steps work on the normalized matrix, as psych's
`kaiser(rotate = "Promax")` does. `stats::promax()` is a hybrid that neither setting
reproduces: it normalizes inside its varimax step only and builds the target from the varimax
loadings in the original metric (the loadings differ by 0.012 to 0.62 on the V70 matrices). The default is `False` for every method, as in GPArotation and in
`psych::fa()`'s oblique rotations; **this differs from** `stats::varimax()` and
`psych::fa(rotate = "varimax")`, which normalize by default (the owner may prefer `True` for
the orthogonal methods; one default for all methods was chosen so that the argument means the
same everywhere). What reproduces what:

| flexpyctt | R |
|---|---|
| `method="varimax", normalize=False` / `True` | `GPArotation::Varimax(normalize = FALSE / TRUE)`; `True` is also `stats::varimax()` |
| `method="quartimax"` | `GPArotation::quartimax()` |
| `method="oblimin", gamma=g` | `GPArotation::oblimin(gam = g)`; `psych::fa(rotate = "oblimin")` |
| `method="geomin", epsilon=e` | `GPArotation::geominQ(delta = e)` |
| `method="promax", normalize=True` | `psych::kaiser(rotate = "Promax")`; `psych::fa(rotate = "promax")` |
| `method="promax", normalize=False` | `psych::Promax(m = 4)`; `psych::fa(rotate = "Promax")` |

**Local optima**: the default start is $T=I$, so the result is deterministic and no seed is
needed. `n_starts > 1` adds `n_starts - 1` random orthogonal starts (the $Q$ factor of a
standard normal matrix, drawn with `rng`) and keeps the solution with the smallest $Q$ (the
identity start wins ties). `psych::fa()` uses 20 random starts by default (`n.rotations`),
GPArotation none.
**Order and signs of the factors** (a rotated solution is defined only up to a permutation and
reflections of the factors): each factor is reflected so that the sum of its pattern loadings
is non-negative, then the factors are ordered by decreasing sum of squared pattern loadings
(ties keep their order) and named `F1`, `F2`, ...; $M$ and $\Phi$ are permuted and reflected
with them. One factor: only the reflection. The tests align the factors of the R solution
(permutation and signs) before comparing.
**`schmid_leiman()`** (Schmid & Leiman, 1957) is described in §12 with hierarchical omega.
**Left out**: equamax, parsimax and the rest of the Crawford–Ferguson family, orthogonal
geomin, bifactor / biquartimin (Jennrich & Bentler, 2011), simplimax, target rotation, the
hybrid normalization of `stats::promax()`, standard errors of rotated loadings, and factor scores.
**Validation (V70)**: see §10.

## 6. Comparison data (`comparison_data()`; V29)

In `_comparison_data.py` (NumPy; the random draws are passed in as arguments, so the generator
is deterministic given them; the public function draws them from `rng`). D5b of the plan in
flexpyirt §16.8.
For $k=1..K$ ($K$ = largest $k$ with positive $df$, or `max_factors`): resample each variable's
observed values `n_population` times and sort them; draw $F$ $(N,k)$ and $E$ $(N,p)$ standard
normal; generate the population (Ruscio & Kaczetow, 2008, as EFAtools'
`.simulate_cfm_empirical`): principal axis factoring of an intermediate $R^*$ (EFAtools'
`.paf_iter`: unit starting communalities, absolute eigenvalues, criterion $10^{-3}$ on the
largest change, `max_iter` 50), loadings clipped to $[-1,1]$ and flipped when the first is
negative, scores $F\Lambda^\top+E\,\mathrm{diag}(\sqrt{\max(1-h^2,0)})$, then for each column in
turn the rows are reordered by that column (stable sort) and the column replaced by its sorted
resampled values; $R^*$ starts at $R$ and moves by the residual $R-R_{\text{rep}}$ while the RMSE
of the lower-triangle residuals improves (from 1), otherwise halves the step from the best
$R^*$, stopping after 5 failures in a row. `n_replications` bootstrap samples of the data's size (until 0.1: `n_samples`) are
drawn from the population, and the RMSE of their Pearson-correlation eigenvalues against the
observed ones is recorded. $k$ is kept while the one-sided Mann–Whitney test (normal
approximation with continuity and tie corrections, as R's `wilcox.test` for $n\ge50$) says
the RMSE with $k$ factors is smaller than with $k-1$ at $\alpha=0.30$ (Ruscio & Roche's
recommendation); the result is the last kept $k$. Pearson correlations only (as Ruscio & Roche
and EFAtools); complete data. PAF loadings are signed to non-negative column sums: EFAtools
takes LAPACK's signs, which only matter for $k\ge2$ and do not change the population's
distribution. **Ensemble**: `dimensionality()` adds CD to question (A) with complete data
(fifth split of the key). **Validation (V29)**: `validation/r/m5_comparison_data_reference.R`
(EFAtools 1.1.0): PAF loadings for $k=1..3$ to $10^{-12}$ in $\Lambda\Lambda^\top$; the one-factor
population from EFAtools' own random draws (reproduced with the same seed and exported)
identical; the rank-sum $p$-values on EFAtools' RMSE columns to $10^{-10}$ relative; `CD()` on a
3-factor, a 2-factor ordinal and a 1-factor binary data set: the same suggestion for two keys
each and mean RMSEs within 15% (different random populations).

## 7. DIMTEST (`dimtest()`; V30)

In `_dimtest.py` (NumPy; random draws are arguments, and the public function draws them from
`rng`). D6 of the plan in flexpyirt §16.8. Binary complete data, at least 4 items. **Statistic** (Nandakumar & Stout,
1993): respondents grouped by the PT score; groups smaller than `min_group` (20) or with
$S_k\le0$ dropped; $T_L=K^{-1/2}\sum_k(\hat\sigma_k^2-\hat\sigma_{U,k}^2)/S_k$ with
$\hat\sigma_k^2$ the (divide-by-$J_k$) variance of the AT score, $\hat\sigma_{U,k}^2=\sum_i\hat
p_{ik}(1-\hat p_{ik})$ and $S_k^2=(\hat\mu_{4,k}-\hat\sigma_k^4+\hat\delta_{4,k})/J_k$,
$\hat\delta_{4,k}=\sum_i\hat p_{ik}(1-\hat p_{ik})(1-2\hat p_{ik})^2$. **Bias correction**
(Stout, Froelich & Gao, 2001): kernel-smoothed IRFs of the test sample (abilities
$\Phi^{-1}(r/(N+1))$ of total-score ranks with ties broken by uniform draws, Gaussian kernel
with bandwidth $1.1N^{-1/5}$ on 161 points of $[-4,4]$; Ramsay, 1991), $B$ (`n_replications`, 100) unidimensional
data sets of the test sample's size with $\theta\sim N(0,1)$ and IRFs interpolated linearly,
$T=(T_L-\bar T_G)/\sqrt{1+1/B}$, $p=1-\Phi(T)$. **AT selection**: with `assessment_items` the
whole sample is tested; otherwise a random third (`training_fraction`) selects the AT and the
rest is tested (Froelich & Habing, 2008, use a separate subsample): among the clusters of the
Ward clusterings into 2–6 groups of the training conditional covariances (§4), with 2 to
`max_assessment_size` (half the items) members, the one whose split {AT, rest} has the largest
DETECT. This is in the spirit of Froelich & Habing's conditional-covariance AT selection, not
their exact ATFIND, and is documented as such. **Ensemble**: `dimensionality()` adds DIMTEST
($p\ge\alpha$) to question (B) for complete binary data (sixth split of the key), otherwise an
unavailable row. **Validation (V30)**: no implementation outside the stand-alone DIMPACK, so the
test is accepted on `validation/simulation/dimtest_study.py` (results in
`dimtest_study.json`): 2PL data, slopes $U(0.8,1.8)$, intercepts $N(0,0.8)$, items in two halves
on dimensions correlated $\rho$, 200 replications per condition, defaults throughout:

| Data | $N$ | $J$ | $\rho$ | mean $T$ | SD $T$ | reject at .05 | reject at .10 |
|---|---|---|---|---|---|---|---|
| unidimensional | 1000 | 20 | 1 | -0.07 | 0.72 | 0.005 | 0.020 |
| unidimensional | 2000 | 20 | 1 | -0.12 | 0.71 | 0.010 | 0.030 |
| unidimensional | 2000 | 30 | 1 | -0.03 | 0.73 | 0.010 | 0.025 |
| two-dimensional | 1000 | 20 | 0.7 | 4.85 | 0.97 | 0.990 | 0.995 |
| two-dimensional | 2000 | 20 | 0.7 | 6.94 | 0.88 | 1.000 | 1.000 |
| two-dimensional | 2000 | 30 | 0.8 | 6.50 | 0.86 | 1.000 | 1.000 |

(Rerun on 2026-11-25 with flexpyctt's NumPy generator, flexpyirt §16.18. With the JAX keys used before
the move the rejection rates at .05 were 0.020, 0.005, 0.000 and 0.990, 1.000, 1.000.)

The test is conservative: $\bar T_G$ removes the bias of $T_L$ (mean $T$ near 0) but $T_L$'s
standard deviation under the null is about 0.72 rather than 1, so the type I error is below the
nominal level; power against two dimensions correlated 0.7–0.8 is 0.99–1. A small $p$ is
therefore strong evidence of multidimensionality, a large $p$ weak evidence for unidimensionality
(stated in the docstring and the guide). Standardizing by the bootstrap SD of $T_G$ instead would
recalibrate it but departs from the published statistic; not done. The pieces are unit-tested
against direct computations, and `tests/test_dimtest.py` reruns a small version of the
study (20 null and 10 alternative replications).

## 8. Observed-score DIF (`mantel_haenszel()`, `mantel()`, `generalized_mantel_haenszel()`, `logistic_dif()`, `DIFResult`; V47)

DIF screening without an IRT model, in `flexpyctt.dif` (public layer: input checks, matching
scores, purification, tables) and `flexpyctt._dif` (NumPy kernels for one studied item). The
API is the one approved on flexpyirt issue #102, with the changes listed at the end.

**Common arguments.** `data`, keyword-only `group` (one label per row), `focal` (one label;
a list for the generalized test; every other row is the reference group, as difR's
`focal.name`), `items=None` (tested items), `anchor_items=None` (items whose total is the
matching score), `matching=None` (external matching variable; not with `anchor_items` or
`purify`), `purify=False`, `max_iter=10`, `p_adjust="none"` (`"holm"`, `"BH"`; R's
`p.adjust` on the finite p-values), `alpha=0.05`. **Matching**: the total of the anchor
items, plus the studied item when it is not an anchor (difR's rule); every distinct value is
a stratum (no thick matching). **Missing values** on the tested or anchor items raise
`SpecificationError` (owner decision 3 of flexpyirt#102: error, not silent row deletion; difR's
`rowSums(na.rm = TRUE)` would mix totals over different item sets).

**Purification** (difR `purify = TRUE`, `puriadjType = "simple"`): step 0 tests every item
on the given anchors; while the flagged set (unadjusted $p<\alpha$) is non-empty, the next
step uses the anchors minus the flagged tested items; it stops when the flagged set equals
the previous one (`converged=True`) or after `max_iter` steps (`ConvergenceWarning`; the table
is the last step, whose anchors exclude the items flagged one step earlier, as difR). Nothing
flagged at step 0 gives `n_iter=0`, `converged=True`. With user `anchor_items`, purification
removes flagged items from that set only (difR ignores `purify` when `anchor` is given; this
is the natural extension, tested against a direct call with the final anchors). The final
`flagged` is `adj_p < alpha`. `flag_history` keeps difR's `difPur` (one row per step).

**Mantel–Haenszel** (Mantel & Haenszel, 1959; Holland & Thayer, 1988): strata with
$T_k>1$; $\chi^2_{MH}=(\lvert\sum A-\sum E(A)\rvert-c)^2/\sum\operatorname{Var}(A)$ with
$c=1/2$ under `continuity_correction=True` **always** (Holland & Thayer, difR; R's
`mantelhaen.test()` sets $c=0$ when the difference is below $1/2$, which changes the statistic
of items without DIF only); $\hat\alpha_{MH}=\sum AD/T/\sum BC/T$ with $A,B$ the reference
right / wrong counts (so $\hat\alpha_{MH}>1$ favours the reference group); Phillips & Holland
(1987) variance of $\ln\hat\alpha_{MH}$; $\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$,
$SE(\Delta)=2.35\,SE(\ln\hat\alpha)$. **ETS classes** (owner decision 2: the full rule by
default; Zieky, 1993; Zwick, 2012): A if $\lvert\Delta\rvert<1$ or $\chi^2_{MH}$ is not
significant ($p\ge\alpha$ on the `p_adjust`-adjusted p-value, the one `flagged` uses, so B
and C items are always flagged; without adjustment it is the plain $p$); C if
$\lvert\Delta\rvert\ge1.5$ and $(\lvert\Delta\rvert-1)/SE(\Delta)>z_{1-\alpha}$ (a one-sided
test that $\lvert\Delta\rvert>1$, 1.645 at $\alpha=0.05$; some authors use 1.96); B otherwise. `classification="effect_size"`: A $<1\le$ B $<1.5\le$ C
(difR's printed codes use right-closed intervals; only exact ties differ). A zero or infinite
$\hat\alpha_{MH}$ gives a `FlexpycttWarning` (difR's "sparse data" warning).

**Mantel** (1963) for ordered items: the focal score sum against its hypergeometric
expectation, $df=1$, item values as scores; equal to $\chi^2_{MH}$ without correction for 0 / 1
items. **Liu–Agresti** (1996) cumulative common odds ratio
$\hat\psi=\sum_k\sum_{j<L}b_{jk}c_{jk}/T_k\big/\sum_k\sum_{j<L}a_{jk}d_{jk}/T_k$ ($a,c$: reference
/ focal counts at or below category $j$), **oriented as $\hat\alpha_{MH}$** (it reduces to
$\hat\alpha_{MH}$ for 0 / 1 items; difR's `liu_agresti_ccor()` reports the reciprocal). Its
SE is **Liu & Agresti's (1996) eq. 3**, which generalizes Robins, Breslow & Greenland (1986)
and is consistent both with a fixed number of large strata and with many sparse strata
("dually consistent"). With the focal group as their row 1,
$\widehat{\operatorname{Var}}(\ln\hat\psi)=\sum_k\hat\xi_k\big/(\sum_k\sum_jb_{jk}c_{jk}/T_k)^2$,
$\hat\xi_k=\sum_j\hat\phi_{jjk}+2\sum_{j<s}\hat\phi_{jsk}$,
$\hat\phi_{jsk}=\frac{n_{Fk}n_{Rk}}{T_k^2}\{\hat\psi d_{sk}a_{jk}/n_{Fk}\,[1+(\hat\psi-1)a_{sk}/n_{Rk}]
+c_{jk}b_{sk}/n_{Rk}\,[\hat\psi-(\hat\psi-1)c_{sk}/n_{Fk}]\}$ ($j\le s$). Matching on a
total score gives many small strata, where a large-strata delta method
($\operatorname{Var}(S-\hat\psi R)/S^2$ with plug-in multinomial variances, used before
review) is far too small: about 40% at four respondents per stratum. The estimator is not
invariant to reversing the category order; Liu & Agresti note that one can average the two
orderings and that the difference is trivial in practice. flexpyctt uses the categories in
increasing order as published, without averaging. difR's own SE is wrong (VALIDATION V47).

**Generalized MH** (Landis, Heyman & Koch, 1978; Somes, 1986; Penfield, 2001): per stratum
($T_k>1$) the $G\times C$ table of groups x observed categories; observed focal counts for
categories $1..C-1$ against $T\,\mathbf p\otimes\mathbf q$, covariance
$T^2/(T-1)\,(D_p-pp^\top)\otimes(D_q-qq^\top)$ restricted to those cells; $df=(G-1)(C-1)$.
A singular summed covariance (a category or group absent from every informative stratum) is
handled with the pseudo-inverse and $df=$ rank, with a `FlexpycttWarning`. It serves both
several focal groups with 0 / 1 items (difR `difGMH()`) and nominal categories
(`mantelhaen.test()` on an $I\times J\times K$ table).

**Logistic regression** (Swaminathan & Rogers, 1990; Zumbo, 1999): models
$S$, $S+G$, $S+G+SG$ fitted by Newton–Raphson in NumPy (no new dependency), from
$\beta=0$, until the max relative step is below $10^{-12}$ (100 iterations at most; a
singular information matrix, as under separation, stops it with a `ConvergenceWarning` and a
pseudo-inverse covariance). LRT = difference of deviances; Wald on the added coefficients of
the larger model (difR's `criterion = "Wald"`). Nagelkerke $R^2$ with $N$ = rows, $\Delta R^2$
= larger minus smaller model. Zumbo–Thomas (0.13, 0.26) and Jodoin–Gierl (0.035, 0.07)
classes on $\Delta R^2$ only, as difR prints them (the published rules add significance,
which is the `flagged` column); unlike the ETS default, no significance is folded in because
the cut points were proposed as effect sizes to read next to the test.

**Changes from the API proposed on flexpyirt#102.** (1) `mantel()`: `cumulative_odds_ratio_se` became
`log_cumulative_odds_ratio_se`, next to a new `log_cumulative_odds_ratio`, because the SE is of
the log (as `log_odds_ratio_se` of `mantel_haenszel()`). (2) `mantel()`, `generalized_mantel_haenszel()`
and `logistic_dif()` have a `df` column (also for the fixed-$df$ methods, so tables of
different methods line up). (3) `DIFResult` also has `flag_history`, `method` and the property
`flagged_items`. (4) The logistic coefficient columns are named `group_coefficient`,
`group_coefficient_se`, `interaction_coefficient`, `interaction_coefficient_se`. (5) Owner
decision 4 (standardization, STD P-DIF): not included, as in the scope list of flexpyirt#102.
Ordinal logistic DIF, the second PR of flexpyirt#102, was added later as
`ordinal_logistic_dif()` (V67, below).

**Standardization (`standardization_dif()`; V59).** Added after flexpyirt#102 at the owner's request
(2026-12-30), which replaces decision (5) above. For 0 / 1 items and two groups,
$\mathrm{STD\ P\text{-}DIF}=\sum_sK_s(P_{Fs}-P_{Rs})/\sum_sK_s$ over the matching scores where
both groups occur, with $K_s$ the focal (default; Dorans & Kulick, 1986), reference or total
count. The table also gives $P_F$, the standardized $P_R^{*}=\sum_sN_{Fs}P_{Rs}/\sum_sN_{Fs}$,
their odds ratio $\hat\alpha_{\mathrm{STD}}$ and $\Delta_{\mathrm{STD}}=-2.35\ln\hat\alpha_{\mathrm{STD}}$
(Dorans & Holland, 1993; always with the focal weights, as difR's `stdAlpha`), and the classes
A ($\le0.05$), B ($\le0.10$), C of Dorans, Schmitt & Bleistein (1992). **Decisions**: (1) the
method has no test, so the table has no `p` / `adj_p` and the function no `p_adjust` / `alpha`;
`flagged`, `flag_history` and purification use $\lvert\mathrm{STD\ P\text{-}DIF}\rvert>$
`threshold` (default 0.1, difR's `thrSTD`). `_run()` takes the flagging rule as an argument for
this. (2) The sign follows the literature (negative: harder for the focal group), which is the
opposite of $\Delta_{MH}$'s reading of $\hat\alpha>1$; `odds_ratio` and `delta` keep the
orientation of `mantel_haenszel()`. (3) 0 / 1 items only; the standard error of STD P-DIF
(Dorans & Holland, 1993) is not reported because no R implementation is available to check
it.

**SIBTEST (`sibtest()`; V60).** Shealy & Stout's (1993) test of uniform DIF with the regression
correction, also for ordered items (Chang, Mazzeo & Roussos, 1996, with the same estimator on
the item scores, as mirt). The matching score $X$ is the total of the anchor items without the
studied item, so `sibtest()` has no external `matching` (the correction needs the matching
items: their number $n$ and coefficient alpha $\hat\rho_g$ in each group).
$\hat\beta=\sum_k\hat p_k(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk})$,
$\hat\sigma^2=\sum_k\hat p_k^2(s^2_{Rk}/N_{Rk}+s^2_{Fk}/N_{Fk})$,
$\bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}(\hat V_k-\hat V_{gk})$,
$\hat V_{gk}=[\bar X_g+\hat\rho_g(k-\bar X_g)]/n$, $\hat V_k$ the mean of the two groups and
$\hat M_{gk}$ the slope between the two observed scores next to $k$; $\hat\beta>0$ favours the
reference group. **Decisions**: (1) the rules for a valid stratum are mirt's, so that results
can be compared: more than `min_count` (mirt's `Jmin`, 5) respondents in each group, a
non-constant studied score in each group, not the lowest or highest observed $X$. (2) $\hat p_k$
is the pooled proportion by default (mirt) and the focal proportion with `weights="focal"`
(Shealy & Stout; mirt's `pk_focal`). (3) **One difference from mirt**: when a group has no
respondent at a score next to a valid stratum, mirt takes that group's mean there as 0 in
$\hat M_{gk}$; an empty cell has no mean, so `sibtest()` leaves the stratum out. (4) Purification
is difR's (`_run()`); the studied item is never in its own matching score. **Left out**:
Crossing SIBTEST (mirt rounds the crossing point to one significant digit and regresses over
zero-filled strata; there is no second implementation to settle those choices), item bundles
and the guessing correction.

**Delta plot (`delta_plot()`, `DeltaPlotResult`; V61).** Angoff & Ford's (1973) method, added at
the owner's request (2026-12-31). $\Delta_{gj}=4\Phi^{-1}(1-p_{gj})+13$; the major axis
$\Delta_F=a+b\Delta_R$ has $b=[s_F^2-s_R^2+\sqrt{(s_F^2-s_R^2)^2+4s_{RF}^2}]/(2s_{RF})$ and
$a=\bar\Delta_F-b\bar\Delta_R$; $D_j=(b\Delta_{Rj}-\Delta_{Fj}+a)/\sqrt{b^2+1}$. **Decisions**: (1) a
result class of its own: there is no matching score and no test, and the axis and threshold
have no place in `DIFResult`; the shared fields (`anchor_items`, `n_iter`, `converged`,
`flag_history`, `flagged_items`) keep their meaning. (2) `threshold="normal"` (Magis & Facon,
2012) is the default, as in deltaPlotR; a number gives the fixed rule. (3) Purification follows
Magis & Facon (2013) with their three threshold rules, named `"ipp1"`, `"ipp2"`, `"ipp3"`; it
stops unconverged when fewer than three items remain unflagged. `n_iter` counts purification
iterations, where deltaPlotR's `nrIter` also counts the first fit. (4) Proportions are moved
into `proportion_range` (deltaPlotR's `extreme = "constraint"`); its `"add"` rule is not
included. (5) Missing responses are allowed: each proportion uses the item's respondents.

**Standardized mean difference (`standardized_mean_difference()`; V62).** Dorans & Schmitt's
(1991) extension of STD P-DIF to ordered items, added at the owner's request (2026-12-31):
$\mathrm{SMD}=\sum_kw_k(\bar x_{Fk}-\bar x_{Rk})$, $w_k=n_{Fk}/\sum_kn_{Fk}$. **Decisions**:
(1) the standard error is the one Zwick & Thayer (1996) recommend, from Mantel's
hypergeometric model. Given the scores in stratum $k$,
$\bar x_{Fk}-\bar x_{Rk}=F_k(1/n_{Fk}+1/n_{Rk})-\sum_{i\in k}x_i/n_{Rk}$ is linear in the focal
score sum $F_k$, so $\operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2(1/n_{Fk}+1/n_{Rk})^2
\operatorname{Var}(F_k)$ with the $\operatorname{Var}(F_k)$ of `mantel()`; their multinomial
standard error, which they found too small, is not included. (2) Unlike `standardization_dif()`,
the function has a test ($z=\mathrm{SMD}/SE$, two-sided normal), so it uses the common
`p` / `adj_p` / `flagged` columns and p-value purification. (3) `effect_size` is
$\mathrm{SMD}/s_x$ with $s_x$ the item's standard deviation over all respondents (divisor
$N-1$), and the classes A / B / C cut it at 0.17 and 0.25 (Zwick, Thayer & Mazzeo, 1997) without
folding in significance; the ETS rule also asks for a significant Mantel test, which is
`mantel()`'s `flagged`. (4) Only the focal weights are offered (the definition of SMD).

**Ordinal logistic regression (`ordinal_logistic_dif()`; V67).** The logistic-regression method
for ordered items (Zumbo, 1999; French & Miller, 1996; Crane et al., 2006), the part of
flexpyirt#102 left for a second PR. The studied item, with observed scores $c_0<\dots<c_{m-1}$,
follows the proportional-odds model (McCullagh, 1980)
$\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S$ $(M_0)$, $+\beta_2G$ $(M_1)$, $+\beta_3SG$
$(M_2)$, $k=1,\dots,m-1$, and the tests are those of `logistic_dif()`: $M_0$ against $M_2$
(`kind="both"`, $df=2$), $M_0$ against $M_1$ (`"uniform"`), $M_1$ against $M_2$
(`"non_uniform"`, $df=1$), by the likelihood ratio or by the Wald statistic of the added
coefficients in the larger model. **Decisions**: (1) **a new function, not an extension of
`logistic_dif()`**. `logistic_dif()` rejects studied items that are not 0 / 1 with a
`SpecificationError`, and flexpyirt re-exports it; accepting other scores would turn a
documented error into a result, and its arguments would have to carry `pseudo_r2`, which has
no meaning for the binary function's published output. A second function leaves every existing
result untouched and follows the pairs the module already has (`mantel_haenszel()` / `mantel()`,
`standardization_dif()` / `standardized_mean_difference()`). (2) **Same arguments and same table
columns as `logistic_dif()`** (`kind`, `test`, purification by `_run()`, `p_adjust`,
`delta_r2`, the two classes, `group_coefficient`, `interaction_coefficient` and their standard
errors), plus `pseudo_r2`; `method` is `"ordinal_logistic"`. With two categories the model is
$M_0$–$M_2$ of `logistic_dif()` and the two functions return the same table (tested). (3)
**Matching score**: the common rule (`_matching_score()`): the sum of the anchor items' scores
plus the studied item's when it is not an anchor, or the external `matching`; it enters the
model as a number, so it may be continuous. (4) **Categories**: the distinct observed scores of
the studied item in the pooled data, in increasing order. The scores need not be
$0,\dots,m-1$; a score nobody obtained is not a category (its threshold has no maximum
likelihood estimate), so the adjacent categories simply become neighbours; a category seen in
one group only is kept. Only the order of the scores enters the model of the studied item (their
values still enter the matching score). An item with a single observed score gets a row of NaN
and a `FlexpycttWarning`. (5) **Parameterisation and signs**: $P(x\ge c_k)$ on the left, so
that $\beta_2<0$ means lower odds of reaching each category for the focal group at $S=0$ (the
item is harder for it), as the coefficient of `logistic_dif()`; the thresholds $\alpha_k$
decrease in $k$ and $\alpha_1$ is the intercept of the binary model. Other programs:
`MASS::polr` and `ordinal::clm` write $\operatorname{logit}P(x\le c_{k-1})=\zeta_k-\eta$, so
their coefficients equal ours and $\zeta_k=-\alpha_k$; `VGAM::vglm(cumulative(parallel = TRUE))`
writes $\operatorname{logit}P(x\le c_{k-1})=\alpha^{V}_k+\eta^{V}$, so both its intercepts and
its coefficients have the opposite sign, while `cumulative(reverse = TRUE)` / `propodds()`, which
difR's `difPolyLogistic()` uses, is our parameterisation. (6) **Estimation**
(`_dif.ordinal_logistic_fit()`): Newton–Raphson on the log-likelihood
$\ell=\sum_i\ln[F(\eta_{i,y_i})-F(\eta_{i,y_i+1})]$ ($\eta_{ik}=\alpha_k+\mathbf x_i^\top\boldsymbol\beta$,
$\eta_{i0}=+\infty$, $\eta_{im}=-\infty$, $F$ logistic) with the analytic gradient and Hessian,
from $\boldsymbol\beta=0$ and the logits of the observed cumulative proportions; a step that
lowers $\ell$ or puts the thresholds out of order is halved; it stops when the largest relative
step is below $10^{-10}$ (100 iterations at most). The category probability is computed as
$F(u)[1-F(l)](1-e^{l-u})$, which does not cancel in the tails. $\ell$ is concave (Pratt, 1981),
so the maximum is unique when it exists; under separation it does not, the iteration ends
without convergence and the function issues a `ConvergenceWarning`, as `logistic_dif()`. (7)
**Standard errors from the observed information** $-\partial^2\ell/\partial\theta\partial\theta^\top$,
as `polr` and `clm`. The cumulative logit model is not a canonical-link model once $m>2$, so the
expected information differs: VGAM, and with it difR's Wald statistic, uses the expected
information, and the Wald statistics differ by a few percent (§10, V67). For $m=2$ the two
coincide. (8) **Effect size**: `pseudo_r2="nagelkerke"` (default) is the $R^2_N$ of
`logistic_dif()` with $D_{\text{null}}$ the deviance of the thresholds-only model
($-2\sum_cn_c\ln(n_c/N)$), which keeps the two functions identical on 0 / 1 items;
`"mckelvey_zavoina"` is $R^2_{MZ}=\widehat{\operatorname{Var}}(\hat\eta)/[\widehat{\operatorname{Var}}(\hat\eta)+\pi^2/3]$
(McKelvey & Zavoina, 1975; divisor $N-1$, as `VGAM::R2latvar()`), the one Zumbo (1999) proposes
for ordinal items. The classes use the Zumbo–Thomas and Jodoin–Gierl cut points on $\Delta R^2$
alone, as `logistic_dif()`; Jodoin & Gierl derived theirs for 0 / 1 items, which the docstring
says. **Left out**: the adjacent-category logit model (another likelihood, and its only
reference on hand would be `VGAM::acat`; difNLR's `difORD()`, which offers both models, is not
installed); the partial proportional-odds model and tests of the proportional-odds assumption;
more than two groups; lordif's iterative purification on IRT scores, which needs a fitted model.

## 9. Classical item analysis (V46)

In `item_analysis.py` (NumPy / SciPy / pandas), re-exported by flexpyirt (flexpyirt issue #101). The API is the one proposed in the issue and approved
by the owner (2026-11-26): `score_responses()`, `item_analysis()`, `coefficient_alpha()`
(`AlphaResult`), `coefficient_omega()` (`OmegaResult`), `distractor_analysis()`. The names do not
clash with flexpyirt's model-based `reliability()`. **Changes from the issue's sketch** (no
signature changed): `AlphaResult` also carries `confidence_level` and `if_deleted` has both
`alpha` and `standardized_alpha`; `OmegaResult` also carries the `correlation` matrix it was
fitted to and the `reversed_items` reversed before computing omega; `score_responses()` also
accepts the key as a sequence in column order.
**Missing data** (owner decision 2: the issue's `"pairwise"` default): everything is computed
from the pairwise-complete covariance matrix $C$ (R's `cov(use = "pairwise")`) and, for
standardized alpha and omega, the pairwise-complete correlation matrix (R's
`cor(use = "pairwise")`, not `cov2cor(C)`), as psych's `alpha()`. `"listwise"` drops incomplete
rows first. Rows with no response are dropped in both cases, so `n_obs` (the Feldt $n$) counts
respondents with at least one response; psych uses `nrow(x)`.
**Item–total and item–rest correlations** are $c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ and
$(c_j-C_{jj})/\sqrt{C_{jj}(\mathbf 1^\top C\mathbf 1-2c_j+C_{jj})}$ with $c_j=\sum_l C_{jl}$,
the Pearson correlations with $T$ and $T-x_j$ on complete data. psych's `r.drop` is the same
formula; its `raw.r` correlates with `rowSums(x, na.rm = TRUE)`, which treats a missing
response as 0 in the total and so is not the quantity alpha is built from. flexpyctt keeps the
$C$-based definition for both columns so that they, `alpha` and `alpha_if_deleted` describe
the same matrix; the difference from `raw.r` under missing data is tested and documented.
**Polyserial / biserial** (`correlation="polyserial"`): the two-step estimator of Olsson,
Drasgow & Dorans (1982), $\hat\rho=r\,\sigma_j/\sum_k\phi(\tau_{jk})$, with $\sigma_j$ the
item's SD (denominator $n$) and $\tau_{jk}=\Phi^{-1}$ of its cumulative proportions, both over
the item's observed scores; $r$ is the Pearson item–total (–rest) correlation above. This is
polycor's `polyserial(ML = FALSE)`, psych's `polyserial()` on complete data and, for two
categories, $r\sqrt{pq}/\phi(\Phi^{-1}(p))$. The issue's "thresholds from the margins, then
$\rho$" means this estimator: polycor's two-step version does not maximize over $\rho$ (the
maximum-likelihood polyserial, `ML = TRUE`, is not provided). psych's `biserial()` divides by
the $n-1$ SD of the total while using $p,q$, so it is this value times $\sqrt{(n-1)/n}$
(tested). Estimates outside $[-1,1]$ are set to $\pm1$ with a `HeywoodWarning`, as psych does.
`difficulty` is the mean over the largest observed score, so scores must be $\ge0$.
**Omega**: $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$ from the one-factor ULS
solution (`_efa.fit_factors`, the kernel of `efa()`), with $s_j=\operatorname{sign}(\lambda_j)$
($+1$ for a zero loading), i.e. psych's `omega.tot` (Revelle & Zinbarg, 2009) with its default
`flip = TRUE` and the observed total variance in the denominator. Items that load negatively
are reversed, as psych does (review of flexpyirt#127): otherwise one reverse-keyed item makes
$\mathbf 1^\top R\mathbf 1$ small and omega describes a total nobody would use. The reversal is
not silent: a `FlexpycttWarning` names the items and `OmegaResult.reversed_items` lists them,
while `loadings` and `correlation` stay those of the items as scored; reverse-scoring the items
first gives the same omega (tested). The model-implied form
$(\sum\lambda)^2/((\sum\lambda)^2+\sum\psi)$ equals it only under perfect fit and is not
reported. Calling the kernel instead of `efa()` admits three items (a just-identified model,
which `efa()` rejects for having no degrees of freedom). The Pearson matrix is smoothed with
`smooth_correlation` when not positive definite (pairwise matrices may not be), as
`polychoric()` does. lavaan's one-factor CFA (listed in the issue) was not used as a reference:
it fits ML to the covariance matrix, a different estimator on a different scale.
**Keyed scoring and options**: options are compared with `==` per cell, so codes of any type
work; a key option never chosen warns (usually a key in the wrong codes or type). In
`distractor_analysis()` a missing response scores 0 in $T$; each option's statistics use the
item's respondents; the key is listed even if nobody chose it. Score groups follow R's
`cut(T, quantile(T, 0:G/G), include.lowest = TRUE)` (type-7 quantiles, ties never split); equal
quantiles raise instead of silently merging groups.
**Validation (V46)**: `validation/r/ctt_item_analysis_reference.R`, see
§10. **Left out** (as in the issue): hierarchical $\omega$, split-half, Guttman
$\lambda$, glb, the upper–lower 27% index, plots (flexpyirt#103), weights. Split-half,
Guttman's $\lambda$, the glb and hierarchical $\omega$ were added later (§12).

## 10. Validation

Reference values come from R and are committed as JSON in `tests/reference/`; CI does not run R.
The generator scripts are in `validation/r/` (run them from the repository root), and
`validation/simulation/` holds the DIMTEST study. The case numbers continue flexpyirt's list
(V1–V57), so that a case keeps its number in both repositories; V58 onwards are flexpyctt's
own.

| ID | Contents | Reference | MS |
|---|---|---|---|
| V24 | Polychoric / tetrachoric correlations (simulated tetrachoric, mixed 2–5 categories, 10% MCAR, one-empty-cell 2 x 2 tables, LSAT7, Science) and smoothing | lavaan `lavCor(..., ordered = , missing = )`; psych `polychoric(..., smooth = FALSE, correct = 0)`, `cor.smooth()` | M5 |
| V25 | Number of dimensions: EKC, MAP (squared and fourth power), PCA / SMC eigenvalues on the V24 matrices; normal-data parallel-analysis references (3 sizes) | EFAtools `EKC()`, `PARALLEL()`; psych `vss()$map`; EFA.dimensions `MAP()`; independent R fourth-power MAP | M5 |
| V27 | DETECT: confirmatory (simulated 2D with true / wrong partitions, 1D, Science) and exploratory (simulated 3 clusters, given split) | sirt `conf.detect(use_sum_score = TRUE, smooth = FALSE)`, `expl.detect(use_sum_score = TRUE, estsample = )` | M5 |
| V28 | EFA (ULS, ML; every $k$ up to Hull's bound) and the Hull method (CAF, CFI, RMSEA) on the V24 matrices with $\ge 6$ variables and two simulated matrices | EFAtools `EFA(method = , rotation = "none")`, `HULL(method = , gof = )`; psych `fa(fm = "minres" / "ml", rotate = "none")` | M5 |
| V29 | Comparison data: PAF, the one-factor population generator from exported draws, rank-sum tests, `CD()` on 3-factor continuous, 2-factor ordinal and 1-factor binary data | EFAtools `.paf_iter`, `.simulate_cfm_empirical`, `CD()`; `wilcox.test(x, y, "less")` | M5 |
| V30 | DIMTEST: type I error and power (2PL; $N$ 1000–2000, $J$ 20–30; unidimensional and two dimensions correlated 0.7–0.8; 200 replications each) | none (no implementation outside DIMPACK): `validation/simulation/dimtest_study.py` | M5 |
| V46 | Classical item analysis (flexpyctt): keyed scoring, alpha (pairwise and listwise), item statistics, point-biserial / biserial / polyserial correlations, omega total (Pearson and polychoric), option analysis; simulated 10-item multiple-choice (complete, 5% MCAR) and 6-item 0–4 data (complete, 6% MCAR) | none (not mirt): psych `alpha()`, `score.multiple.choice()`, `responseFrequency()`, `polyserial()`, `biserial()`, `fa()`, `omega(nfactors = 1)`; ltm `cronbach.alpha()`, `biserial.cor()`; polycor `polyserial(ML = FALSE)`; lavaan `lavCor()`; base R for option statistics | flexpyctt |
| V47 | Observed-score DIF (flexpyctt, flexpyirt#102): Mantel–Haenszel with and without continuity correction, Holm / BH, purification, user anchors, an external matching variable (`difR::verbal`, simulated 2PL with uniform and non-uniform DIF); generalized MH for three groups and for nominal categories (simulated graded responses); Mantel's test and the Liu–Agresti odds ratio; logistic regression (both / uniform / non-uniform, LRT / Wald, purification, anchors, matching) | difR 6.1.0 `difMH()`, `difGMH()`, `difLogistic()`, `difMantel.poly()`, `liu_agresti_ccor()`; `stats::mantelhaen.test()`; direct R implementations: `validation/r/ctt_dif_reference.R`; the worked example of Liu & Agresti (1996, Table 1) | — |
| V58 | Conditional standard error of measurement: Lord, Keats (KR-20, KR-21), within-score-group ANOVA, Feldt–Qualls (items, halves and thirds as parts), Mollenkopf (degrees 2 and 3), Thorndike, the score ± z·CSEM band; simulated 12-item 0 / 1 data ($N=400$) and 8-item 0–3 data ($N=300$) | csemTools 0.2.1 `csemBinom()`, `csemFSG()`, `csemFeldtQualls()`, `csemMF()`, `csemThorndike()`, `kr20()`, `kr21()`; base R for the Feldt–Qualls estimate at scores with one respondent | — |
| V59 | Standardization DIF: STD P-DIF with focal, reference and total weights, the standardized odds ratio, purification (two thresholds), user anchors, an external matching variable (`difR::verbal`, simulated 2PL with three DIF items) | difR 6.1.0 `difStd()` | — |
| V60 | SIBTEST: $\hat\beta$, SE, $\chi^2$ and $p$ with total and focal weights, with and without the regression correction, `min_count`; purification, Holm / BH, user anchors (`difR::verbal`, simulated 2PL, simulated 0–3 items) | mirt 1.49 `SIBTEST()`; difR 6.1.0 `difSIBTEST(type = "udif")` | — |
| V61 | Delta plot: delta scores, major axis, distances, fixed and normal thresholds, purification with IPP1 / IPP2 / IPP3, another $\alpha$, 5% missing responses, a proportion of 1 and another proportion range (`difR::verbal`, simulated Rasch data with 30 items and four DIF items) | deltaPlotR 1.9 `deltaPlot(type = "response", extreme = "constraint")` | — |
| V62 | Standardized mean difference: SMD, Zwick–Thayer SE, $z$, $p$ and effect size with total-score matching, user anchors, an external matching variable and purification (simulated graded responses, 10 items scored 0–3, two DIF items); 0 / 1 items (`difR::verbal`); a single stratum | none for the polytomous SMD: base R from the definition (`validation/r/ctt_dif_smd_reference.R`); difR 6.1.0 `stdPDIF()` for 0 / 1 items; Mantel's statistic $(N-1)r^2$ for a single stratum; a simulation for the SE | — |
| V63 | Lower bounds to reliability: Guttman's $\lambda_1$–$\lambda_6$, the largest, smallest and average split-half coefficient and the extreme splits (simulated ordered items: 8 items with 5 categories, 9 items with 4 categories, 12 binary items, and the first with 8% missing responses); the same on standardized items; Spearman–Brown and Flanagan–Rulon coefficients of two given splits | psych 2.6.5 `splitHalf(covar = TRUE, check.keys = FALSE, brute = TRUE)`, `guttman()` (correlation matrix); base R `cor()` of the half scores | — |
| V64 | Revelle's $\beta$ and the worst split: simulated ordered items (8 items with one factor; 10 items in clusters of 4 and 6; 11 items in three clusters; the 10 items with two reverse-keyed; the 10 items with 8% missing responses; 30 items, beyond enumeration); Example 2.6 of Bauer (2026); 90 correlation matrices of 8, 11 and 14 items from the two simulation designs of Bauer (2026, §3.3) | blox 0.0.2 `bd.approx(search = "exhaustive")` and `bd.approx()` (HC-SVD) with `hc.beta()`; an enumeration written in the test | — |
| V65 | Distribution-free standard errors (van der Ark, 2025) of $\lambda_1$, $\lambda_2$, $\alpha$ and the Spearman–Brown coefficient, and per item of the item–rest correlation and alpha-if-deleted: simulated ordered items (6 items with 4 categories, $N=300$; 5 items with 5 categories and an uneven split, $N=150$), 8 binary items ($N=400$), and the three 0 / 1 items of Table 2 of the paper ($N=425$); a simulation of the standard errors and of coverage | the author's R functions (`seFunctions.R`, osf.io/y3bae); the two-step procedure in R with `numDeriv::jacobian()` (numDeriv 2016.8-1.1); lavaan 0.7.2 robust standard errors of defined parameters of a saturated model (`estimator = "MLM"`); the matrix of appendix F in base R | — |
| V66 | Bayesian estimation of $\alpha$, $\lambda_2$, $\lambda_6$ and $\omega$ (Pfadt et al., 2022): the posterior scale matrix and degrees of freedom, the posterior distribution of the coefficients of the covariance matrix, the full conditional distributions and the output of the sampler for $\omega$, HPD and equal-tailed intervals, split-$\hat R$ and the effective sample size (simulated normal items: 6 items, $N=200$; simulated items with 5 categories: 5 items, $N=60$, and its first 30 rows; also with other priors); the Cavalini example of the paper from its printed covariance matrix ($N=828$); simulations of large-sample agreement and of coverage | base R (`rWishart()`, the formulas of the paper written out, a sampler for $\omega$ written from eqs. 10–13); coda 0.19-4.1 `HPDinterval()`, `effectiveSize()`; lavaan 0.7.2 `cfa()`; Bayesrel 0.8.0 `strel()` (99,000 draws per case; with LaplacesDemon 16.1.8); the numbers printed in the paper | — |
| V67 | Ordinal logistic-regression DIF: the proportional-odds models $M_0$, $M_1$, $M_2$ of every item (thresholds, coefficients, standard errors, covariance, log-likelihood), likelihood-ratio and Wald statistics for both / uniform / non-uniform DIF, Nagelkerke and McKelvey–Zavoina $\Delta R^2$, purification (one to three steps, Holm / BH, another $\alpha$), user anchors, an external matching variable (simulated graded responses, 8 items: 3 categories with $N=700+350$; 4 categories scored 1, 2, 4, 7 with $N=600+600$; 5 categories without DIF, $N=450+250$; 5 categories with four DIF items, $N=800+500$) | ordinal 2025.12.29 `clm()`; MASS 7.3.65 `polr()`; VGAM 1.1.14 `vglm(cumulative(parallel = TRUE, reverse = TRUE))`, `R2latvar()`; DescTools `PseudoR2()`; difR 6.1.0 `difPolyLogistic()` | — |
| V68 | Additions to the conditional standard error of measurement: Lord's compound binomial (strong true score) model ($k$, the CSEM at every score, the two-term distribution); the bootstrap over items without and with strata (20,000 replications); the CSEM, overall SEM and reliability of scale scores by the binomial procedure and by the slope (Feldt–Qualls approximation) with $C$ = 1, 2, 3 and the default, for a linear, a curved, a rounded and an S-shaped conversion; simulated 12-item 0 / 1 data ($N=400$) and 8-item 0–3 data ($N=300$) | betafunctions 2.0.0 `Lords.k()`, `dcBinom()`; base R written from the formulas (enumeration of the two-term distribution with $k$ as the root of its defining condition; the closed-form limit of the bootstrap and a stratified bootstrap; enumeration of the binomial distribution mapped through the conversion; the slope); csemTools 0.2.1 `csemBoots()`, `scaleCSEM(method = "approx")`; `csemStrong()` only to record that it differs | — |
| V69 | ten Berge and Zegers' $\mu_0$–$\mu_3$, psych's $\lambda_5'$ and the greatest lower bound with its unique variances: simulated data (4 and 6 continuous items with unequal variances, 8 items with 5 categories, 12 binary items, 10 and 20 items with 4 categories and two factors, the 8 items with 5% missing responses, listwise and pairwise) and five covariance matrices (psych's four subtests, one factor, one factor with a dominant loading, compound symmetry, a negative covariance); the same $\mu$ and $\lambda_5'$ on standardized items | psych 2.6.5 `tenberge()`, `guttman()` (correlation matrix); for the glb psych `glb.algebraic()` with Rcsdp 0.1.57.6, the dual semidefinite programme minimized by BFGS in base R, closed forms, and `glb.fa()` loosely | — |
| V70 | Rotations of `efa()` and `factor_rotation()`: varimax, quartimax, oblimin ($\gamma$ = 0 and −0.5), geomin ($\varepsilon$ = 0.01 and 0.05) and promax (power 4 and 3), each without and with Kaiser normalization, on seven loading matrices (2–4 factors, 8–16 items; simple structure, cross-loadings, a general factor, and one with two local minima of geomin, where the best of 20 random starts is compared too); `efa(rotation=...)` end to end on simulated data (12 continuous items with 3 factors, 10 ordered items with 2 factors on polychoric correlations, 16 continuous items with 4 factors) | GPArotation 2025.3.1 `Varimax()`, `quartimax()`, `oblimin()`, `geominQ()` (the smallest of `eps` = 1e-9, …, 1e-6 that converges in 3,000 iterations); `stats::varimax(eps = 1e-15)`; the promax formulas written in base R; psych 2.6.5 `Promax()`, `kaiser(rotate = "Promax")`, `fa(fm = "minres", rotate = ...)`; `stats::promax()` only to record that it differs | — |
| V71 | `schmid_leiman()` and `hierarchical_omega()`: the general and group loadings, the second-order loadings, $\omega_h$, $\omega_t$, the explained common variance and the table by group factor, on simulated data (12 continuous items with 3 group factors, 12 ordered items on Pearson and on polychoric correlations, 16 items with 4 and 20 items with 5 group factors, a weak general factor, three reversed items, 5% missing responses, 16 binary items on tetrachoric correlations), with 2 factors and with 1 factor, with geomin and promax rotations and ML extraction, and from four given solutions (two factors with a positive and a negative correlation, a second-order Heywood case, three factors) | psych 2.6.5 `omega()` end to end and `omega(m = pattern, Phi = ...)` from a given solution; the same pipeline in base R with rotations of GPArotation 2025.3.1 run to convergence and `fa()` for the second order; lavaan 0.7.2 `lavCor()` for the polychoric matrices | — |

Notes on each case:

- **Polychoric correlations (V24, M5)**: not a mirt comparison. lavaan's `lavCor` on ordered
  variables (two-step ML by `nlminb` with analytic gradient and Hessian, $|\rho|\le0.999$, default
  `zero.add = c(0.5, 0)`) is the tight reference; a lavaan warning about non-convergence stops the
  script. psych's `polychoric` uses `optimize()` at its default tolerance and `mnormt::sadmvn`, so
  it is checked to 1e-3 only, on complete data and excluding pairs with a corrected zero cell
  (psych with `global = TRUE` applies no correction); with unequal category counts psych takes
  per-pair thresholds, which differs under missing data (6e-3 on the MCAR case), so that case is
  lavaan-only. A further self-check confirms that each pair's two-step gradient vanishes at the
  estimate. The bivariate normal CDF is unit-tested against Plackett's integral.
- **Number of dimensions (V25, M5)**: deterministic quantities are computed in R from the V24
  lavaan matrices, so both sides see the same input. EFA.dimensions' `PARALLEL()` masks
  EFAtools' when both are attached; the script calls `EFAtools::` explicitly. EFA.dimensions'
  fourth-power MAP is $(\operatorname{tr}(R^{*4})-p)/(p(p-1))$ (a matrix power; it exceeds 1 on
  these data), so the fourth power is compared with an independent elementwise implementation
  and EFA.dimensions' values are only recorded. Normal-data references are stochastic on both
  sides; the test uses a fixed key and compares the means by $z$ (standard error from the
  replications, $\sqrt2$ for two independent means) and the 95th percentiles in absolute value.
- **DETECT (V27, M5)**: sirt's `conf.detect()` is called with `smooth = FALSE`; with the
  default `smooth = TRUE` and `use_sum_score = TRUE` it subtracts raw item scores from the
  standardized total score, which mis-forms the rest-score groups (DESIGN §4). `expl.detect()`
  forces `smooth = FALSE` itself. Its returned `detect.unweighted` holds only the validation-half
  indices, so the script recomputes the estimation-half indices with `conf.detect()` on the
  estimation rows.
- **EFA and Hull (V28, M5)**: unrotated loadings are compared through the implied
  $\Lambda\Lambda^\top$ (invariant to column signs and to the order of equal eigenvalues).
  `HULL()`'s bound $J$ comes from a random parallel analysis, so the script records
  `settings$n_fac_max` and the test passes it as `max_factors`. EFAtools' `optim()`-based solutions
  are less tightly converged than flexpyirt's, so the test also checks that flexpyirt's objective is
  not above EFAtools' at EFAtools' $\psi=1-h^2$; the remaining differences are largest at Heywood
  solutions (bounded uniquenesses), which Hull includes for $k$ beyond the true number of factors.
- **Comparison data (V29, M5)**: CD is random on both sides. The generator is checked
  exactly by reproducing EFAtools' random draws in R (`set.seed`, then the same `sample()` /
  `rnorm()` calls in the generator's order), exporting them and feeding them to flexpyirt; this is
  exact for one factor, where the loadings' sign is fixed by the generator. The selection is
  checked on data sets where the answer is clear; the mean RMSEs are compared loosely because
  each side draws its own populations: 15% for the retained numbers of factors, and 60% for the
  rejected extra factor, whose single population varies much more (0.044 to 0.072 over six seeds
  where EFAtools' draw gave 0.048). JSON `auto_unbox` would turn a one-element $p$-value vector
  into a scalar, so the script writes `as.list()`.
- **DIMTEST (V30, M5)**: accepted on a simulation study instead of a reference
  comparison (DESIGN §7 has the table): with 200 replications the type I error at .05 is
  0.5–1.0% (conservative; the bootstrap removes the bias but $T$'s SD under the null is about 0.72)
  and the power 0.99–1.00. Rerun with `uv run python validation/simulation/dimtest_study.py`
  (about 4 minutes); the tests run 20 null and 10 alternative replications.
- **Classical item analysis (V46, flexpyctt, flexpyirt#101)**:
  `validation/r/ctt_item_analysis_reference.R` (R 4.6.2, psych 2.6.9, ltm
  1.2.0, polycor 0.8.2, lavaan 0.7.3) writes `tests/reference/v46_item_analysis.json`;
  `tests/test_item_analysis.py` compares. Four simulated cases: 10
  multiple-choice items ($N=500$, keys and distractors of varying pull, one item with five
  options) complete and with 5% MCAR, and 6 items scored 0–4 ($N=300$, graded model) complete and
  with 6% MCAR; plus three items for a just-identified omega and the complete 0–4 data with one
  item reverse-scored, where psych's default `flip = TRUE` reverses it (its `flip = FALSE` value
  is also recorded, 0.18 lower, and equals the unreversed formula). Observed differences: closed forms
  (alpha, standardized alpha, if-deleted values, Feldt bounds, means, SDs, item–total and
  item–rest correlations, point-biserial, polyserial and biserial, option proportions,
  point-biserials, mean scores and group proportions) $\le6\times10^{-15}$; keyed scores
  identical; omega total $\le7\times10^{-8}$ and loadings $\le1.4\times10^{-6}$ (psych's `fa()`
  stops its minres optimization earlier); polychoric matrices against lavaan $\le2\times10^{-8}$; the reversed item is the one psych
  reverses, and omega with it reversed equals omega of the data reverse-scored by hand.
  Known differences, each asserted in the tests: (1) psych's `raw.r` correlates with
  `rowSums(na.rm = TRUE)`, so with missing data it is compared with the $C$-based
  `colSums(C)/sqrt(diag(C) * sum(C))` computed in R, and `raw.r` itself only on complete or
  listwise data (DESIGN §9); `r.drop` is $C$-based in psych too and is compared in every
  case. (2) ltm's raw `cronbach.alpha(na.rm = TRUE)` takes the total variance from complete rows
  and the item variances from all observed scores, which is neither rule; it is compared on
  complete data only (its standardized alpha uses complete rows and matches `"listwise"`).
  (3) psych's `biserial()` equals the two-step biserial times $\sqrt{(n-1)/n}$. (4) psych's
  `polyserial()` counts missing rows in its $n$, so it is compared on complete data; with missing
  data the two-step factor $\sigma_j/\sum_k\phi(\tau_{jk})$ is recomputed in R. (5) Option
  statistics have no installed R implementation (TAM's `tam.ctt3` is not installed); the script
  computes them in base R from their definitions, and option proportions also match psych's
  `responseFrequency()`. lavaan's one-factor CFA, listed in the issue, was not used (ML on the
  covariance matrix is another estimator and scale).
- **Observed-score DIF (V47, flexpyctt, flexpyirt#102)**: references from difR 6.1.0 and base R,
  committed in `tests/reference/v47_dif.json`. Measured agreement: MH
  $\chi^2$, $\hat\alpha_{MH}$ and Phillips–Holland variance, GMH statistics (difGMH and
  `mantelhaen.test()` on groups x categories x strata tables), Mantel statistics and odds ratios
  to $10^{-10}$ relative (the computations are closed form); purification paths (`difPur`),
  iteration counts, convergence flags and final flags equal. Logistic regression: `difLogistic()`
  calls `glm()` with its default `epsilon = 1e-8`, which leaves the coefficients and statistics
  up to $2\times10^{-4}$ (relative) from the MLE on these data, so the script replaces
  `stats::glm.control` by one with `epsilon = 1e-14`; then LRT statistics, $\Delta R^2$ and
  coefficients agree to $10^{-8}$ and SEs and Wald statistics to $10^{-6}$ (`glm()`'s `vcov()`
  uses the IRLS weights of the previous iterate; the deviance criterion stops at a step of about
  $\sqrt{\epsilon}$). Known differences, checked in the tests: (1) `mantelhaen.test()` drops the
  continuity correction when $\lvert\sum A-\sum E(A)\rvert<1/2$ (difR and flexpyctt do not; three
  items of the simulated set); (2) `difMantel.poly()` rounds its output (statistic to 3, odds
  ratio to 4 decimals) and its purification removes a flagged item from its own matching
  score, so Mantel's statistic and its purification path are recomputed in R with difR's rule
  for the other methods, and `difMantel.poly()` is a rounded cross-check; (3)
  `liu_agresti_ccor(se = "liu_agresti")` differentiates $T=\sum ad/N-\hat\psi\sum bc/N$ with
  respect to the focal cumulative count as $a/N-\hat\psi b/N$ (the sign of $a/N$ is wrong) and
  divides by $\sum bc/N$ instead of $\sum ad/N$, so its `SE_log_Psi` is neither
  $SE(\ln\hat\psi)$ nor $SE(\hat\psi)$ (0.031 against a Monte Carlo SD of 0.0296 for $\psi=1.48$,
  300 replications of $N=20000$ in three strata; 0.14 against the Phillips–Holland 0.36 on a
  `verbal` item). flexpyctt and the R script's `la_eq3()` use instead Liu & Agresti's (1996)
  eq. 3, which stays valid with many small strata (DESIGN §8). Its R implementation, written
  in the paper's notation and independently of the Python one, reproduces the paper's worked
  example (Table 1, 28 centres: $\ln\hat\theta=-1.153$, SE .571), and the Python tests check
  the same published values, Mantel's 4.84 included. A plug-in delta method (used before
  review; 0.0291 against the Monte Carlo 0.0296 with large strata) gives 0.375 there and is about
  40% too small with four respondents per stratum. A Python Monte Carlo test (150 strata of 4
  and of 10 respondents, a four-category proportional-odds item, 400 replications) checks that
  the mean eq. 3 SE is within 10% of the Monte Carlo SD of $\ln\hat\psi$, and another checks
  that for 0 / 1 items with large strata it is within 1% of the Phillips–Holland SE. (4) `liu_agresti_ccor()` reports $1/\hat\psi$ of
  flexpyctt (difR's orientation: above 1 favours the focal group).
- **Conditional standard error of measurement (V58)**: `validation/r/ctt_conditional_sem_reference.R`
  (csemTools 0.2.1, with `digits = 12` so that its rounding does not limit the comparison)
  writes `tests/reference/v58_conditional_sem.json`; `tests/test_conditional_sem.py` compares.
  All six methods, KR-20 and KR-21 agree to the 12 printed decimals ($5\times10^{-12}$; Mollenkopf
  $10^{-10}$, a polynomial fit). Known differences, each asserted in the tests: (1) csemTools
  omits a score with a single respondent; `"anova"` and `"thorndike"` report NaN there, and
  `"feldt_qualls"` reports the respondent's own estimate, compared with a base R computation of
  the definition. (2) csemTools cuts its band off at the lowest and highest observed total;
  the band here is not cut off, and the tests cut it off the same way before comparing.
- **Standardization DIF (V59)**: `validation/r/ctt_dif_standardization_reference.R` (difR
  6.1.0) writes `tests/reference/v59_dif_standardization.json`. STD P-DIF agrees to $10^{-12}$
  and the odds ratio to $10^{-11}$ relative; flags, purification paths, iteration counts and
  convergence flags are equal. With `anchor = `, `difStd()` reports NA for the anchor items, so
  the tests pass the other items as `items=`.
- **SIBTEST (V60)**: `validation/r/ctt_dif_sibtest_reference.R` (mirt 1.49, difR 6.1.0) writes
  `tests/reference/v60_dif_sibtest.json`. $\hat\beta$, SE, $\chi^2$, $p$ and adjusted $p$ agree
  to $10^{-10}$; purification paths and flags are equal. The difference of §8 (an empty cell
  next to a valid stratum) is handled openly: the script records for each item whether it
  occurs (`empty_neighbour`: 1 of 24 items on `verbal`, none on the simulated data), the
  agreement test leaves those items out, and another test checks that the stratum is dropped
  and that the result then differs from mirt's. The simulated data get two all-wrong and two
  all-right respondents per group, so that the lowest and highest matching scores hold both
  groups whatever the matching items are; the script stops if the case still occurs in a
  purification run.
- **Delta plot (V61)**: `validation/r/ctt_dif_delta_plot_reference.R` (deltaPlotR 1.9) writes
  `tests/reference/v61_dif_delta_plot.json`. Proportions, deltas, axis parameters, distances
  and thresholds agree to $10^{-10}$; flags, purification histories and convergence are equal
  (`nrIter` is `n_iter` + 1, as deltaPlotR counts the first fit).
- **Standardized mean difference (V62)**: no R package on hand implements the polytomous SMD,
  so `validation/r/ctt_dif_smd_reference.R` computes SMD and its SE in base R from the
  definition, stratum by stratum, with difR's purification rule, and writes
  `tests/reference/v62_dif_smd.json`; agreement is $10^{-11}$. Three checks that do not depend
  on that script's formulas: on `verbal` the SMD equals difR's `stdPDIF()` to $10^{-12}$; with
  a single stratum $z^2$ equals Mantel's statistic, $(N-1)r^2$ in R and `mantel()` here; and a
  simulation without DIF (300 replications, $N=500$, six items scored 0–3, focal mean $-0.5$)
  checks that the mean SE is within 10% of the standard deviation of the estimates.
- **Lower bounds to reliability (V63)**: `validation/r/ctt_reliability_reference.R` (psych 2.6.5)
  writes `tests/reference/v63_reliability.json`; agreement is $10^{-11}$ (observed:
  $10^{-15}$). psych's `splitHalf(covar = TRUE)` gives $\lambda_2$, $\lambda_3$, $\lambda_4$,
  $\lambda_6$, the smallest and average coefficient and the two extreme splits, also with
  pairwise-complete covariances; $\lambda_1$ and $\lambda_5$ on the covariance matrix are from
  the definition in base R, and all six are compared with psych's `guttman()` by giving
  flexpyctt the standardized items. The coefficients of a given split are compared with
  `cor()` of the two half scores. Sampled splits have no R counterpart (different random
  streams); a test checks that they stay within the exhaustive extremes.
- **Revelle's beta (V64)**: `validation/r/ctt_revelle_beta_reference.R` (blox 0.0.2, installed
  in a private library; GPL, used for reference values only and its source not read) writes
  `tests/reference/v64_revelle_beta.json`. *Exhaustive search*: $\beta$ and the worst split
  agree with blox's exhaustive search to $10^{-12}$ (the reference has 15 digits; observed:
  $10^{-15}$) on the five data sets that can be enumerated, on Example 2.6 ($\beta=0.6207$,
  the paper's 0.62) and on all 90 design matrices, and with an enumeration written in the test
  (one split at a time, 2 to 9 items) to $10^{-13}$. The reverse-keyed case gives the same
  $\beta$ and split as the unreversed data. *HC-SVD search*: on the six data sets (30 items
  included) and the example flexpyctt and blox find the same split and $\beta$ ($10^{-12}$), which
  is the exact minimum wherever it can be enumerated. On the 90 design matrices neither
  heuristic always reaches the minimum, and the two are different algorithms (§12, decision 5):
  flexpyctt reaches it in 82, blox in 75; 73 are reached by both, 9 by flexpyctt only, 2 by
  blox only (design A, 11 items, $d=0.5$ and $d=1$), 6 by neither. Where flexpyctt misses, its
  value is at most 5.6% above $\beta$ (mean ratio over the 90: 1.003; blox: at most 6.6%, mean
  1.006). The test pins these counts and checks that both are never below the exact value.
  Not verified: the heuristic beyond 24 items against the exact minimum (it cannot be
  enumerated; the 30-item case only agrees with blox's heuristic), and Theorem 2.2's condition.
- **Standard errors of reliability coefficients (V65)**: `validation/r/ctt_reliability_se_reference.R`
  (numDeriv 2016.8-1.1, lavaan 0.7.2) writes `tests/reference/v65_reliability_se.json`;
  `tests/test_reliability_se.py` compares. **The reference of record is the author's R functions** (Open
  Science Framework, osf.io/y3bae, file `seFunctions.R`, 6707 bytes, last modified there on
  2026-06-04, retrieved on 2026-12-31, SHA-256
  `3155735a81521464d2287bc53cd0896efec2696b47136216e84e12f8a704043c`). (0) *The author's
  code*: `seLambda1()`, `seLambda2()`, `seLambda3()` and `seSplithalf()` for the four
  coefficients, `seCor()` of an item and its rest score, and `seLambda3()` on the remaining
  items for alpha-if-deleted. All standard errors on the four data sets agree to $10^{-11}$
  relative (observed: $8\times10^{-15}$). In particular `seLambda1()` returns 0.0187 on the first
  data set, not the 8.84 of eq. 25 as printed: the code computes the derivative of §12, decision
  6, so the printed Jacobian is a misprint in the article and not a different estimator. The
  OSF project states no licence, so the file is not in this repository: the R script reads it
  from the directory named in `FLEXPYCTT_VDARK_OSF_DIR`, leaves this reference out when the
  variable is not set (its test is then skipped), and writes the file's SHA-256 to the JSON.
  The other files of the project (the simulation script and its helpers) were not run. The
  references (1)–(3) are built without the author's code. (1) *The
  two-step procedure, literally*: the unique response patterns and their frequencies
  $\mathbf n$ are tabulated, every coefficient is a function $g(\mathbf n)$ (weighted moments,
  $N=\sum n$, divisor $N-1$), the Jacobian comes from numerical differentiation with respect to
  $\mathbf n$ (Richardson extrapolation) and the variance is
  $G(D(\mathbf n)-\mathbf n\mathbf n^\top/N)G^\top$. No analytic derivative enters. The standard
  errors of the four coefficients and of the item–rest correlation and alpha-if-deleted of every
  item agree to $10^{-7}$ relative (observed: $3\times10^{-9}$, the accuracy of the numerical
  derivative); the estimates to $10^{-12}$. (2) *lavaan*: the coefficients as defined parameters
  (`:=`) of a saturated covariance model with `estimator = "MLM"`; the robust covariance matrix
  of the sample covariances is then the ADF matrix and lavaan applies its own delta method.
  $\lambda_1$, $\lambda_2$, $\alpha$ and $\rho_{SB}$ agree to $10^{-6}$ relative (observed:
  $2\times10^{-7}$, lavaan's optimizer; its estimates differ from the sample values by
  $5\times10^{-8}$). There is no $N$ against $N-1$ factor: §12, decision 7. MBESS
  (`ci.reliability(interval.type = "adf")`) is not installed and was not used. (3) *Appendix F*:
  $\hat V_{\operatorname{vec}(C)}$ built from $d_{ij,n}$ in base R with the weights of appendix G
  (as corrected, §12 decision 6) and eq. H16: $10^{-11}$ relative (observed: $10^{-14}$). The
  value of the Jacobian as printed in eqs. G4–G9 is stored too, and a test asserts that it is
  not what flexpyctt returns. (4) *In the tests, without R*: eqs. 23–24 written out as printed
  ($10^{-11}$), and the general $e_n$ with $\Gamma$ from finite differences of $g(C)$
  ($10^{-7}$). (5) *Simulation* (in the tests; one factor, six items, loadings 0.5–0.8, $N=500$,
  600 replications, population values from $N=400{,}000$): the mean standard error over the
  standard deviation of the estimates is 0.981–0.992 for the four coefficients with 0 / 1 items
  and 0.968–0.975 with four categories (0.961–1.025 over the twelve item-level coefficients of
  both); the coverage of the 95% interval is 93.5–95.3% (item level: 93.3–95.7%). The test
  requires a ratio within 10% of 1 and a coverage of 92–98%. (6) *The paper's own numbers*: it
  reports no worked example of a standard error, only the simulation of Table 7 (scaled bias
  $-4.4$% to $-3.7$% at $N=100$ and within $\pm1.5$% from $N=500$; coverage 93.2–96.2% except
  $\lambda_2$ at $N=100$, 91.5%), with which (5) is in line; the frequencies of its Table 2 are
  one of the data sets. Not verified: behaviour with many
  items and few respondents; coverage near the boundary (the paper reports undercoverage
  there).
- **Bayesian reliability (V66)**: `validation/r/ctt_bayesian_reliability_reference.R` (base R,
  coda 0.19-4.1, lavaan 0.7.2, Bayesrel 0.8.0) writes `tests/reference/v66_bayesian_reliability.json`;
  `tests/test_bayesian_reliability.py` compares. **The reference of record is the authors' R
  package Bayesrel (`strel()`), layer (7) below.** It is not part of the usual R setup of this
  repository: it was installed from CRAN with its dependency LaplacesDemon 16.1.8 into a
  private library outside the repository, the script leaves the Bayesrel block out of the JSON
  when the package is missing, and the tests of layer (7) are then skipped. Only its exported
  function and its help pages were used; its source was not read. Monte Carlo output cannot agree with another program's random
  numbers digit by digit, so the checks come in layers, each with its own tolerance. Data: six
  normal items with one factor and unequal loadings, variances and means ($N=200$), and five
  items with five categories ($N=60$), each with the default priors and with another set
  ($\Psi=0.5I+0.1\,\mathbf 1\mathbf 1^\top$, $\nu_0=k+3$, $\boldsymbol\mu_0=\mathbf 1$,
  $\kappa_0=2$, $R_0=3$, $p_0=6$, $\alpha_0=3$, $\beta_0=2$, $h_0=2$). (1) *Exact pieces*:
  $\Psi_n$ and $\nu_n$ against base R ($10^{-10}$; observed $5\times10^{-13}$); the coefficients
  of a drawn $\Sigma$ against `guttman_lambda()` on data built to have that covariance matrix
  ($10^{-10}$); the HPD interval against `coda::HPDinterval()` and the equal-tailed one against
  `quantile()` on stored draws (1,999 and 37 draws, levels 0.5, 0.8, 0.95: $10^{-14}$); split-$\hat
  R$ and the effective sample size against the formulas of Gelman et al. (2013) written out in R
  on stored chains ($10^{-10}$ relative), and within 25% of `coda::effectiveSize()`, which is
  another estimator. (2) *The draws against closed forms* (in the tests): the mean and the
  variance of the entries of 200,000 inverse Wishart draws against
  $\Psi/(\nu-k-1)$ and the known variance, and the quantiles of alpha against
  `scipy.stats.invwishart`; each step of the sampler for $\omega$ with the other blocks fixed
  (200,000 draws): mean and variance of the factor scores, of $1/\phi$ (gamma), of
  $\psi_j^{-1}$ (gamma) and of the loadings given $\psi_j$, with a non-zero $\lambda_0$. All
  within 5 Monte Carlo standard errors. (3) *Distributional agreement with R*: mean, standard
  deviation and the 2.5%, 25%, 50%, 75% and 97.5% quantiles of the posterior of $\alpha$,
  $\lambda_2$ and $\lambda_6$ from 100,000 draws against 400,000 draws of `rWishart()` in R, and
  of $\omega$ from 64 chains of 1,200 draws (effective sample size about 50,000–60,000) against a
  sampler written in R from eqs. 10–13, item by item (4 chains of 25,000 sweeps; effective
  sample size 65,000–78,000 by coda). The tolerance is 5 standard errors of the difference,
  with $\mathrm{sd}\sqrt{1/N_1+1/N_2}$ for a mean, $1/\sqrt2$ of that for a standard deviation
  and the normal-density formula for a quantile; the largest observed is 3.1 (the 2.5% quantile
  of $\lambda_2$, where the normal density understates the error of a skewed posterior). In
  absolute terms the posterior means agree to $2\times10^{-4}$ or better. The R sampler is
  independent code for the same published algorithm: it checks the implementation, not the
  reading of the paper. (4) *The paper's own numbers* (the output of Bayesrel printed in
  appendix D for the Cavalini data, 8 items, $N=828$, 2,700 draws): the covariance matrix
  printed there reproduces the paper's frequentist $\alpha=.7783201$ and $\lambda_2=.7846576$ to
  all printed digits. Posterior mean and 95% HPD interval here (20,000 draws) against the paper:
  $\alpha$ .7778 [.7552, .7999] against .7774 [.7529, .7985]; $\lambda_2$ .7846 [.7623, .8057]
  against .7843 [.7611, .8055]; $\omega$ .7801 [.7568, .8024] against .7803 [.7575, .7998];
  $p(\lambda_2>.80)$ .080 against .075. The test allows 0.001 for a mean (the paper's Monte Carlo
  standard error is 0.0002), 0.004 for an interval limit and 0.02 for the probability. The
  $\omega$ uses data constructed to have the printed covariance matrix, which is enough because
  the sampler depends on the centred data only through it. *The prior scale matrix*: with
  `covariance_scale=1.0` the means are .7774 and .7842, 0.2 of the paper's Monte Carlo standard
  errors from the printed values, where the default ($10^{-10}I$, the formula as printed) is
  1.8 away. With $N=828$ and 2,700 draws that cannot separate the two readings; layer (7)
  does, at $N=30$, and it is the default that agrees with Bayesrel. (5) *Sanity*: with $N=200$ the posterior means are within a third of a
  posterior standard deviation of the sample $\alpha$, $\lambda_2$, $\lambda_6$ and of $\omega$
  from a one-factor model fitted by maximum likelihood (`lavaan::cfa()`); with $N=6{,}000$ they
  are within 0.001 of `coefficient_alpha()` and `guttman_lambda()` and within 0.003 of
  `coefficient_omega()` (items with unit variances); the same seed gives the same draws, and the
  draws of alpha do not depend on whether $\omega$ is asked for. (6) *Coverage* (one factor,
  five normal items, loadings 0.5–0.8, $N=100$, 200 replications, 1,000 draws each): the 95% HPD
  interval contains the population value in 94.5% ($\alpha$), 94.0% ($\lambda_2$) and 94.5%
  ($\omega$) of the replications, in line with the paper's Table 1 (93–95%); the test requires
  90–99%. A finding recorded rather than hidden: with a prior mean of the loadings other than
  0 the two signs of the factor are no longer equivalent, the posterior of $\omega$ has two
  modes of different mass and a chain stays near the one it starts in (chain means of 0.735 and
  0.742 on the second data set with $\lambda_0=0.5$, in R and here alike), so the comparison of
  whole chains keeps $\lambda_0=0$. (7) *Bayesrel* (0.8.0; `strel()` with `n.iter=34000`, `n.burnin=1000`,
  `n.chains=3`: 99,000 draws per case): the six normal items ($N=200$), the five items with five
  categories ($N=60$) and the first 30 rows of those, with the default priors of both programs,
  and the five items with other priors (`k0=1`, `df0=8`, `a0=3`, `b0=2`, here
  `covariance_scale=1.0`, `covariance_df=8`, `residual_shape=3`, `residual_rate=2`). Mean,
  standard deviation and the 2.5%, 25%, 50%, 75% and 97.5% quantiles of the posterior of
  $\alpha$ and $\lambda_2$ (100,000 draws here) and of $\omega$ (64 chains of 1,200 draws,
  effective sample size 49,000–59,000, against 65,000–77,000 by coda for Bayesrel), with the
  tolerance of layer (3): 5 standard errors of the difference. The largest observed is 1.95 for
  $\alpha$ and $\lambda_2$ and 3.25 for $\omega$ (a quantile); the posterior means agree to
  $3\times10^{-4}$ for $\alpha$ and $\lambda_2$ and $6\times10^{-4}$ for $\omega$, and the 95%
  HPD limits of $\omega$ to a tenth of a posterior standard deviation. *The prior scale matrix
  is settled*: Bayesrel documents `k0` as the multiplier of the diagonal of the scale matrix
  with default $10^{-10}$, and at $N=30$ its posterior means ($\alpha$ .8004, $\lambda_2$ .8178)
  are 0.7 and 1.0 standard errors from those of `covariance_scale=1e-10` (.8006, .8181) and 20
  and 21 from those of `covariance_scale=1.0` (.7953, .8130); the test requires less than 5 and
  more than 15. *$\lambda_6$ differs by definition*: Bayesrel's $\lambda_6$ is that of the
  correlation matrix of each draw (found from its output, which equals this form and not the
  other), here it is that of the covariance matrix, as in `guttman_lambda()`. The test computes
  the correlation form from the same draws and compares that (largest 2.2 standard errors), and
  checks that the two forms do differ on the six normal items, whose variances are unequal
  (.8186 here, .8258 in Bayesrel). *Defaults*: one run of Bayesrel with its defaults is stored
  (3 chains, 1,000 iterations, burn-in 50, no thinning: 2,850 draws; posterior mean and 95% HPD
  interval; $\alpha$, $\lambda_2$, the glb and $\omega$) and the test checks these facts, and
  that a default run here agrees with it to 0.002 in the means and 0.006 in the interval
  limits. The variance of the factor that Bayesrel reports has mean 0.97–1.00 and standard
  deviation close to $\sqrt{2/n}$, as a draw of $\phi$ given standardized scores has. Not
  verified: Bayesrel's order of the four steps (not visible from outside; the output agrees);
  Bayesrel's glb, $\lambda_4$ and its handling of missing scores, which are not implemented;
  categorical data (the model is normal); more items than about 20; coverage
  with very small samples or uncorrelated items (the paper reports undercoverage of $\lambda_2$
  there).
- **Ordinal logistic-regression DIF (V67)**: `validation/r/ctt_dif_ordinal_logistic_reference.R`
  (ordinal 2025.12.29, MASS 7.3.65, VGAM 1.1.14, DescTools, difR 6.1.0) writes
  `tests/reference/v67_dif_ordinal_logistic.json`; `tests/test_dif_ordinal_logistic.py` compares.
  Only exported functions and help pages of these packages were used. Data: four simulated sets
  of eight graded items (table above), with uniform and non-uniform DIF items, unequal group
  sizes and one set scored 1, 2, 4, 7. (1) *Model fits*: $M_0$, $M_1$ and $M_2$ of every item
  on the total score (96 fits, and 12 more with anchors and an external matching variable)
  against `ordinal::clm()` (Newton–Raphson with an analytic Hessian, gradient tolerance set to
  $10^{-10}$): thresholds and coefficients to $10^{-9}$ (observed $1.4\times10^{-13}$),
  standard errors and the covariance of the coefficients to $10^{-9}$ and $10^{-7}$ relative
  (observed $1.6\times10^{-13}$ on the standard errors), log-likelihoods to $10^{-8}$ (observed
  $1.2\times10^{-11}$). The script stops unless `MASS::polr()` (BFGS with a numerical Hessian,
  `reltol = 1e-14`) and `VGAM::vglm()` (Fisher scoring, `epsilon = 1e-10`) agree with `clm()`;
  measured: polr coefficients $1.1\times10^{-6}$, standard errors $1.9\times10^{-5}$,
  log-likelihood $4\times10^{-10}$; vglm coefficients $3.1\times10^{-7}$, log-likelihood
  $2\times10^{-11}$. (2) *Statistics*: likelihood-ratio statistics and Wald statistics (from
  `clm()`'s coefficients and covariance) for the three kinds of DIF to $10^{-7}$ relative,
  p-values and flags; likelihood-ratio statistics, p-values, flags, purification paths
  (`difPur`), iteration counts and convergence against `difR::difPolyLogistic()` to $10^{-6}$
  relative (observed $3.3\times10^{-8}$; difR leaves `vglm()` at its default tolerance), with
  purification runs of one, two and three steps, a run where nothing is flagged, Holm at
  $\alpha=0.05$ and BH at $\alpha=0.01$, user anchors and an external matching variable. So
  difR's matching rule (the anchors plus the studied item) and its purification rule are the
  ones of `_run()`. (3) *Effect sizes*: Nagelkerke's $R^2$ of every fit against
  `DescTools::PseudoR2(which = "Nagelkerke")` on the polr fits (checked in the script,
  $6\times10^{-13}$) and $\Delta R^2$ in the tests to $10^{-10}$; McKelvey & Zavoina's against
  `VGAM::R2latvar()` to $10^{-6}$ (observed $5\times10^{-8}$, vglm's convergence; with the
  divisor $N$ instead of $N-1$ the difference would be $2\times10^{-4}$). (4) *Identities* in the
  tests: 0 / 1 items give the table, flags and purification path of `logistic_dif()` for the
  three kinds and both tests ($10^{-8}$); exchanging the groups flips the sign of the group and
  interaction coefficients and leaves the tests unchanged; likelihood-ratio statistics are
  non-negative and additive ($M_0\to M_2=M_0\to M_1+M_1\to M_2$, $10^{-9}$), and so is
  $\Delta R^2$; a monotone recoding of the item's scores, or a score nobody obtained, changes
  nothing on a fixed matching variable; numerical first and second derivatives of the
  log-likelihood written in the test vanish at the estimate and reproduce the covariance. Edge
  cases: a constant item (NaN and a warning), a category absent from one group, complete
  separation and collinear covariates (no convergence, `ConvergenceWarning`). **Deliberate
  differences from difR**: (a) *Wald statistics*. difR takes `vglm()`'s covariance, the inverse
  of the expected information; flexpyctt uses the observed information, as `polr` and `clm`.
  The statistics differ by 1–4% on these data (they coincide for 0 / 1 items). That the
  information matrix is the whole difference is tested twice: difR's statistics equal those
  rebuilt in R from `vcov(vglm)` ($10^{-3}$; difR's fits stop earlier), and the expected
  information computed in the test at flexpyctt's estimates reproduces the latter to
  $10^{-5}$. (b) *Effect size*. difR's help calls its `deltaR2` McKelvey & Zavoina's and its
  printout Nagelkerke's; its value is neither (for one fit: 0.753, where `R2latvar()` gives
  0.419 and `PseudoR2()` 0.423). It is stored in the JSON for the record and not compared; the
  source was not read, so what it computes is not known. (c) *Missing responses*: difR drops
  incomplete rows item by item; flexpyctt raises an error, as every function of §8. (d) difR's
  rest-score matching (`match = "restscore"`) and continuous group variable are not offered.
  **Not verified**: nothing in the function is without a reference. difNLR's `difORD()` (named
  in the task as the reference) and lordif are not installed and were not used; the
  adjacent-category model is not implemented.
- **Additions to the conditional standard error of measurement (V68)**:
  `validation/r/ctt_conditional_sem_extra_reference.R` writes
  `tests/reference/v68_conditional_sem_extra.json`; `tests/test_conditional_sem_extra.py`
  compares. csemTools 0.2.1 (CRAN) is not in the system library: regenerating its values needs
  it in a private library (`R_LIBS=~/.local/share/flexpyctt/rlib Rscript ...`), and the same
  holds for betafunctions 2.0.0 (CRAN); without a package the script keeps its values already
  in the JSON and regenerates the rest. (1) **Compound binomial: betafunctions and base R.**
  Lord's $k$ agrees to $10^{-12}$ with `betafunctions::Lords.k()` given KR-20, once the
  variance of the total has the same divisor: `Lords.k()` uses $N-1$ and flexpyctt $N$ (for
  which the KR-20 property is exact; §11), so the script passes it the totals shrunk towards
  their mean by $\sqrt{(N-1)/N}$. On the totals as they are `Lords.k()` gives 1.1021 against
  1.1161, and the test reproduces that value too from the formula with the divisor $N-1$.
  `dcBinom()` equals the two-term distribution enumerated in base R to $10^{-14}$, which
  settles its sign. Independently of the closed form, the script enumerates Lord's two-term distribution,
  finds $k$ as the root (`uniroot`) of "mean error variance of the model = error variance of
  KR-20", with $E[\zeta(1-\zeta)]$ identified from $E[X(J-X)]$ by enumeration, and takes the
  factor from the enumerated variance; none of this uses the closed form of $k$. $k$ and the
  CSEM agree to $10^{-11}$. `csemStrong()` is **not** a reference: it returns Lord's value
  times $1-J(J-1)\tilde s_p^2/[\bar X(J-\bar X)-\tilde\sigma_X^2-\sum_jp_jq_j]$ (factor 0.782
  against 0.814 on these data), which the test reproduces to its 12 printed decimals and
  asserts to differ. betafunctions was installed with the owner's approval (2026-12-31); it
  has Lord's $k$ and the distribution but no CSEM, so the last step (Lord's unbiased estimate
  times $1-2k/J$) is compared with base R only. No published worked example could be reconstructed. (2) **Bootstrap.** With 20,000
  replications the CSEM is within 2% (about four Monte Carlo standard errors; observed at most
  0.5%) of the closed-form limit $\sum_hJ_hs^2_{ph}$ computed in base R, without and with
  strata, and within 5% of a base R stratified bootstrap of 4,000 replications; `csemBoots()`
  (20,000 replications, no factor $J/(J-1)$) is within 2% of the uncorrected limit and within
  3% of flexpyctt times $\sqrt{(J-1)/J}$ (observed at most 0.8%). The limit for 0 / 1 items is
  Lord's value to $10^{-10}$; the same seed gives the same table. Scores with one respondent
  are NA in `csemBoots()` and are compared with the limit only. (3) **Scale scores.** The
  binomial procedure agrees with the base R enumeration to $10^{-10}$ (CSEM at every score,
  `scale_sem`, `scale_reliability`), and for the linear conversion it is 5 times Lord's CSEM;
  csemTools has no such procedure. The slope agrees with base R and with
  `scaleCSEM(method = "approx")` to $10^{-10}$ for the four conversions and the four values of
  $C$ (0 / 1 items, Lord's CSEM) and for ordered items with the Feldt–Qualls CSEM; `scaleCSEM()`
  takes the ends of the table as the ends of the conversion, so for the ordered items it is
  compared with the conversion over the observed range. `scaleCSEM(method = "polym")` needs
  the package scam and is not compared (the polynomial version is not implemented).
  The 67 tests take about 1 second.
- **ten Berge's mu, lambda 5' and the greatest lower bound (V69)**:
  `validation/r/ctt_reliability_glb_reference.R` (psych 2.6.5; about 4 seconds) writes
  `tests/reference/v69_reliability_glb.json`; `tests/test_reliability_glb.py` compares.
  (1) **$\mu_r$**: `tenberge()` is given the covariance matrix (it takes the matrix as it is,
  unlike `guttman()`, which turns it into a correlation matrix), also the pairwise-complete
  one; $\mu_0$–$\mu_3$ agree to $10^{-12}$ (observed: $10^{-15}$) on the seven data sets, and
  on standardized items with the `tenberge` element of `guttman()`. `mu0` and `mu1` equal
  `coefficient_alpha()` and `guttman_lambda().lambda2`, and a test shows that the innermost
  power of $\mu_3$ is $c^8$: with $c^6$ the value differs from psych's by more than $10^{-4}$.
  (2) **$\lambda_5'$**: `guttman()$lambda.5p` on standardized items and the formula in base R
  on the covariance matrix, to $10^{-12}$ (observed: $10^{-15}$). The formula was established
  from psych's output, not from its help page (garbled) or its source (not read). Tests record
  that it is not a lower bound: 1.5, 1.138 and 1.039 for two, three and four identical items,
  and 0.687 against a glb of 0.637 on the four continuous items. **Decided by the owner**
  (2026-12-31): the coefficient stays in `GuttmanResult`, documented as not a bound.
  (3) **The glb: `psych::glb.algebraic()`.** It solves the same programme with Rcsdp (the
  CSDP solver). Rcsdp 0.1.57.6 (CRAN, a binary; it depends on nothing outside base R) is not in
  the system library: it was installed with the owner's approval (2026-12-31) into the private
  library `~/.local/share/flexpyctt/rlib`, so regenerating the reference needs
  `R_LIBS=~/.local/share/flexpyctt/rlib Rscript ...`; without it the script writes
  `rcsdp: null`, keeps every other value and the 13 comparisons are skipped (do not commit such
  a JSON). On the seven data sets, the pairwise-complete matrix and the five matrices (status
  0 in every case) the glb agrees to $10^{-7}$ (observed: $6\times10^{-11}$ to
  $2.8\times10^{-9}$) and the unique variances to $2\times10^{-5}$ times the mean item
  variance (observed: $2\times10^{-10}$ to $4.4\times10^{-6}$). The differences are CSDP's:
  flexpyctt's value is always the larger one, and it is within its own gap ($10^{-10}$) above
  the exact glb, so Rcsdp's glb is below the exact value by up to $3\times10^{-9}$ (a sum of
  unique variances slightly beyond the feasible maximum), which is the accuracy such a solver
  stops at. (a) *The dual programme solved in
  base R by another algorithm*: $\min\langle C,Z\rangle$ over $Z=YY^\top$ with rows of length
  $\sqrt{1+s_j^2}$, by BFGS (`optim`, analytic gradient, six starts), and the unique variances
  from complementary slackness, $u_j=(CZ)_{jj}/z_{jj}$. A dual value can only be above the
  maximum and flexpyctt's primal value only below, so the two bracket it: the glb agrees to
  $10^{-9}$ (observed: at most $1.3\times10^{-11}$, flexpyctt above R as its gap allows), and
  the unique variances to $10^{-6}$ (observed: $10^{-10}$ to $3\times10^{-7}$); this reference
  is tighter than Rcsdp's. (b) *Closed forms*: psych's example
  of four subtests has the integer solution $\mathbf u=(162,1,43,44)$, glb $=716/966$; one
  factor gives the unique variances and $\omega$ when no loading exceeds the sum of the others,
  and $u_j=c_{jj}+\sum_{i\ne j}e_ie_jc_{ij}$ with $\mathbf e=(1,-1,\dots,-1)$ when one does;
  compound symmetry gives alpha; two items in four configurations (including a negative
  covariance, glb 0, and a Heywood case); an item uncorrelated with the rest; a repeated item
  against the Schur complement solved separately. (c) *The certificate and the inequalities*:
  on every data set and on 40 random matrices the gap is at most $10^{-10}$, the solution is
  feasible, and the glb is not below $\lambda_1$–$\lambda_6$ and $\mu_0$–$\mu_6$ and not above
  1. (d) `glb.fa()` is within 0.04 on the data sets with 8 or more items; on the four items it
  gives 0.758 against 0.637 (an ultra-Heywood solution above the bound itself), so it is not a
  reference. No published worked example was used: the matrices of Bentler & Woodward (1980)
  and ten Berge & Sočan (2004) were not looked up; the four subtests are the example of psych's
  help page, which prints no result. The 89 tests take about 3 seconds.
- **Rotations (V70)**: `validation/r/ctt_efa_rotation_reference.R` (GPArotation 2025.3.1, psych
  2.6.5; about 95 seconds) writes `tests/reference/v70_efa_rotation.json`;
  `tests/test_efa_rotation.py` compares after aligning the factors (permutation and signs).
  (1) **GPArotation** (84 references: 7 matrices, 6 criteria, with and without normalization).
  GPArotation does not reach a small `eps` on most problems (see §5): the reference is the run
  with the smallest of `eps` = 1e-9, 1e-8, 1e-7, 1e-6 that converges in 3,000 iterations (2, 34,
  47 and 1 of the 84), and the tolerance follows it: $10^{-6}$, $10^{-6}$, $10^{-5}$,
  $10^{-4}$ on loadings, $\Phi$ and the rotation matrix (observed: $6\times10^{-9}$,
  $3\times10^{-7}$, $4\times10^{-6}$, $10^{-7}$; by criterion, varimax $8\times10^{-8}$,
  quartimax $6\times10^{-7}$, oblimin $4\times10^{-6}$, geomin $2\times10^{-6}$). The criterion
  values agree to $10^{-10}$ (observed: $2\times10^{-13}$), and flexpyctt's is never above
  GPArotation's by more than rounding: the remaining difference is GPArotation stopping early.
  (2) **`stats::varimax(eps = 1e-15)`** (another algorithm, pairwise planar rotations): to
  $10^{-7}$ (observed: $5\times10^{-8}$), with and without normalization.
  (3) **Promax**: the formulas of §5 written in base R from the same varimax solution, to
  $10^{-7}$ (observed: $4\times10^{-8}$), powers 4 and 3, with and without normalization;
  `psych::Promax()` (`normalize=False`) and `psych::kaiser(rotate = "Promax")`
  (`normalize=True`) to $10^{-4}$ (observed: $3\times10^{-5}$; their varimax step is
  `stats::varimax()` at its default `eps = 1e-5`). `stats::promax()` normalizes in its varimax
  step only; a test records that neither setting reproduces it (the loadings differ by 0.012
  to 0.62 on the seven matrices).
  (4) **Local minima**: on the matrix with two geomin minima, the identity start gives 0.4332
  in both programs and the best of 20 random starts 0.4228 in both (`n_starts=20`).
  (5) **`psych::fa()` end to end** (`n.rotations = 1`, `eps = 1e-8` for the rotation): the
  rotated loadings and $\Phi$ of quartimax, oblimin, geominQ, promax and Promax to
  $5\times10^{-5}$ (observed: $1.1\times10^{-5}$). The limit is psych's minres optimizer, not
  the rotation: its unrotated $\Lambda\Lambda^\top$ already differs by $1.4\times10^{-5}$, and
  from psych's own unrotated loadings the rotations agree to $10^{-7}$ (varimax) and $10^{-6}$
  (oblimin; observed $5\times10^{-8}$ and $10^{-8}$). psych's `rotate = "varimax"` is
  `stats::varimax()` at `eps = 1e-5` and is off by up to $3.8\times10^{-3}$; it is compared at
  $10^{-2}$, with a test that flexpyctt's criterion value is the better one on psych's
  loadings. Differences from psych's defaults: `fa()` takes the best of `n.rotations = 20`
  random starts where flexpyctt starts from the identity unless `n_starts` is given, and
  `fa()` normalizes for varimax and promax where flexpyctt's `normalize` is `False` for every
  method.
  (6) **Without R**: the identities $L=AM$, $\Phi=(M^\top M)^{-1}$, $LΦL^\top=AA^\top$; the
  analytic gradients against finite differences; exact recovery of a perfect simple structure;
  the order and signs of the factors (§5); one factor; the same
  result for the same `rng`; `efa()` without `rotation` returns exactly what it returned
  before. The 150 tests take about 7 seconds in one process.
- **Schmid–Leiman and hierarchical omega (V71)**:
  `validation/r/ctt_hierarchical_omega_reference.R` (psych 2.6.5, GPArotation 2025.3.1, lavaan
  0.7.2; about 14 seconds) writes `tests/reference/v71_hierarchical_omega.json`;
  `tests/test_hierarchical_omega.py` compares. The general factor is compared up to its sign
  (psych sometimes returns the opposite one, with every item reversed), group factors after
  alignment.
  (1) **`psych::omega()` end to end** (11 cases; `n.rotations = 1`): $\omega_h$ to
  $2\times10^{-5}$ (observed: $8\times10^{-6}$), $\omega_t$ to $10^{-6}$
  ($2\times10^{-7}$), the explained common variance to $10^{-5}$ ($5\times10^{-6}$), the
  general and group loadings, the uniquenesses and the table by group factor to
  $5\times10^{-5}$ ($3\times10^{-5}$). The limits are psych's: `omega()` does not pass a
  tolerance to the rotation (GPArotation's default `eps = 1e-5`), and its minres optimizer.
  (2) **The same pipeline in base R, run to convergence** (rotation at the smallest `eps` that
  converges, second order by `fa()`): $\omega_h$ to $5\times10^{-6}$ (observed:
  $2\times10^{-6}$), $\omega_t$ to $10^{-6}$, loadings to $5\times10^{-5}$.
  (3) **From a given solution** (`schmid_leiman()` against `omega(m = pattern, Phi = ...)`, so
  that only the transformation is compared): the general loadings, $\gamma$ and the table to
  $10^{-5}$ (observed: $5\times10^{-6}$, the limit being psych's one-factor `fa()` of
  $\Phi$); $\omega_h$ $7\times10^{-7}$; with two factors, where nothing is optimized, to
  $10^{-12}$. psych takes $V_X$ from the model-implied matrix there, so the coefficients are
  computed on that matrix in the test.
  (4) **Variants**: geomin, promax (both of psych's) and ML extraction: $\omega_h$ to
  $2\times10^{-5}$ (observed: $5\times10^{-6}$).
  (5) **The second-order Heywood case**: agreement with psych to $2\times10^{-3}$ only
  (observed: $6\times10^{-4}$), for the reason given in §12 (5).
  (6) **One factor**: $\omega_t$ equals `coefficient_omega()` to $10^{-12}$ and psych's to
  $10^{-6}$; $\omega_h$ is $(\sum_j|\lambda_j|)^2/V_X$ as in psych.
  (7) **Without R**: a population with an exact hierarchical structure is recovered
  ($\omega_h$, $\omega_t$ and the loadings to $10^{-7}$); $0\le\omega_h\le\omega_t\le1$ on
  every data set with two factors or more; reflecting a first-order factor changes neither the
  general loadings nor their sign;
  the two-factor warning; argument errors. Deliberate differences from psych: the loadings are
  shown for the items as scored (`reversed_items` lists those reversed in the sums); with two
  factors only the equal-loadings solution is offered (psych's `option = "equal"`, its
  default); one start unless `n_starts` is given. The 65 tests take about 3 seconds.

## 11. Conditional standard error of measurement (`conditional_sem()`, `CSEMResult`; V58, V68)

In `measurement_error.py`. Added at the owner's request (2026-12-30). `conditional_sem()`
estimates the standard error of measurement at each total score $x$ of $J$ items,
$\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}$, by one of six classical methods:

| `method` | $\hat\sigma^2_{E\mid x}$ |
|---|---|
| `"lord"` | $x(J-x)/(J-1)$ (Lord, 1955; 0 / 1 items) |
| `"keats"` | Lord's value times $(1-\rho_{XX'})/(1-\mathrm{KR21})$ (Keats, 1957; 0 / 1 items) |
| `"anova"` | $\frac{J}{J-1}\sum_js^2_{j\mid x}$ (Feldt, Steffen & Gupta, 1985) |
| `"feldt_qualls"` | mean over the respondents at $x$ of $\hat\sigma^2_{E\mid p}=\frac{k}{k-1}\sum_i[(X_{pi}-\bar X_{\cdot i})-(\bar X_{p\cdot}-\bar X_{\cdot\cdot})]^2$ from $k$ parts (Feldt & Qualls, 1996) |
| `"mollenkopf"` | fitted value of the polynomial regression of $\hat\sigma^2_{E\mid p}$ on $X_p$ (Mollenkopf, 1949) |
| `"thorndike"` | variance (divisor $n_x-1$) of the half-test difference at $x$ (Thorndike, 1951) |

**Decisions.** (1) **Keats**: KR-21 uses the variance of the total with divisor $N$, for which
$\sum_xn_x\hat\sigma^2_{E\mid x}/N=\sigma_X^2(1-\rho_{XX'})$ holds exactly; $\rho_{XX'}$ is KR-20
unless `reliability` is given, and a negative KR-20 raises. (2) **ANOVA**: among respondents with
the same total the respondents-by-items table has no between-respondent sum of squares, so $J$
times the residual mean square reduces to the formula; a score with one respondent is NaN.
(3) **Parts**: `parts` must split the items into parts of equal length (the estimate assumes
it; csemTools only warns); the default is one item per part. With two parts
$\hat\sigma^2_{E\mid p}$ is the squared half difference centred at its overall mean, while
`"thorndike"` centres at the mean of each score group; `"thorndike"` needs `parts` (no default
split is better than another). (4) **Mollenkopf**: least squares on every respondent (not on
the score-group means), degree 2 by default; a negative fitted value becomes 0; the total is
centred and scaled inside the fit and `coefficients` are for the raw total. (5) **Scores
listed**: `"lord"` and `"keats"` list 0 to $J$; the others the observed totals (the possible
range of ordered items is not known from the data). (6) **Missing data**: a total needs every
item, so incomplete rows are dropped; there is no `missing` argument. (7) **`sem`** is the root
of the respondent-weighted mean of $\hat\sigma^2_{E\mid x}$. (8) **Band**: `confidence_level`
adds $x\pm z\,\mathrm{CSEM}(x)$, not cut off at the ends of the scale (the ends are not known
for ordered items, and cutting would hide the width). **Validation (V58)**: see §10.

**Additions (V68).** Added at the owner's request (2026-12-31): two more values of `method`
and the CSEM of scale scores. Everything is an addition (new values of `method`, new optional
arguments with defaults, new fields of `CSEMResult` with default `None`, new columns of the
table only when `scale` is given), so the results of the six methods above do not change.

| `method` | $\hat\sigma^2_{E\mid x}$ |
|---|---|
| `"compound_binomial"` | Lord's value times $1-2k/J$, with Lord's $k$ (Lord, 1965; Feldt, Steffen & Gupta, 1985; 0 / 1 items) |
| `"bootstrap"` | mean over the respondents at $x$ of the variance of the total over resampled items, times $J/(J-1)$ (Colton, Gao & Kolen, 1997; Brennan, 1998) |

**Compound binomial (strong true score) model.** Lord (1965) lets the items differ in
difficulty: given the true proportion correct $\zeta$, the number-correct score has the
two-term approximation of the compound binomial distribution

$$
h(x\mid\zeta)=b(x;J,\zeta)-k\,\zeta(1-\zeta)\,\bigl[b(x;J-2,\zeta)-2\,b(x-1;J-2,\zeta)+b(x-2;J-2,\zeta)\bigr],
$$

with $b(x;n,\zeta)$ the binomial probability (0 outside $0\le x\le n$). Its mean is $J\zeta$
and its variance $(J-2k)\,\zeta(1-\zeta)$: the binomial error variance times $1-2k/J$. Lord's
$k$ is the value for which the mean error variance of the model is that of KR-20,
$\sigma_X^2(1-\mathrm{KR20})$:

$$
k=\frac{J^2(J-1)\,s_p^2}{2\,\bigl[\bar X(J-\bar X)-\sigma_X^2-J\,s_p^2\bigr]},
$$

with $s_p^2$ the variance of the item proportions correct (divisor $J$) and $\sigma_X^2$ the
variance of the total (divisor $N$); with these divisors $\sum_jp_j(1-p_j)=\bar X(J-\bar X)/J-J\,s_p^2$
and the property is exact. The estimate at $x$ replaces the binomial error variance by Lord's
(1955) unbiased estimate of it (Feldt, Steffen & Gupta, 1985):

$$
\hat\sigma^2_{E\mid x}=\frac{x(J-x)}{J-1}\Bigl(1-\frac{2k}{J}\Bigr)
=\frac{x(J-x)}{J-1}\Bigl[1-\frac{J(J-1)\,s_p^2}{\bar X(J-\bar X)-\sigma_X^2-J\,s_p^2}\Bigr].
$$

Decisions: (a) this, not an estimate that needs the fitted true-score distribution, is the
estimator: it is what csemTools' `csemStrong()` documents ("Lord (1965) as summarized by Tong
and Kolen (2018)") and what Feldt, Steffen & Gupta (1985) compare. The four-parameter beta
true-score distribution (Lord, 1965; Hanson, 1991) is not needed for it and is not
implemented. (b) $k=0$ when the items are equally difficult, and the method is then `"lord"`.
The factor is $(D-J^2s_p^2)/(D-Js_p^2)$ with $D=\bar X(J-\bar X)-\sigma_X^2$, which is in
$(0,1]$ whenever KR-20 is below 1; $D-Js_p^2\le0$ raises. (c) The scores listed are 0 to $J$,
as for `"lord"`. (d) New field `lord_k`. (e) The mean of these estimates is close to, not
equal to, $\sigma_X^2(1-\mathrm{KR20})$ (the model's own mean error variance is
$(J-2k)\,D/[J(J-1)+2k]$, which is equal to it); `"keats"` is the method whose mean is exact.
(f) **csemTools 0.2.1 computes another factor**: its `csemStrong()` returns Lord's value times
$1-J(J-1)\tilde s_p^2/[\bar X(J-\bar X)-\tilde\sigma_X^2-\sum_jp_j(1-p_j)]$, with the
divisors $J-1$ and $N-1$ in $\tilde s_p^2$ and $\tilde\sigma_X^2$ and with $\sum_jp_jq_j$
where Lord's $k$ has $J\,s_p^2$ (established from its output and its `summary`, not from its
source). That value does not make the model reproduce KR-20, so flexpyctt does not follow it,
and `csemStrong()` is not the reference for this method (§10). (g) **Divisor of
$\sigma_X^2$**: betafunctions' `Lords.k()` computes the same $k$ with the variance of the total
taken with divisor $N-1$; flexpyctt keeps $N$, as in `"keats"`, so that the KR-20 property is
exact. The two differ by a factor of order $1/N$. Its binomial-equivalent scores
for ordered items (`score.type = "poly"`) are not implemented either: the model is for 0 / 1
items.

**Bootstrap.** For 0 / 1 and ordered items. In each of `n_replications` replications $J$ items are
drawn with replacement, the same draw for every respondent (Colton, Gao & Kolen, 1997, who
draw one set of prompts per replication), and the total $X^*_{pb}$ on the drawn items is
computed. With `strata` (sets of items, e.g. content areas or item formats; every item in
exactly one stratum, at least two items each, lengths may differ), $J_h$ items are drawn
within each stratum $h$ independently. The estimate for respondent $p$ is

$$
\hat\sigma^2_{E\mid p}=\sum_h\frac{J_h}{J_h-1}\cdot\frac{1}{B-1}\sum_{b=1}^{B}\bigl(X^*_{phb}-\bar X^*_{ph\cdot}\bigr)^2,
$$

the variance over replications of the stratum subtotal, summed over strata (one stratum of
all items without `strata`), and $\hat\sigma^2_{E\mid x}$ is its mean over the respondents
with total $x$. Decisions: (a) **the factor $J_h/(J_h-1)$**. The variance of a bootstrap
subtotal has expectation $\sum_{j\in h}(x_{pj}-\bar x_{ph})^2$, which is $(J_h-1)/J_h$ times
the unbiased estimate $J_h\,s^2_{ph}$ of the error variance of a total over $J_h$ sampled
items (Brennan, 1998: the conditional absolute error variance of generalizability theory).
With the factor the bootstrap converges, as $B\to\infty$, to $\sum_hJ_hs^2_{ph}$; for 0 / 1
items without strata this is Lord's $x(J-x)/(J-1)$, and with strata the stratified binomial
error variance $\sum_hx_h(J_h-x_h)/(J_h-1)$ (Feldt, 1984). csemTools' `csemBoots()` and Colton
et al. do not apply the factor; without strata their CSEM is $\sqrt{(J-1)/J}$ times this one.
(b) The same draw for every respondent: the expectation of each respondent's variance is the
same as with independent draws and the cost is one matrix product. (c) Arguments `n_replications`
(default 1000, at least 2), `rng` (a `numpy.random.Generator` or an integer seed; the same
seed gives the same result) and `strata`; new field `n_replications`. (d) The scores listed are the
observed totals; a score with one respondent has an estimate (as `"feldt_qualls"`), where
`csemBoots()` reports NA. (e) Because the limit is a closed form, the bootstrap is useful
mainly for strata and as a check; the Monte Carlo error of $\hat\sigma^2_{E\mid p}$ is of
relative order $\sqrt{2/B}$. (f) The quantile groups, the polynomial smoothing and the
carry-forward filling of `csemBoots()` are not implemented (`"mollenkopf"` smooths).

**Scale scores.** With `scale`, a raw-to-scale conversion $s(x)$, the table gets the columns
`scale` ($s(x)$) and `scale_csem`, and the result the fields `scale_method`, `scale_sem` and
`scale_reliability`. `scale` is a mapping or a `pandas.Series` from raw score to scale score,
or a sequence read as the scale scores of the raw scores $0,1,\dots$; its raw scores must be
consecutive integers and cover every score of the table (so the totals must be integers). The
conversion may be non-linear, rounded and non-monotone. An argument of `conditional_sem()`
rather than a new function, because the scale-score CSEM is derived from the raw-score
estimate of the chosen `method` and belongs in the same table. Two values of `scale_method`:

- `"binomial"` (Brennan & Lee, 1999; Lee, Brennan & Kolen, 2000; only with `method="lord"`,
  where it is the default). The scale-score analogue of Lord's estimate: the conditional
  distribution of the raw score is binomial at the respondent's observed proportion correct,
  it is mapped through the conversion, and the variance carries the same factor $J/(J-1)$ as
  Lord's:

  $$
  \hat\sigma^2_{E(S)\mid x}=\frac{J}{J-1}\Bigl[\sum_{i=0}^{J}s(i)^2\,b(i;J,x/J)-\Bigl(\sum_{i=0}^{J}s(i)\,b(i;J,x/J)\Bigr)^2\Bigr].
  $$

  For $s(x)=a+bx$ it is $b^2$ times Lord's value.
- `"slope"` (Feldt & Qualls, 1998, the approximation method; any `method`, and the default for
  the others). The raw-score CSEM is multiplied by the slope of the conversion over
  $x\pm C$, cut off at the ends $[x_{\min},x_{\max}]$ of the conversion:

  $$
  \mathrm{CSEM}_S(x)=\Bigl|\frac{s(u)-s(l)}{u-l}\Bigr|\,\mathrm{CSEM}(x),\qquad u=\min(x+C,x_{\max}),\quad l=\max(x-C,x_{\min}).
  $$

  $C$ is `half_width`, a positive integer; the default is csemTools' rule, 1.5 times the mean
  of the CSEMs of the table (NaN left out), rounded (half to even), at least 1. A wider
  interval smooths a rounded conversion more.

Decisions: (a) **conditioning** is on the observed score, as in the rest of the table: the
binomial procedure evaluates the distribution at the true proportion $x/J$ of each respondent
(Brennan & Lee, 1999). The CSEM as a function of true score with a fitted four-parameter beta
true-score distribution (Kolen, Hanson & Brennan, 1992) is not implemented. (b)
**`scale_sem`** is the root of the respondent-weighted mean of the conditional scale-score
error variances (over the scores with an estimate), and **`scale_reliability`** is
$1-\mathrm{scale\_sem}^2/\sigma^2_S$, with $\sigma^2_S$ the variance (divisor $N$) of the
respondents' scale scores (Brennan & Lee, 1999; Lee, Brennan & Kolen, 2000); NaN when the scale
scores do not vary. (c) `"binomial"` is not offered for `"keats"` and `"compound_binomial"`
(their scale-score analogues need the two-term distribution at an estimated true score, for
which no reference was found) nor for the stratified (compound binomial) procedure of Brennan
& Lee (1999). (d) The band of `confidence_level` stays on the raw-score metric. (e) Missing
data: as before, incomplete rows are dropped.

**Sources.** The formulas of Lord's $k$ and of the compound binomial estimate were derived
here from the model (the derivation of $k$ from the KR-20 condition is reproduced numerically
in the reference script) and agree with the form in which they are usually quoted; the
articles of Lord (1965), Feldt, Steffen & Gupta (1985), Feldt & Qualls (1998) and Brennan & Lee
(1999) themselves were not available when this was written. The binomial scale-score
procedure follows the description in Lee, Brennan & Kolen (2002, ACT Research Report 2002-5,
eq. 19: "a scale-score analogue of Lord's SEM"), and the bootstrap the procedure of Colton,
Gao & Kolen (1997, ACT Research Report 97-3).

**Left out**: the four-parameter beta true-score distribution and everything that needs it
(the CSEM as a function of true score, Kolen, Hanson & Brennan, 1992; classification
consistency); the stratified scale-score procedure of Brennan & Lee (1999); the polynomial
(derivative) version of the Feldt–Qualls method; bootstrap CSEM of scale scores; binned
tables and plots. **Validation (V68)**: see §10.

## 12. Lower bounds to reliability (`split_half()`, `guttman_lambda()`, `revelle_beta()`, `reliability_standard_errors()`, `bayesian_reliability()`, `ten_berge_mu()`, `greatest_lower_bound()`, `hierarchical_omega()`; V63, V64, V65, V66, V69, V71)

In `reliability.py`. §9 left split-half and Guttman's $\lambda$ out, as the issue of that time
did; they are added at the owner's request (2026-12-31). Both work from the item covariance
matrix $C$ with the missing-data rules of `coefficient_alpha()` (§9), whose helpers they use,
so that $\lambda_3$ is exactly `coefficient_alpha().alpha`.

**`split_half()`** (`SplitHalfResult`): for one split into $A$ and $B$,
$r_{AB}=\sigma_{AB}/(\sigma_A\sigma_B)$, $\rho_{SB}=2r_{AB}/(1+r_{AB})$ and
$\lambda_4=4\sigma_{AB}/\sigma_X^2$. The default split is odd against even positions; the
halves need not be of equal size.

**`guttman_lambda()`** (`GuttmanResult`): with $\sigma_X^2=\mathbf 1^\top C\mathbf 1$,

$$\lambda_1=1-\frac{\operatorname{tr}C}{\sigma_X^2},\quad
\lambda_2=\lambda_1+\frac{\sqrt{\frac{k}{k-1}\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},\quad
\lambda_3=\frac{k}{k-1}\lambda_1,\quad
\lambda_5=\lambda_1+\frac{2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},\quad
\lambda_6=1-\frac{\sum_j1/(C^{-1})_{jj}}{\sigma_X^2},$$

and $\lambda_4$ the largest $4\sigma_{AB}/\sigma_X^2$ over the splits into halves of
$\lfloor k/2\rfloor$ and $\lceil k/2\rceil$ items. **Decisions**: (1) the covariance matrix, not
the correlation matrix (psych's default `covar = FALSE`): the bounds are for the total of the
items as scored; standardizing the items first gives psych's default. (2) $\lambda_4$ is found
by enumerating every distinct split (for even $k$ a split and its mirror image are one, so the
first item stays in the first half); unequal halves are not searched, as in psych. Above
`max_splits` (default 100,000; reached beyond 20 items) the function examines `max_splits`
random splits drawn with `rng`, reports `exhaustive=False`, and `lambda4` is then only the
largest coefficient found. psych switches to sampling above 15,000 ordered splits. (3) The
smallest and the average coefficient are returned with the splits that give the extremes;
this smallest coefficient is psych's `splitHalf()$minrb`. It is not Revelle's $\beta$, which
searches splits of any sizes on the correlation matrix (`revelle_beta()`, below). (4) No absolute value and no automatic reversal of items:
psych takes $\lvert\cdot\rvert$ of every split-half coefficient and reverses negatively loading
items by default (`check.keys`); here a reverse-keyed item must be rescored by the user, as for
`coefficient_alpha()`. (5) $\lambda_6$ needs $C^{-1}$: when the smallest eigenvalue of $C$ is
not above $10^{-10}$ times the largest, it is NaN with a `NotPositiveDefiniteWarning` (psych
uses a generalized inverse). (6) The docstring warns that the maximized $\lambda_4$ is biased
upward in samples (ten Berge & Sočan, 2004). **Left out**: hierarchical $\omega$ (added later,
at the end of this section, V71) and
standard errors of $\lambda_4$–$\lambda_6$ (those of $\lambda_1$–$\lambda_3$ are in
`reliability_standard_errors()`, below). The greatest lower bound, ten Berge's $\mu$ and
$\lambda_5'$, left out at first, are at the end of this section (V69).
**Validation (V63)**: see §10.

**`revelle_beta()`** (`RevelleBetaResult`; added at the owner's request, 2026-12-31): Revelle's
(1979) $\beta$, the worst split-half coefficient, as defined and computed by Bauer (2026). With
$p$ items, correlation matrix $R$, a split into item sets $j$ and $j'$ of $p_j+p_{j'}=p$ items
and $\lVert A\rVert_{1,1}=\sum_k\sum_l\lvert a_{kl}\rvert$,

$$\beta=\min_{(j,j')}\frac{\lVert R_{jj'}\rVert_{1,1}/(p_jp_{j'})}{\lVert R\rVert_{1,1}/p^2}$$

(Bauer, 2026, eqs. 2–3): the mean absolute correlation between the two sets over the mean
absolute entry of $R$ (unit diagonal included), minimized over the $2^{p-1}-1$ splits. The
minimizer is the split with the smallest mean absolute between-set correlation (Remark 2.1), so
the search is the first step of divisive clustering with average linkage. **Decisions**:
(1) *Correlation matrix*, as in the paper, although the rest of `reliability.py` uses $C$:
$\beta$ is the coefficient of the standardized items. $R$ is the pairwise-complete covariance
matrix of §9 scaled by its diagonal, so `missing` means the same as elsewhere (with missing
responses this is R's `cov2cor(cov(x, use = "pairwise"))`, not `cor(x, use = "pairwise")`).
(2) *Splits of any sizes*: this is what separates $\beta$ from
`guttman_lambda().min_split_half` (equal sizes, covariance matrix, $4\sigma_{AB}/\sigma_X^2$).
For two sets of $p/2$ items and no negative correlation the coefficient of a split equals
$4\sigma_{AB}/\sigma_X^2$ of the standardized items, so then
$\beta\le$ `min_split_half` of the standardized items; the docstring and the guide say that the
two are different quantities. (3) *Absolute values*, as in the definition: reversing an item
changes neither $\beta$ nor the worst split, so reverse-keyed items need no rescoring here
(unlike `guttman_lambda()` and `coefficient_alpha()`), and a negative correlation counts with
its size rather than lowering the coefficient. (4) *Exact when it can be*: `method="auto"`
(default) enumerates every split when there are at most `max_splits` (default $10^7$: up to 24
items, $2^{23}-1=8{,}388{,}607$ splits, under a second; the first item stays in the first set and
the splits are evaluated in chunks of $2^{15}$) and reports `exhaustive=True`; above that it
uses the HC-SVD search and reports `exhaustive=False`. `method="exhaustive"` raises above
`max_splits`; `method="hcsvd"` forces the heuristic. No `rng`: both searches are deterministic.
(5) *HC-SVD search* (Bauer, 2025, arXiv:2308.06820; Bauer, 2026, §2.2), written from the papers:
for each of the first $p-1$ eigenpairs $(l_k,\mathbf v_k)$ of $M=R^{\circ h}$ (element-wise
power, `hadamard_power`, default 2 as in the papers) and each $s=1,\dots,p-1$, a sparse
approximation of $\mathbf v_k$ with $s$ zero components is computed by the rank-one iteration
of Shen & Huang (2008) with soft thresholding,
$\tilde{\mathbf v}=\operatorname{sign}(\mathbf z)(\lvert\mathbf z\rvert-\lambda_s)_+$ with
$\mathbf z=M_k^\top\mathbf u$ and $\lambda_s$ the $s$-th smallest $\lvert z_j\rvert$, then
$\mathbf u\leftarrow M_k\tilde{\mathbf v}/\lVert M_k\tilde{\mathbf v}\rVert_2$, started at
$\mathbf u=\mathbf v_k$ and stopped when $\mathbf u$ moves by less than $10^{-8}$ (at most 500
iterations); the zero against non-zero components give a candidate split, evaluated on
$\lvert R\rvert$. The papers do not give the details of this step, so three choices are ours:
the residual matrix is $M_k=M-\sum_{m<k}l_m\mathbf v_m\mathbf v_m^\top$ (deflation by the
ordinary eigenpairs, so that all $s$ share one matrix and are iterated together); the patterns
of *all* iterations are evaluated, not only the last (they cost one matrix product each); and
the best candidate is then improved by moving one item at a time to the other set while that
lowers the between-set mean. All three only add candidates, so the result stays an upper bound
of $\beta$. On 270 matrices from the two simulation designs of Bauer (2026, §3.3) with 8, 10
and 13 items the last-iteration patterns alone reached the minimum in 91.9%, with the
intermediate patterns 95.6%, with the single-item moves 98.1%; blox reached it in 96.3%.
(6) *What the heuristic guarantees*: Theorem 2.2 of Bauer (2026) gives a condition on the
correlations between the two sets of the worst split under which a sparse eigenvector mirrors
that split. It cannot be checked without knowing the worst split, so the function does not
report it: the docstring says that the HC-SVD value is an upper bound of $\beta$ in general.
`n_splits` counts the candidates evaluated (repeats of the same split included). (7) The result
also carries the two means (`between_correlation`, `mean_correlation`). **Left out**: the full
hierarchy of splits and its dendrogram (blox `hcsvd()`, `hc.beta()` without `splits`), other
linkages, $\beta$ on the covariance matrix, and the same search for $\lambda_4$ (it does not
carry over: Bauer, 2026, §2.5). **Validation (V64)**: see §10.

**`reliability_standard_errors()`** (`ReliabilitySEResult`; added at the owner's request,
2026-12-31): analytic standard errors and Wald intervals after van der Ark (2025) for
$\lambda_1$, $\lambda_2$, $\alpha=\lambda_3$ and the Spearman–Brown coefficient of one split, and
for each item the item–rest correlation and alpha without the item. *Sampling model*: the
frequencies $\mathbf n$ of the observed response patterns are multinomial and nothing else is
assumed. For $\hat\theta=g(\mathbf n)$ with Jacobian $G$ the delta method gives
$\widehat{\operatorname{Var}}(\hat\theta)=G\bigl(D(\mathbf n)-\mathbf n\mathbf n^\top/N\bigr)G^\top$
(eq. 11). *Per-respondent form*: the derivative of the unbiased covariance $C_{ij}$ with respect
to the frequency of a pattern is $d_{ij}=[(x_i-\bar x_i)(x_j-\bar x_j)-C_{ij}]/(N-1)$ (eqs. 15,
B9), so for a coefficient $g(C)$ with $\Gamma=\partial g/\partial C$ and centred scores
$\mathbf z_n$,

$$\widehat{\mathrm{SE}}(\hat\theta)=\sqrt{\sum_ne_n^2-\frac1N\Bigl(\sum_ne_n\Bigr)^2},\qquad
e_n=\sum_{i,j}\Gamma_{ij}d_{ij,n}=\frac{\mathbf z_n^\top\Gamma\,\mathbf z_n-\operatorname{tr}(\Gamma C)}{N-1},$$

which is $\gamma^\top\hat V_{\operatorname{vec}(C)}\gamma$ with the $J^2\times J^2$ matrix of
appendix F, without forming it ($O(NJ^2)$ instead of $O(NJ^4)$). The four coefficients do not
change when $C$ is multiplied by a constant, so $\operatorname{tr}(\Gamma C)=0$ and the second
term vanishes (eq. 12); the code keeps it, as it costs nothing. With $t=\operatorname{tr}C$,
$\sigma_X^2=\mathbf 1^\top C\mathbf 1$, $C^*$ the matrix $C$ with a zero diagonal and
$q=\sqrt{\tfrac{k}{k-1}\sum_{i\ne j}c_{ij}^2}$,

$$\Gamma_{\lambda_1}=\frac{t}{\sigma_X^4}\mathbf 1\mathbf 1^\top-\frac{1}{\sigma_X^2}I,\qquad
\Gamma_{\alpha}=\frac{k}{k-1}\Gamma_{\lambda_1},\qquad
\Gamma_{\lambda_2}=\Gamma_{\lambda_1}+\frac{k}{k-1}\frac{C^*}{q\,\sigma_X^2}-\frac{q}{\sigma_X^4}\mathbf 1\mathbf 1^\top,$$

and for two scores $A$, $B$ with correlation $r$ (the halves, or an item and its rest score)

$$e_n^{(r)}=\frac{1}{N-1}\Bigl(\frac{a_nb_n}{S_AS_B}-\frac{r\,a_n^2}{2S_A^2}-\frac{r\,b_n^2}{2S_B^2}\Bigr),
\qquad e_n^{(\rho_{SB})}=\frac{2}{(1+r)^2}e_n^{(r)}.$$

$\Gamma_{\lambda_2}$ is eq. H16 ($W_1=\tfrac{k}{k-1}/(q\sigma_X^2)$, $W_2=1/\sigma_X^2$,
$W_3=-\lambda_2/\sigma_X^2$); $e_n^{(r)}$ is eq. 23 with $K/C_{XY}$ written as $1/(S_XS_Y)$, and
the factor $2/(1+r)^2$ is $\rho/K-\rho/(1+K)$ of eq. 24. **Decisions**: (1) *A new function*, so
that no existing result changes: `table` has one row per coefficient (`lambda1`, `lambda2`,
`alpha`, `spearman_brown`) and the columns `estimate`, `se`, `lower`, `upper`; `item_rest` and
`alpha_if_deleted` have one row per item and the same columns. The estimates are those of
`guttman_lambda()`, `coefficient_alpha()`, `split_half()` and `item_analysis()` on complete data
(tested to $10^{-12}$); `first_half` means what it means in `split_half()`. (2) *Feldt's interval
stays* in `coefficient_alpha()`. It assumes the ANOVA model behind alpha with normal scores; this
one assumes neither. In van der Ark's simulations (Table 7) the Wald interval was close to the
nominal 95% from $N=500$ while Feldt's covered 96–97%. Both are reported by their own function,
and the docstrings and the guide say how they differ. (3) *Complete rows only*: the derivation is
for the frequencies of complete response patterns, so `missing` accepts only `"listwise"` (the
default here, while the other functions default to `"pairwise"`) and `"pairwise"` raises;
applying the formulas to pairwise-complete covariances would have no justification. `n_obs` is
the number of complete rows. (4) *Boundary of the parameter space*, the same rule everywhere: a
standard error that is 0 or not defined is reported as such (0 or NaN, with the interval
collapsed or NaN) with one `FlexpycttWarning` that names the coefficients; an input for which a
coefficient itself is not defined (an item, a half or the total without variance) raises
`SpecificationError`, as in the other functions. The SE is 0 when the estimate cannot vary under
the estimated distribution (halves that correlate 1: "by definition" in the paper); values below
$10^{-10}$ are set to 0. It is NaN where the coefficient is not differentiable: $r_{AB}=-1$
(there $\rho_{SB}$ is NaN too, where `split_half()` can return a huge number produced by
rounding), $\lambda_2$ when every covariance between items is 0 (the square root at 0), and a
rest score without variance. (5) *A covariance of 0 needs no special case*: the paper replaces
$C_{XY}$ by $C_{XY}+\varepsilon$ in eq. 23; the form above is the limit of that device (tested
with $\varepsilon=10^{-9}$). (6) *The Jacobian of $\lambda_1$ printed in appendix G is not used.*
Eqs. G4–G9 and eq. 25 give $[\sum_jS_j^2\,\mathbf 1^\top-(\sum_jS_j^2)^2/S_X^2\,\mathbf e^\top]$;
following the paper's own chain rule (eqs. 4–5) through gives
$[\sum_jS_j^2/S_X^4\,\mathbf 1^\top-1/S_X^2\,\mathbf e^\top]$, which is $\Gamma_{\lambda_1}$ above
(eq. G4 multiplies by $A_1\mathbf g_0$ where eq. 4 divides). The printed form is not invariant to
the scale of the items and gives, for example, 8.84 instead of 0.0187 on the first V65 data set;
the author's own R function `seLambda1()`, the numerical two-step procedure and lavaan all
give $\Gamma_{\lambda_1}$ (§10), so this is a misprint in the article. Eq. 26 prints
$K_3^2$ for $W_3^2$. (7) *The result is the asymptotically distribution-free (ADF) standard
error*: with $\Gamma$ evaluated at $C$, $\sum_ne_n^2=\boldsymbol\delta^\top\hat\Gamma_{\mathrm{ADF}}
\boldsymbol\delta/N$ exactly, where $\hat\Gamma_{\mathrm{ADF}}$ is Browne's fourth-moment matrix
with divisor $N$, so for alpha it is the estimator of Maydeu-Olivares, Coffman & Hartmann (2007),
with no $N/(N-1)$ factor between the two. (8) *The Wald interval is not cut off at 1* (or at any
other bound): cutting would hide its width, and the bound of a coefficient given the data format
is not known. The docstring says that coverage falls short near the boundary and in small
samples. (9) *Scores need not be integers*; with scores that are nearly all distinct the formula
is still the ADF one, and it costs the same. **Left out**: the standard errors of means,
variances, standard deviations, covariances and correlations between items (in the paper, but
not reliability coefficients), of the item–total correlation and of $\lambda_1$, $\lambda_2$ and
the split-half coefficient with an item deleted; the covariance matrix between coefficients;
the Flanagan–Rulon coefficient of a split (not in the paper); $\lambda_4$, $\lambda_5$,
$\lambda_6$ and Revelle's $\beta$ (they take a maximum or minimum over the data, so the
regularity conditions of the delta method fail: the paper leaves them out, and so do we);
intervals on a transformed scale and bootstrap intervals. **Validation (V65)**: see §10; the
standard errors agree with the author's code on the Open Science Framework to $10^{-11}$
relative.

**`bayesian_reliability()`** (`BayesianReliabilityResult`, `BayesianReliabilityPrior`; added at
the owner's request, 2026-12-31): posterior distributions of $\alpha$, $\lambda_2$, $\lambda_6$
and $\omega$ after Pfadt, van den Bergh, Sijtsma, Moshagen & Wagenmakers (2022, *Multivariate
Behavioral Research, 57*(4), 620–641). The item scores are taken to be multivariate normal.
*Coefficients of the covariance matrix* ($\alpha$, $\lambda_2$, $\lambda_6$; Padilla & Zhang,
2011): with the normal-inverse-Wishart prior
$(\boldsymbol\mu,\Sigma)\sim NW^{-1}(\boldsymbol\mu_0,\kappa_0,\Psi,\nu_0)$ the covariance matrix
has the posterior (eq. 9)

$$\Sigma\mid X\sim W^{-1}(\Psi_n,\nu_n),\qquad
\Psi_n=\Psi+S+\frac{\kappa_0n}{\kappa_0+n}(\bar{\mathbf x}-\boldsymbol\mu_0)(\bar{\mathbf x}-\boldsymbol\mu_0)^\top,
\qquad\nu_n=\nu_0+n,$$

with $S=\sum_i(\mathbf x_i-\bar{\mathbf x})(\mathbf x_i-\bar{\mathbf x})^\top$. Each draw of
$\Sigma$ gives one draw of every coefficient, by the formulas of `guttman_lambda()`. The draws
are independent. *Sampling*: with $\Psi_n=LL^\top$ and $A$ the lower-triangular Bartlett factor
($A_{ii}^2\sim\chi^2_{\nu_n-i+1}$, $A_{ij}\sim N(0,1)$ below the diagonal),
$\Sigma=(LA^{-\top})(LA^{-\top})^\top$, for all draws at once; $\Sigma^{-1}=(A^\top L^{-1})^\top
(A^\top L^{-1})$ gives $\lambda_6$ without another inversion. *$\omega$*: the one-factor model
$x_{ij}=\lambda_jf_i+\varepsilon_{ij}$ for the scores centred at the item means,
$f_i\sim N(0,\phi)$, $\varepsilon_{ij}\sim N(0,\psi_j)$, with the conjugate priors of Lee (2007)
$\phi\sim W^{-1}(R_0,p_0)$, $\psi_j^{-1}\sim\Gamma(\alpha_0,\beta_0)$ (shape, rate) and
$\lambda_j\mid\psi_j\sim N(\lambda_0,\psi_jh_0)$, and
$\omega=(\sum_j\lambda_j)^2/\bigl((\sum_j\lambda_j)^2+\sum_j\psi_j\bigr)$ for each draw (eq. 6).
One sweep of the sampler, in the order of eqs. 10–13:

$$\begin{aligned}
f_i&\sim N\Bigl(v\sum_j\lambda_jx_{ij}/\psi_j,\;v\Bigr),\quad v=\Bigl(\phi^{-1}+\sum_j\lambda_j^2/\psi_j\Bigr)^{-1},
\qquad \mathbf f\leftarrow\mathbf f/\operatorname{sd}(\mathbf f),\\
\phi&\sim W^{-1}(\mathbf f^\top\mathbf f+R_0,\;n+p_0),\\
\psi_j^{-1}&\sim\Gamma\bigl(n/2+\alpha_0,\;\beta_j\bigr),\quad
\beta_j=\beta_0+\tfrac12\bigl(\mathbf x_j^\top\mathbf x_j-m_j^2/a+\lambda_0^2/h_0\bigr),\quad
a=(h_0^{-1}+\mathbf f^\top\mathbf f)^{-1},\quad m_j=a(\lambda_0/h_0+\mathbf f^\top\mathbf x_j),\\
\lambda_j&\sim N\bigl(m_j\sqrt\phi,\;\psi_ja\bigr).
\end{aligned}$$

A one-dimensional $W^{-1}(s,d)$ is an inverse gamma distribution with shape $d/2$ and scale
$s/2$. The chains start at draws from the priors and run in parallel as one array.
**Decisions**: (1) *One function for the four coefficients*, in `reliability.py`:
`bayesian_reliability(data, *, coefficients=("alpha", "lambda2", "omega"), n_draws=1000,
n_chains=4, n_burn_in=200, thin=1, credible_level=0.95, interval="hpd", missing="listwise",
prior=None, rng=None)`. `table` has one row per coefficient with `mean`, `median`, `sd`, `lower`,
`upper`; `diagnostics` has `rhat`, `ess`, `mcse`; `draws` has one column per coefficient and the
rows indexed by (`chain`, `draw`); `prior`, `posterior_scale` ($\Psi_n$) and `posterior_df`
($\nu_n$) show what was used; `probability(coefficient, lower=, upper=)` is the posterior
probability of an interval (the paper's "how likely is it that $\lambda_2>.80$?"). No existing
function changes. (2) *Defaults of the priors are the paper's*: $\boldsymbol\mu_0=\mathbf 0$,
$\kappa_0=10^{-10}$, $\nu_0=k$, $R_0=k$, $p_0=k+2$, $\alpha_0=2$, $\beta_0=1$, $\lambda_0=0$,
$h_0=1$, and for the scale matrix the paper's $\Psi=(\kappa_0^{-1}\Psi_0)^{-1}$ with
$\Psi_0=I_k$, which is $10^{-10}I_k$: the posterior scale is in effect $S$. They are the fields
of `BayesianReliabilityPrior`, and `covariance_scale` is $\Psi$ itself (a number $c$ means
$cI_k$), so that a prior scale of $I_k$, the other possible reading of "$\Psi_0=I_k$", is
`covariance_scale=1.0`. The two readings differ by about $1/(n\,\bar s^2)$ in relative terms;
Bayesrel settles it: its `k0` is "the scalar multiplier for the diagonal of the scaling
matrix", default $10^{-10}$, and its output agrees with $10^{-10}I_k$ and not with $I_k$ at
$n=30$ (§10); so $\Psi_0=I_k$ is the matrix that $\kappa_0$ multiplies, as the formula says. The priors are on the
scale of the item scores: $\Psi$, $R_0$, $\beta_0$ and $h_0$ are not invariant to rescaling the
items, so with the defaults $\omega$ changes slightly when the items are multiplied by a
constant, while $\alpha$, $\lambda_2$ and $\lambda_6$ change only through $10^{-10}I_k$. (3)
*Point estimate and interval*: the posterior mean (Bayesrel "in the latest version", appendix
B), with the median and the standard deviation next to it; the interval is the highest posterior
density interval by default, as in the paper, or the equal-tailed one
(`interval="equal_tailed"`, quantiles of type 7). The HPD interval of $N$ draws is the shortest
$[x_{(i)},x_{(i+g)}]$ with $g$ the integer nearest to $cN$ for level $c$ (a half goes to the
even integer, as in coda's `HPDinterval()`; the first interval when several are equally short); it assumes one mode. (4) *Number of draws*: the paper's simulation used
1,000 iterations with a burn-in of 50 and does not state the number of chains or thinning; its
example output implies 2,700 draws. Bayesrel 0.8.0 defaults to 3 chains of 1,000 iterations with
a burn-in of 50 and no thinning (2,850 draws), and applies them to the draws of the covariance
matrix as well. The defaults here are 4 chains of 1,000 kept draws after a
burn-in of 200, no thinning: `n_draws` counts kept draws per chain, not iterations. Four chains
make $\hat R$ meaningful, and 4,000 draws put the Monte Carlo standard error of a posterior
mean near 2% of the posterior standard deviation; an HPD limit is less stable than a mean (the
third decimal moves between runs). The draws of the covariance matrix are independent, so
burn-in and thinning apply to $\omega$ only; those draws are laid out in the same chains.
(5) *Random numbers*: `rng` is a `numpy.random.Generator` or a seed; two child generators are
spawned from it, one for the covariance matrix and one for the factor model, so the draws of
$\alpha$ do not depend on whether $\omega$ was asked for, and the same seed gives the same draws.
(6) *The sampler for $\omega$ is the paper's, including its identification step.* Dividing the
factor scores by their standard deviation in every sweep and multiplying the mean of the
loadings by $\sqrt\phi$ is not a draw from a full conditional distribution, so the chain is not
an exact Gibbs sampler of the model with free $\phi$; it is the published algorithm and the one
whose output the paper reports. $\phi$ is drawn given the standardized scores and stays near 1
(mean $(n-1+R_0)/(n+p_0-2)$). The order of the four steps is not fixed by the paper ("any of
the other conditional distributions"); the order of the equations is used. $\psi_j$ and
$\lambda_j$ are drawn for all items at once, which is the same as item by item because they are
conditionally independent given $\mathbf f$. $(\sum_j\lambda_j)^2$ makes $\omega$ indifferent to
the sign of the factor, so chains in the two sign modes give the same draws. (7) *This $\omega$
is not `coefficient_omega()`*: that one fits one factor to the correlation matrix by unweighted
least squares and is the reliability of the sum of the standardized items; this one is for the
sum of the items as scored and uses no reversal of negatively loading items. The two are close
when the items have similar variances. (8) *Complete rows only*: the conjugate posterior and
the sampler are for complete data, so `missing` accepts only `"listwise"` and `"pairwise"`
raises, as in `reliability_standard_errors()`; imputing the missing scores inside the sampler,
which is what Bayesrel does by default (`missing="pairwise"`), is left out. Also left out: the
greatest lower bound and $\lambda_4$, which Bayesrel offers. *$\lambda_6$ is that of the
covariance matrix of each draw*, the same quantity as `guttman_lambda()`; Bayesrel computes
its $\lambda_6$ from the correlation matrix of each draw, a different number when the item
variances differ (§10). (9) *When it cannot run*: $\Psi_n$ must be positive definite, which with the
default prior needs more complete rows than items and no linearly dependent items; otherwise
`SpecificationError` (a proper `covariance_scale` lifts the requirement). $\omega$ needs three
items. (10) *Diagnostics*: split-$\hat R$ and the effective sample size of Gelman et al. (2013,
§11.4–11.5): each chain is cut in halves, $\widehat{\operatorname{var}}^+=\tfrac{n-1}{n}W+
\tfrac1nB$, $\hat R=\sqrt{\widehat{\operatorname{var}}^+/W}$, $\hat\rho_t=1-V_t/(2\,
\widehat{\operatorname{var}}^+)$ from the variogram $V_t$, summed up to the first odd $T$ with
$\hat\rho_{T+1}+\hat\rho_{T+2}<0$, $n_{\mathrm{eff}}=mn/(1+2\sum_{t\le T}\hat\rho_t)$;
`mcse` is the posterior standard deviation over $\sqrt{n_{\mathrm{eff}}}$. A `ConvergenceWarning`
is raised when $\hat R>1.1$ (the rule of the same source). (11) *The model is normal.* Item
scores with few categories are not; the paper treats them as continuous (its example has four
categories) and names this as a limitation. The interval is a statement about the parameters of
the normal model, not a distribution-free one like the Wald interval of
`reliability_standard_errors()`. **Left out**: the greatest lower bound (it needs a
semidefinite programme for every draw, which NumPy and SciPy do not provide, and the paper
recommends against it: its intervals covered the population value in none of the runs with 20
items); $\lambda_4$ (a maximum over the splits for every draw: tens of thousands of splits times
thousands of draws with 20 items; the paper dismissed it for its bias and cost); the other
$\lambda$s and Revelle's $\beta$; the coefficients with an item deleted; the posterior
predictive check of the one-factor model and the draws of the loadings and residual variances;
the prior distribution of the coefficients; frequentist bootstrap intervals; $\omega$ from
categorical models. **Validation (V66)**: see §10.

**`ten_berge_mu()`, $\lambda_5'$ and `greatest_lower_bound()`** (`TenBergeMuResult`,
`GuttmanResult.lambda5_prime`, `GreatestLowerBoundResult`; added at the owner's request,
2026-12-31; they were in the "left out" list above until then). All three work from the item
covariance matrix $C$ of `guttman_lambda()`.

*ten Berge & Zegers' (1978) series.* With $J$ items and $p_h=\sum_{i\ne j}c_{ij}^{2^h}$,

$$\mu_r=\frac{1}{\sigma_X^2}\Bigl(p_0+\bigl(p_1+\bigl(p_2+\dots+\bigl(p_{r-1}+
\bigl(\tfrac{J}{J-1}p_r\bigr)^{1/2}\bigr)^{1/2}\dots\bigr)^{1/2}\bigr)^{1/2}\Bigr),\qquad r=0,1,2,\dots,$$

so $\mu_0=\tfrac{J}{J-1}p_0/\sigma_X^2=\alpha$, $\mu_1=\lambda_2$ and
$\mu_0\le\mu_1\le\mu_2\le\dots$, each a lower bound to the reliability. The exponent is $2^h$
(1, 2, 4, 8, …), not $2h$: every step applies $t_it_j\ge c_{ij}^2$ to the squares of the
previous step ($t_j$ the true variance of item $j$), which is how the bound is derived, and
psych's `tenberge()` agrees with $2^h$ and not with $2h$ at $\mu_3$ (§10). **Decisions**:
(1) *A new function*, `ten_berge_mu(data, *, max_order=3, missing="pairwise")`, returning
`TenBergeMuResult` with `mu` (a Series indexed `mu0` … `mu<max_order>`), `n_items` and `n_obs`;
`max_order=3` is what psych reports, and the series hardly moves after $\mu_2$. (2) *No
overflow for a large order*: with $m=\max_{i\ne j}\lvert c_{ij}\rvert$ and
$q_h=\sum_{i\ne j}(c_{ij}/m)^{2^h}$, $s_r=(\tfrac{J}{J-1}q_r)^{1/2}$ and
$s_h=(q_h+s_{h+1})^{1/2}$ give $\mu_r=(p_0+m\,s_1)/\sigma_X^2$, the same number without powers
of $c_{ij}$ beyond the range of a float. When every covariance is 0, $\mu_r=0$. (3) The missing
rule and the checks are those of `guttman_lambda()`; `mu0` and `mu1` equal its `lambda3` and
`lambda2` (tested to $10^{-12}$).

*$\lambda_5'$.* Guttman's $\lambda_5=\lambda_1+2\sqrt{\bar C_2}/\sigma_X^2$ with
$\bar C_2=\max_j\sum_{i\ne j}c_{ij}^2$ is better than $\lambda_2$ when one item has large
covariances with the others and those have small ones among themselves, and falls below
$\lambda_2$ otherwise. psych's `guttman()` reports next to it

$$\lambda_5'=\lambda_1+\frac{J}{J-1}\,\frac{2\sqrt{\bar C_2}}{\sigma_X^2}$$

(`lambda.5p`; its help page: "a better estimate would be analogous to the correction used in
$\lambda_3$", with a formula that is garbled there; the form above is what the function
returns, established from its output, §10). We found no source other than psych's
documentation (Revelle); it is not in Guttman (1945). **It is not a lower bound to
reliability**: Guttman's proof gives $\sum_jt_j\ge2\sqrt{\bar C_2}$ and nothing licenses the
factor $J/(J-1)$. For $J$ parallel items with reliability 1 ($c_{ij}=c$ for all $i,j$) it is
$(J-1)/J+2/(J\sqrt{J-1})$: 1.5 for two items, 1.138 for three, 1.039 for four, 1 for five. It
can exceed the greatest lower bound in real data too (§10). **Decisions**: (1) it is the field
`lambda5_prime` of `GuttmanResult`, added at the end with a default (NaN), so that code that
builds or unpacks a `GuttmanResult` positionally keeps working; `guttman_lambda()` fills it.
It belongs with $\lambda_5$, from whose ingredients it is made, and a function of its own for
one number would be out of proportion. (2) The property `lambdas` keeps its six entries: it is
"Guttman's six bounds", and $\lambda_5'$ is neither Guttman's nor a bound. (3) The docstring
and the reference say that it is psych's coefficient and not a lower bound, with the example
above. The owner decided to keep it (2026-12-31).

*The greatest lower bound.* The reliability of the total is $1-\sum_j\theta_j/\sigma_X^2$ for
the unknown error variances $\theta_j$. Classical test theory says only that the errors are
uncorrelated, so $C-\operatorname{diag}(\boldsymbol\theta)$, the covariance matrix of the true
scores, is positive semidefinite, and that $\theta_j\ge0$. The smallest reliability compatible
with $C$ is therefore (Jackson & Agunwamba, 1977; Woodhouse & Jackson, 1977; Bentler &
Woodward, 1980; ten Berge, Snijders & Zegers, 1981)

$$\mathrm{glb}=1-\frac{1}{\sigma_X^2}\max_{\mathbf u}\Bigl\{\sum_ju_j:\ C-\operatorname{diag}(\mathbf u)\succeq0,\ \mathbf u\ge\mathbf 0\Bigr\},$$

constrained minimum-trace factor analysis; $u_j\le c_{jj}$ follows from the first constraint.
Every other lower bound that uses only $C$ ($\lambda_1$–$\lambda_6$, $\mu_r$) is at most the
glb. It is a semidefinite programme, and NumPy and SciPy have no solver for one.
**Algorithm** (ours, from the theory of barrier methods; Nesterov & Nemirovskii, 1994; Boyd &
Vandenberghe, 2004, ch. 11): with $d_j=\sqrt{c_{jj}}$, $R=D^{-1}CD^{-1}$, $u_j=c_{jj}w_j$ and
$a_j=c_{jj}$ the problem is $\max\mathbf a^\top\mathbf w$ subject to
$M(\mathbf w)=R-\operatorname{diag}(\mathbf w)\succeq0$, $\mathbf w\ge0$, and for $\mu>0$ the
function

$$f_\mu(\mathbf w)=\mathbf a^\top\mathbf w+\mu\log\det M(\mathbf w)+\mu\sum_j\log w_j$$

is concave on the interior, with gradient $g_j=a_j-\mu(M^{-1})_{jj}+\mu/w_j$ and Hessian
$-H$, $H=\mu\,(M^{-1}\circ M^{-1})+\mu\operatorname{diag}(w_j^{-2})$ ($\circ$ the element-wise
product). From $\mathbf w=\tfrac12\lambda_{\min}(R)\mathbf 1$ and $\mu=\max_ja_j$, Newton steps
$\Delta=H^{-1}\mathbf g$ are taken with step length $t$ halved from 1 (or from the largest
value that keeps $\mathbf w>0$) until $f_\mu$ has increased enough (Armijo, $10^{-4}$) and
$M$ has a Cholesky factor, but never below $1/(1+\delta)$, $\delta^2=\mathbf g^\top\Delta/\mu$
the Newton decrement, the step that is feasible and increases $f_\mu$ for a self-concordant
barrier; when $\delta^2<1/4$ the barrier parameter is multiplied by 0.2.
**Certificate.** The dual problem is $\min\langle R,Z\rangle$ over $Z\succeq0$ with
$z_{jj}\ge a_j$, and for any feasible $\mathbf w$ and $Z$,
$\langle R,Z\rangle-\mathbf a^\top\mathbf w=\langle M,Z\rangle+\sum_jw_j(z_{jj}-a_j)\ge0$. At
every iterate with $\delta<1$ a dual point is built from the Newton step,
$Z=\mu M^{-1}(M+\operatorname{diag}\Delta)M^{-1}$, formed as a Gram matrix so that it is
positive semidefinite whatever the rounding, and its diagonal is raised to $a_j$ where it is
below; this $Z$ is feasible by construction, so
$\mathrm{gap}=(\langle R,Z\rangle-\mathbf a^\top\mathbf w)/\sigma_X^2$, evaluated directly, is
a proven bound: the true glb lies in $[\mathrm{glb}-\mathrm{gap},\ \mathrm{glb}]$ for the
reported $\mathrm{glb}=1-\sum_ju_j/\sigma_X^2$. On the central path the gap is
$2J\mu/\sigma_X^2$. The iteration stops when the gap is at most `tol` (default
$10^{-10}$). The result carries `glb`, `unique_variances` ($\mathbf u$, a Series), `gap`,
`min_eigenvalue` (the smallest eigenvalue of $C-\operatorname{diag}(\mathbf u)$; the iterate is
interior, so it is positive up to rounding), `converged`, `n_iter`, `n_items`, `n_obs`. A
`ConvergenceWarning` is raised when `max_iter` (default 500 Newton steps; 40 to 130 are
needed) is reached or a step fails first; the result then still holds a feasible $\mathbf u$
and its gap. Strong duality holds because the dual has an interior point ($Z=2\operatorname{diag}
(\mathbf a)$), so the gap can be driven to 0.
**Decisions**: (1) *A new function*, `greatest_lower_bound(data, *, missing="listwise",
tol=1e-10, max_iter=500)`. (2) *Scaling by the standard deviations* changes nothing in
the problem and makes the iteration indifferent to the units of the items. (3) *Boundary
solutions are solutions*: $u_j\to0$ (an item whose variance is all true variance, a Heywood
case of minimum-trace factor analysis) and $u_j\to c_{jj}$ (an item uncorrelated with the
others) are reached as limits of interior points, to within the tolerance; no warning, because
in samples such solutions are the rule rather than the exception. (4) *Singular $C$*
(linearly dependent items, or no more respondents than items): if $C\mathbf x=\mathbf 0$ then
$\mathbf x^\top(C-\operatorname{diag}\mathbf u)\mathbf x=-\sum_ju_jx_j^2\ge0$ forces $u_j=0$ for
every $j$ with $x_j\ne0$. With $T$ the items in the support of the null space and $S$ the
others, the constraint with $\mathbf u_T=\mathbf 0$ is
$R_{SS}-R_{ST}R_{TT}^{+}R_{TS}-\operatorname{diag}(\mathbf w_S)\succeq0$ (generalized Schur
complement), a problem of the same form with a positive definite matrix, which is solved as
above. Eigenvalues of $R$ at or below $10^{-13}$ times the largest count as 0 and an item is in
the support when its diagonal entry of the projector on the null space exceeds $10^{-8}$; a
`NotPositiveDefiniteWarning` says that $C$ is singular. The threshold is at the level of
rounding on purpose: the solution is not continuous at a singular $C$ (if item 6 is item 1
plus noise of standard deviation $\varepsilon$, the sample covariances of that noise with the
other items shape the solution however small $\varepsilon$ is), so a nearly singular matrix is
solved as it stands. The barrier method reaches the tolerance down to a smallest eigenvalue of
about $10^{-9}$ times the largest; between that and $10^{-13}$ it may stop short and warn, and
for a matrix that is singular to rounding but not exactly, `min_eigenvalue` shows what the
exact treatment of the dependency costs (down to about $-10^{-8}$). With no more respondents than items
every $u_j$ is 0 and the glb is 1, the extreme case of its sampling bias. (5) *Missing data*:
`"listwise"` by default, unlike `guttman_lambda()`, because the problem is only defined for a
positive semidefinite $C$; `"pairwise"` is accepted and raises `SpecificationError` when the
pairwise-complete matrix has an eigenvalue below $-10^{-8}$ times the largest (of $R$). No
smoothing: it would change the answer silently. (6) *Negative covariances* need no special
case; the glb of two items with a negative covariance is 0. (7) *Sampling bias*: the sample
glb overestimates the population glb, the more so with many items and few respondents
(Shapiro & ten Berge, 2000; ten Berge & Sočan, 2004, who advise samples of the order of a
thousand unless the items are few); the docstring, the reference and the guide say so. No
bias correction is implemented (below). (8) `tests` reach the matrix-level solver through the
private `_glb_from_covariance()`; the public function takes data, like the rest of the module.
**Left out**: standard errors and intervals of $\mu_r$ for
$r\ge2$, $\lambda_5'$ and the glb; a bias-corrected glb (e.g. Li & Bentler, 2011, and the asymptotic
bias of Shapiro & ten Berge, 2000; none could be validated here); the glb inside `bayesian_reliability()`
(one programme per draw is now affordable, about 2 ms for 10 items, but Bayesrel was not
available to check it against); bounds on $\mathbf u$ other than $[0,c_{jj}]$ (psych's
`LoBounds`, `UpBounds`); weights for the items; the rank of $C-\operatorname{diag}(\mathbf u)$
and ten Berge & Sočan's test of unidimensionality; the glb from a covariance matrix given by
the caller. **Validation (V69)**: see §10.

**`schmid_leiman()` and `hierarchical_omega()`** (`SchmidLeimanResult`,
`HierarchicalOmegaResult`; V71), added on 2026-12-31 once `efa()` had rotations (§5).
**Schmid–Leiman** (Schmid & Leiman, 1957): from an oblique first-order solution with pattern
$F$ ($p\times k$) and factor correlations $\Phi$, a second-order model with one general factor,
$\Phi=\boldsymbol\gamma\boldsymbol\gamma^\top+\operatorname{diag}(1-\gamma_r^2)$, gives

$$\mathbf g=F\boldsymbol\gamma,\qquad F^{*}=F\operatorname{diag}\bigl(\sqrt{1-\gamma_r^2}\bigr),$$

the loadings on a general factor and on $k$ group factors that are all uncorrelated. When the
second-order model fits, $\mathbf g\mathbf g^\top+F^{*}F^{*\top}=F\Phi F^\top$.
**The coefficients** (McDonald, 1999; Zinbarg, Revelle, Yovel & Li, 2005; Revelle & Zinbarg,
2009), with $V_X=\mathbf s^\top R\,\mathbf s$ the variance of the unit-weighted total of the
standardized items, $s_j=\pm1$ (below) and $u_j^2=1-(F\Phi F^\top)_{jj}$:

$$\omega_h=\frac{(\sum_js_jg_j)^2}{V_X},\qquad \omega_t=1-\frac{\sum_ju_j^2}{V_X},\qquad
\mathrm{ECV}=\frac{\sum_jg_j^2}{\sum_jg_j^2+\sum_{j,r}f^{*2}_{jr}}.$$

Per group factor $r$, with $I_r$ the items whose largest absolute group loading is on $r$ and
$V_r=\mathbf s_{I_r}^\top R_{I_rI_r}\mathbf s_{I_r}$: `omega_general` $=(\sum_{I_r}s_jg_j)^2/V_r$,
`omega_group` $=(\sum_{I_r}s_jf^*_{jr})^2/V_r$ and `omega_total` their sum (Reise's
$\omega_{HS}$ and $\omega_S$; psych's `omega.group`). The subscale total counts the general
factor and the subscale's own group factor only, so it is slightly below
$1-\sum_{I_r}u_j^2/V_r$ when items load on other group factors.
**Decisions.** (1) *A new function*, `hierarchical_omega(data, *, n_factors=3,
rotation="oblimin", ...)`; `coefficient_omega()` and `OmegaResult` are unchanged. The
transformation is also public on its own, `schmid_leiman(loadings, factor_correlations)` in
`dimensionality.py`, for a solution obtained elsewhere. (2) *The matrix*: the item correlation
matrix, pairwise Pearson by default or polychoric (`correlation="polychoric"`), smoothed if
not positive definite, exactly as `coefficient_omega()` (§9); psych's default `covar = FALSE`.
The coefficients describe the total of the standardized items. (3) *The estimator and the
rotation*: ULS (minres) by default, or ML (`method`), with any oblique rotation of §5
(`"oblimin"`, `"geomin"`, `"promax"`; default quartimin without normalization, psych's
default). An orthogonal rotation is rejected: its $\Phi=I$ has no general factor. (4) *The
second-order factor* is the one-factor ULS solution of $\Phi$ from the kernel of `efa()`
(uniquenesses bounded at 0.005). The sign of the general factor is arbitrary: $\boldsymbol\gamma$
is signed so that the general loadings $F\boldsymbol\gamma$ sum to a non-negative number, which
does not depend on how the first-order factors happen to be reflected (psych can return the
opposite sign and then reverses every other item; the coefficients are the same). **Three group
factors** are just identified and the fit is exact when the solution is admissible. **Two
group factors**: the two loadings are not identified (only $\gamma_1\gamma_2=\phi_{12}$ is);
they are set equal in absolute value, $\gamma_1=\sqrt{|\phi_{12}|}$,
$\gamma_2=\operatorname{sign}(\phi_{12})\sqrt{|\phi_{12}|}$, which is psych's default `option =
"equal"`, and a `FlexpycttWarning` says that the general factor is not identified. psych's
`"first"` and `"second"` are not offered. **One factor** (`n_factors=1`): $\gamma=1$,
$\mathbf g$ is the one-factor solution, there are no group loadings, $\omega_t$ equals
`coefficient_omega().omega` and $\omega_h=(\sum_j|\lambda_j|)^2/V_X$ is the model-implied
counterpart (psych prints the same two numbers and says $\omega_h$ is not meaningful here).
(5) *Heywood cases at the second order*: when the uniqueness of a first-order factor in the
second-order model is at its bound 0.005 (with three factors, when
$\phi_{12}\phi_{13}/\phi_{23}$ is about 1 or more), a `HeywoodWarning` is given and
`heywood=True`. The loading comes from the eigenvector and is not capped, so $\gamma_r$ can be
1 or more; $1-\gamma_r^2$ is then taken as 0 and that factor keeps no group loadings, which is
what psych returns. The bounded solution is reported, not NaN: the coefficients remain defined,
and the flag says they rest on a boundary solution. At the bound psych and flexpyctt minimize
different functions (psych's minres leaves the diagonal residuals out, §5), so they agree to
about $10^{-3}$ only (V71). `converged` of each factor analysis is decided from the projected
gradient at the solution, not from the message of L-BFGS-B (§5, "Convergence").
(6) *Items with a negative general loading* are reversed, $s_j=\operatorname{sign}(g_j)$ ($+1$
for 0), as `coefficient_omega()` does and psych's default `flip = TRUE`: a `FlexpycttWarning`
names them, `reversed_items` lists them, and the tables keep the loadings of the items as
scored (psych prints the reversed loadings and marks the names with `-`). Reversing is exact
without a second analysis, because every criterion of §5 is unchanged when rows of the loading
matrix change sign. (7) *Communality and uniqueness* in the tables are those of the
first-order solution, $h_j^2=(F\Phi F^\top)_{jj}$, as in psych's `schmid()$sl`; with four or
more group factors the second-order model does not fit exactly and
$g_j^2+\sum_rf^{*2}_{jr}\ne h_j^2$ (by 0.008 at most in V71). $\omega_t$ uses the first-order
$u_j^2$, ECV the Schmid–Leiman loadings. (8) *Random starts*: `n_starts` and `rng` go to the
rotation; the default is the deterministic identity start. `psych::omega()` uses
`fa()`'s 20 random starts, so the script fixes `n.rotations = 1` or passes the rotated
solution. (9) `hierarchical_omega()` is in `reliability.py`, although $\omega_h$ is not a
lower bound to reliability: it is the share of the total's variance due to the general factor.
**Left out**: psych's `option = "first"` / `"second"`; the covariance metric (`covar = TRUE`);
the asymptotic $\omega_h$ (`omega.lim`); a key given by the caller; confirmatory bifactor
estimation (`omegaSem()`), the direct Schmid–Leiman rotation (`omegaDirect()`); standard
errors and bootstrap intervals; $\omega_h$ in `bayesian_reliability()`.
**Validation (V71)**: see §10.
