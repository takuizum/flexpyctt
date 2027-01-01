"""Model-free dimensionality diagnostics (DESIGN.md §3-§7).

How many dimensions: :func:`parallel_analysis`, :func:`velicer_map`, :func:`empirical_kaiser`,
:func:`efa`, :func:`hull` and :func:`comparison_data`. Is essential unidimensionality tenable:
:func:`detect`, :func:`exploratory_detect` and :func:`dimtest`. Each returns a frozen result
object. None needs a fitted IRT model, and none imports JAX; functions that draw random numbers
take ``rng`` (a :class:`numpy.random.Generator` or an integer seed).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from flexpyctt import _comparison_data, _detect, _dimtest, _efa, _rotation
from flexpyctt._result import ResultMixin
from flexpyctt._validation import as_generator, renamed_arguments
from flexpyctt.correlation import (
    PolychoricResult,
    _coerce_ordinal,
    polychoric,
    smooth_correlation,
)
from flexpyctt.errors import (
    ConvergenceWarning,
    FlexpycttWarning,
    HeywoodWarning,
    NotPositiveDefiniteWarning,
    SpecificationError,
)

__all__ = [
    "ComparisonDataResult",
    "DetectResult",
    "DimtestResult",
    "EFAResult",
    "EmpiricalKaiserResult",
    "ExploratoryDetectResult",
    "HullResult",
    "MAPResult",
    "ParallelAnalysisResult",
    "RotationResult",
    "SchmidLeimanResult",
    "comparison_data",
    "detect",
    "dimtest",
    "efa",
    "empirical_kaiser",
    "exploratory_detect",
    "factor_rotation",
    "hull",
    "parallel_analysis",
    "schmid_leiman",
    "velicer_map",
]

EigenType = Literal["pca", "smc"]
"""Eigenvalues compared in :func:`parallel_analysis`: of the full or the reduced matrix."""
ReferenceKind = Literal["permutation", "normal"]
"""Reference data of :func:`parallel_analysis`."""
CorrelationKind = Literal["polychoric", "pearson"]
"""Correlations of :func:`parallel_analysis`."""

_EIGEN_TYPES: tuple[str, ...] = ("pca", "smc")
_REFERENCES: tuple[str, ...] = ("permutation", "normal")
_CORRELATIONS: tuple[str, ...] = ("polychoric", "pearson")


# ----------------------------------------------------------------------------- helpers
def _as_correlation(
    correlation: pd.DataFrame | np.ndarray | PolychoricResult,
) -> tuple[list[str], np.ndarray]:
    """Return item names and a validated symmetric unit-diagonal ``(p, p)`` matrix."""
    if isinstance(correlation, PolychoricResult):
        frame = correlation.correlation
        names, mat = [str(c) for c in frame.columns], frame.to_numpy(dtype=np.float64)
    elif isinstance(correlation, pd.DataFrame):
        names = [str(c) for c in correlation.columns]
        mat = correlation.to_numpy(dtype=np.float64)
    else:
        mat = np.asarray(correlation, dtype=np.float64)
        names = [f"item{j + 1}" for j in range(mat.shape[-1])] if mat.ndim == 2 else []
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 3:
        raise SpecificationError(
            f"correlation must be a square matrix with at least 3 variables, got shape {mat.shape}."
        )
    if not np.isfinite(mat).all():
        raise SpecificationError("correlation must be finite.")
    if not np.allclose(mat, mat.T, rtol=0.0, atol=1e-10):
        raise SpecificationError("correlation must be symmetric.")
    if not np.allclose(np.diag(mat), 1.0, rtol=0.0, atol=1e-10):
        raise SpecificationError("correlation must have a unit diagonal.")
    return names, (mat + mat.T) / 2.0


def _descending_eigenvalues(mat: np.ndarray) -> np.ndarray:
    return np.linalg.eigvalsh(mat)[::-1].copy()


def _reduced(mat: np.ndarray) -> np.ndarray:
    r"""Reduced correlation matrix :math:`R-\operatorname{diag}(1-h_j)` with SMC communalities.

    :math:`h_j=1-1/(R^{-1})_{jj}` (squared multiple correlations; Humphreys & Ilgen, 1969).
    """
    smc = 1.0 - 1.0 / np.diag(np.linalg.inv(mat))
    out = mat.copy()
    np.fill_diagonal(out, smc)
    return out


def _eigenvalues(mat: np.ndarray, eigen_type: str) -> np.ndarray:
    return _descending_eigenvalues(mat if eigen_type == "pca" else _reduced(mat))


def _count_leading(observed: np.ndarray, reference: np.ndarray) -> int:
    """Count the leading ``observed`` values strictly above ``reference`` (up to the first miss)."""
    above = observed > reference
    return int(np.argmin(above)) if not above.all() else int(above.size)


# ----------------------------------------------------------------------------- EKC
@dataclass(frozen=True)
class EmpiricalKaiserResult(ResultMixin):
    """Result of :func:`empirical_kaiser`.

    Attributes
    ----------
    n_factors : int
        Number of leading eigenvalues above their reference values.
    eigenvalues : numpy.ndarray
        Eigenvalues of the correlation matrix, descending.
    reference : numpy.ndarray
        EKC reference eigenvalues :math:`l_j`.
    n_obs : int
        Sample size used.
    n_items : int or None
        Number of items (variables of the correlation matrix).
    """

    n_factors: int
    eigenvalues: np.ndarray
    reference: np.ndarray
    n_obs: int
    n_items: int | None = None


def _default_n_obs(correlation: object, n_obs: int | None) -> int:
    if n_obs is not None:
        if not (isinstance(n_obs, (int, np.integer)) and n_obs >= 1):
            raise SpecificationError(f"n_obs must be a positive integer, got {n_obs!r}.")
        return int(n_obs)
    if isinstance(correlation, PolychoricResult):
        counts = correlation.n_obs.to_numpy()
        return int(counts[np.triu_indices_from(counts, k=1)].min())
    raise SpecificationError("n_obs is required unless correlation is a PolychoricResult.")


def empirical_kaiser(
    correlation: pd.DataFrame | np.ndarray | PolychoricResult,
    *,
    n_obs: int | None = None,
) -> EmpiricalKaiserResult:
    r"""Empirical Kaiser criterion (Braeken & van Assen, 2017).

    The :math:`j`-th eigenvalue :math:`\lambda_j` of the :math:`p\times p` correlation matrix is
    compared with

    .. math::
        l_j=\max\Big\{\Big(1+\sqrt{p/n}\Big)^2\,
        \frac{p-\sum_{i<j}\lambda_i}{p-j+1},\;1\Big\},

    the Marčenko–Pastur upper edge for the variance left after the first :math:`j-1`
    eigenvalues, bounded below by Kaiser's 1. The number of factors is the number of leading
    eigenvalues with :math:`\lambda_j>l_j`.

    Parameters
    ----------
    correlation : pandas.DataFrame, numpy.ndarray or PolychoricResult
        Correlation matrix (at least 3 variables).
    n_obs : int, optional
        Sample size :math:`n`. Required unless ``correlation`` is a :class:`PolychoricResult`,
        whose smallest pairwise number of observations is then used.

    Returns
    -------
    EmpiricalKaiserResult

    Raises
    ------
    SpecificationError
        ``correlation`` is not a finite symmetric matrix with a unit diagonal and at least
        three variables, or ``n_obs`` is missing for a plain matrix or not a positive integer.
    """
    _, mat = _as_correlation(correlation)
    n = _default_n_obs(correlation, n_obs)
    values = _descending_eigenvalues(mat)
    p = values.size
    factor = (1.0 + np.sqrt(p / n)) ** 2
    before = np.concatenate([[0.0], np.cumsum(values)[:-1]])
    reference = np.maximum(factor * (p - before) / (p - np.arange(p)), 1.0)
    return EmpiricalKaiserResult(
        n_factors=_count_leading(values, reference),
        eigenvalues=values,
        reference=reference,
        n_obs=n,
        n_items=int(p),
    )


# ----------------------------------------------------------------------------- MAP
@dataclass(frozen=True)
class MAPResult(ResultMixin):
    r"""Result of :func:`velicer_map`.

    Attributes
    ----------
    n_factors : int
        The number of components :math:`m` minimizing the average partial correlation.
    statistic : numpy.ndarray
        :math:`f_m` for :math:`m=0,\dots,p-1` (index = number of components partialled out);
        NaN from the first :math:`m` at which some partial variance is at most :math:`10^{-10}`
        (the partial correlations are then undefined; EFA.dimensions stops there too).
    power : int
        2 (Velicer, 1976) or 4 (Velicer, Eaton & Fava, 2000).
    n_items : int or None
        Number of items (variables of the correlation matrix).
    """

    n_factors: int
    statistic: np.ndarray
    power: int
    n_items: int | None = None


def velicer_map(
    correlation: pd.DataFrame | np.ndarray | PolychoricResult,
    *,
    power: Literal[2, 4] = 4,
) -> MAPResult:
    r"""Velicer's minimum average partial (MAP) test.

    With :math:`A_m` the loadings of the first :math:`m` principal components
    (:math:`A_m=V_m\Lambda_m^{1/2}`), the partial covariance is :math:`C_m=R-A_mA_m^\top` and
    the partial correlations :math:`R^*_m=D_m^{-1/2}C_mD_m^{-1/2}` (:math:`D_m=\operatorname{diag}
    C_m`). The statistic

    .. math::
        f_m=\frac{1}{p(p-1)}\sum_{i\ne j}\big(r^*_{m,ij}\big)^{q},\qquad m=0,\dots,p-1,

    (:math:`R^*_0=R`) is minimized over :math:`m`; :math:`q=2` is the original test (Velicer,
    1976), :math:`q=4` the revised one (Velicer, Eaton & Fava, 2000; O'Connor, 2000). psych's
    ``vss()`` reports :math:`q=2` for :math:`m\ge1` only. EFA.dimensions' ``MAP()`` agrees for
    :math:`q=2` but computes its "4th power" statistic as
    :math:`(\operatorname{tr}(R_m^{*4})-p)/(p(p-1))`, a matrix power, not the elementwise power.

    Parameters
    ----------
    correlation : pandas.DataFrame, numpy.ndarray or PolychoricResult
        Correlation matrix (at least 3 variables).
    power : {2, 4}, default 4
        Power :math:`q` of the partial correlations.

    Returns
    -------
    MAPResult

    Raises
    ------
    SpecificationError
        ``correlation`` is not a finite symmetric matrix with a unit diagonal and at least
        three variables, or ``power`` is neither 2 nor 4.
    """
    if power not in (2, 4):
        raise SpecificationError(f"power must be 2 or 4, got {power!r}.")
    _, mat = _as_correlation(correlation)
    p = mat.shape[0]
    values, vectors = np.linalg.eigh(mat)
    order = np.argsort(values)[::-1]
    loadings = vectors[:, order] * np.sqrt(np.clip(values[order], 0.0, None))
    off = ~np.eye(p, dtype=bool)
    stats = np.full(p, np.nan)
    for m in range(p):
        partial = mat - loadings[:, :m] @ loadings[:, :m].T
        if np.diag(partial).min() <= 1e-10:
            break  # a variable is fully explained; later partial correlations are undefined
        scale = 1.0 / np.sqrt(np.diag(partial))
        rstar = partial * scale[:, None] * scale[None, :]
        stats[m] = np.sum(rstar[off] ** power) / (p * (p - 1))
    return MAPResult(
        n_factors=int(np.nanargmin(stats)), statistic=stats, power=int(power), n_items=int(p)
    )


# ----------------------------------------------------------------------------- parallel analysis
@dataclass(frozen=True)
class ParallelAnalysisResult(ResultMixin):
    """Result of :func:`parallel_analysis`.

    Attributes
    ----------
    n_factors : int
        Number of leading observed eigenvalues above the reference.
    observed : numpy.ndarray
        Observed eigenvalues (descending) of the ``eigen_type`` matrix.
    reference : numpy.ndarray
        Per position, the ``quantile`` (or the mean when ``quantile=None``) of the reference
        eigenvalues.
    reference_mean : numpy.ndarray
        Per position, the mean of the reference eigenvalues.
    replications : numpy.ndarray
        ``(n_replications, p)`` reference eigenvalues (each row descending).
    correlation : pandas.DataFrame
        The observed correlation matrix.
    eigen_type, reference_kind, correlation_kind : str
        The settings used.
    quantile : float or None
        The quantile used (``None`` = mean).
    n_skipped : int
        Permutation replications whose correlations could not be estimated (see Notes of
        :func:`parallel_analysis`); they are excluded.
    n_items : int or None
        Number of items.
    n_obs : int or None
        Respondents (rows of the data).
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "n_factors",
        "correlation_kind",
        "eigen_type",
        "reference_kind",
        "quantile",
        "n_skipped",
        "n_items",
        "n_obs",
        "observed",
        "reference",
    )

    n_factors: int
    observed: np.ndarray
    reference: np.ndarray
    reference_mean: np.ndarray
    replications: np.ndarray
    correlation: pd.DataFrame
    eigen_type: str
    reference_kind: str
    correlation_kind: str
    quantile: float | None
    n_skipped: int
    n_items: int | None = None
    n_obs: int | None = None


def _pearson(values: np.ndarray) -> np.ndarray:
    """Pairwise-complete Pearson correlation of a float array with NaN."""
    frame = pd.DataFrame(values)
    mat = frame.corr(method="pearson", min_periods=2).to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(mat).all():
        raise SpecificationError(
            "A Pearson correlation is undefined (an item is constant among jointly observed "
            "respondents)."
        )
    np.fill_diagonal(mat, 1.0)
    return mat


def _observed_correlation(
    values: np.ndarray,
    names: list[str],
    correlation_kind: str,
    zero_cell_correction: float,
    *,
    quiet: bool = False,
) -> np.ndarray:
    """Smoothed polychoric or Pearson correlation; ``quiet`` silences flexpyctt warnings."""
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore", FlexpycttWarning)
        if correlation_kind == "polychoric":
            res = polychoric(
                pd.DataFrame(values, columns=names), zero_cell_correction=zero_cell_correction
            )
            return res.correlation.to_numpy()
        mat, smoothed = smooth_correlation(_pearson(values))
        if smoothed:
            warnings.warn(
                "The Pearson matrix was not positive definite and was smoothed.",
                NotPositiveDefiniteWarning,
                stacklevel=3,
            )
        return mat


def _permutations(rng: np.random.Generator, n_replications: int, p: int, n_obs: int) -> np.ndarray:
    """``(n_replications, p, n_obs)`` independent permutations of the rows, one per item."""
    base = np.broadcast_to(np.arange(n_obs), (n_replications, p, n_obs))
    out: np.ndarray = rng.permuted(base, axis=-1)
    return out


def _normal_reference(
    rng: np.random.Generator, n_obs: int, p: int, n_replications: int, eigen_type: str, chunk: int
) -> np.ndarray:
    """Eigenvalues of Pearson correlations of i.i.d. standard normal ``(n_obs, p)`` data."""
    out = []
    for start in range(0, n_replications, chunk):
        x = rng.standard_normal((min(chunk, n_replications - start), n_obs, p))
        x = x - x.mean(axis=1, keepdims=True)
        cov = np.swapaxes(x, 1, 2) @ x
        sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        corr = cov / sd[:, :, None] / sd[:, None, :]
        if eigen_type == "smc":
            smc = 1.0 - 1.0 / np.diagonal(np.linalg.inv(corr), axis1=1, axis2=2)
            index = np.arange(p)
            corr[:, index, index] = smc
        out.append(np.linalg.eigvalsh(corr)[:, ::-1])
    return np.concatenate(out, axis=0)


def parallel_analysis(
    data: pd.DataFrame | np.ndarray,
    *,
    rng: np.random.Generator | int,
    correlation: CorrelationKind = "polychoric",
    eigen_type: EigenType = "pca",
    reference: ReferenceKind = "permutation",
    n_replications: int = 100,
    quantile: float | None = 0.95,
    zero_cell_correction: float = 0.5,
) -> ParallelAnalysisResult:
    r"""Horn's (1965) parallel analysis.

    The eigenvalues :math:`\lambda_1\ge\dots\ge\lambda_p` of the observed correlation matrix
    (principal components, ``eigen_type="pca"``, or the reduced matrix with squared multiple
    correlations on the diagonal, ``"smc"``) are compared with those of reference data that share
    the sample size and the number of variables but have no common factors. The number of factors
    is the number of leading :math:`\lambda_j` above the reference's ``quantile`` at position
    :math:`j` (Glorfeld, 1995; the mean when ``quantile=None``, as in Horn, 1965).

    Two references are available:

    * ``"permutation"`` (default): every item's responses are permuted independently, which keeps
      each item's marginal distribution (and missingness) and removes the associations; the
      correlation (polychoric or Pearson, as for the data) is recomputed for each replication.
      For ordinal data this is the reference studied by Garrido, Abad & Ponsoda (2013).
    * ``"normal"``: Pearson correlations of i.i.d. standard normal data of the same size
      (Horn, 1965). With incomplete data the number of rows is used.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items, ordered category codes (or continuous scores for
        ``correlation="pearson"``); NaN is missing.
    rng : numpy.random.Generator or int
        Random number generator, or an integer seed, for the reference data.
    correlation : {"polychoric", "pearson"}, default "polychoric"
        Correlation of the data (and of permutation replications). Polychoric correlations use
        :func:`~flexpyctt.polychoric` with smoothing; Pearson correlations are pairwise complete
        and smoothed the same way when not positive definite.
    eigen_type : {"pca", "smc"}, default "pca"
        Eigenvalues of the correlation matrix, or of the reduced matrix (SMC communalities).
    reference : {"permutation", "normal"}, default "permutation"
        Reference data, see above.
    n_replications : int, default 100
        Number of reference data sets.
    quantile : float or None, default 0.95
        Quantile of the reference eigenvalues in (0, 1); ``None`` uses the mean.
    zero_cell_correction : float, default 0.5
        Passed to :func:`~flexpyctt.polychoric` for the data and every replication.

    Returns
    -------
    ParallelAnalysisResult

    Raises
    ------
    SpecificationError
        Invalid options or data (see :func:`~flexpyctt.polychoric`), fewer than 3 items.

    Warns
    -----
    FlexpycttWarning
        If some permutation replications had to be skipped.

    Notes
    -----
    A permutation replication is skipped (``n_skipped``) when, with missing data, a pair of
    permuted items has no jointly observed respondent or one of them is constant among those.
    Warnings raised while estimating replication correlations (boundary pairs, smoothing) are
    not repeated.
    """
    if correlation not in _CORRELATIONS:
        raise SpecificationError(
            f"correlation must be one of {_CORRELATIONS}, got {correlation!r}."
        )
    if eigen_type not in _EIGEN_TYPES:
        raise SpecificationError(f"eigen_type must be one of {_EIGEN_TYPES}, got {eigen_type!r}.")
    if reference not in _REFERENCES:
        raise SpecificationError(f"reference must be one of {_REFERENCES}, got {reference!r}.")
    if not (isinstance(n_replications, (int, np.integer)) and n_replications >= 2):
        raise SpecificationError(
            f"n_replications must be an integer of at least 2, got {n_replications!r}."
        )
    if quantile is not None and not (0.0 < float(quantile) < 1.0):
        raise SpecificationError(f"quantile must be in (0, 1) or None, got {quantile!r}.")
    generator = as_generator(rng, required=True)
    names, values = _coerce_ordinal(data)
    n_obs, p = values.shape
    if p < 3:
        raise SpecificationError("parallel_analysis() needs at least 3 items.")

    observed_corr = _observed_correlation(values, names, correlation, zero_cell_correction)
    observed = _eigenvalues(observed_corr, eigen_type)

    n_skipped = 0
    if reference == "normal":
        replications = _normal_reference(
            generator,
            n_obs,
            p,
            int(n_replications),
            eigen_type,
            chunk=max(1, int(2e7 // (n_obs * p))),
        )
    else:
        orders = _permutations(generator, int(n_replications), p, n_obs)
        rows: list[np.ndarray] = []
        for r in range(int(n_replications)):
            permuted = np.take_along_axis(values, orders[r].T, axis=0)
            try:
                corr = _observed_correlation(
                    permuted, names, correlation, zero_cell_correction, quiet=True
                )
            except SpecificationError:
                n_skipped += 1
                continue
            rows.append(_eigenvalues(corr, eigen_type))
        if len(rows) < 2:
            raise SpecificationError(
                "Fewer than two permutation replications could be estimated; with this much "
                'missing data use reference="normal".'
            )
        replications = np.vstack(rows)
        if n_skipped:
            warnings.warn(
                f"{n_skipped} of {n_replications} permutation replications were skipped "
                "(a permuted pair had no usable jointly observed responses).",
                FlexpycttWarning,
                stacklevel=2,
            )

    mean = replications.mean(axis=0)
    ref = mean if quantile is None else np.quantile(replications, float(quantile), axis=0)
    return ParallelAnalysisResult(
        n_factors=_count_leading(observed, ref),
        observed=observed,
        reference=ref,
        reference_mean=mean,
        replications=replications,
        correlation=pd.DataFrame(observed_corr, index=names, columns=names),
        eigen_type=eigen_type,
        reference_kind=reference,
        correlation_kind=correlation,
        quantile=None if quantile is None else float(quantile),
        n_skipped=n_skipped,
        n_items=int(p),
        n_obs=int(n_obs),
    )


# ----------------------------------------------------------------------------- DETECT
def _complete_scores(data: pd.DataFrame | np.ndarray, what: str) -> tuple[list[str], np.ndarray]:
    names, values = _coerce_ordinal(data)
    if np.isnan(values).any():
        raise SpecificationError(
            f"{what} needs complete data: the total and rest scores are undefined with missing "
            "responses."
        )
    if values.shape[1] < 3:
        raise SpecificationError(f"{what} needs at least 3 items.")
    return names, values


def _index_frame(indices: dict[str, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [indices[name] for name in _detect.INDEX_NAMES],
        index=list(_detect.INDEX_NAMES),
        columns=["unweighted", "weighted"],
    )


@dataclass(frozen=True)
class DetectResult(ResultMixin):
    """Result of :func:`detect`.

    Attributes
    ----------
    indices : pandas.DataFrame
        Rows ``DETECT``, ``ASSI``, ``RATIO``, ``MADCOV100``, ``MCOV100``; columns
        ``unweighted`` and ``weighted`` (pairs weighted by the square root of their sample size;
        identical with complete data).
    conditional_covariance : pandas.DataFrame
        Item x item conditional covariances (zero diagonal).
    clusters : pandas.Series
        The item partition used.
    n_obs : int
        Number of respondents.
    n_items : int or None
        Number of items.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "n_obs",
        "n_items",
        "indices",
        "clusters",
    )

    indices: pd.DataFrame
    conditional_covariance: pd.DataFrame
    clusters: pd.Series
    n_obs: int
    n_items: int | None = None

    @property
    def detect(self) -> float:
        """DETECT index (unweighted)."""
        return float(self.indices["unweighted"].to_numpy()[0])

    @property
    def assi(self) -> float:
        """ASSI (unweighted)."""
        return float(self.indices["unweighted"].to_numpy()[1])

    @property
    def ratio(self) -> float:
        """RATIO (unweighted)."""
        return float(self.indices["unweighted"].to_numpy()[2])


def _coerce_clusters(clusters: object, names: list[str]) -> np.ndarray:
    if isinstance(clusters, (pd.Series, Mapping)):
        mapping = dict(clusters.items())
        missing = [n for n in names if n not in mapping]
        extra = [k for k in mapping if str(k) not in names]
        if missing or extra:
            raise SpecificationError(
                f"clusters must name every item exactly once; missing {missing}, unknown {extra}."
            )
        labels = [mapping[n] for n in names]
    else:
        labels = list(clusters)  # type: ignore[call-overload]
        if len(labels) != len(names):
            raise SpecificationError(f"clusters has {len(labels)} labels for {len(names)} items.")
    _, codes = np.unique(np.asarray(labels, dtype=object).astype(str), return_inverse=True)
    return np.asarray(codes, dtype=np.int64)


def detect(
    data: pd.DataFrame | np.ndarray,
    clusters: pd.Series | Mapping[str, object] | Sequence[object] | np.ndarray,
) -> DetectResult:
    r"""Confirmatory DETECT for a given partition of the items (Zhang & Stout, 1999).

    The conditional covariance of each pair is the average of the covariances given the total
    score and given the rest score (:func:`flexpyctt._detect.conditional_covariances`), and

    .. math::
        \mathrm{DETECT}=\frac{100}{\binom J2}\sum_{i<j}\delta_{ij}\,\widehat{\mathrm{ccov}}_{ij},
        \qquad \delta_{ij}=\begin{cases}1&\text{same cluster}\\-1&\text{otherwise,}\end{cases}

    together with ASSI and RATIO (Zhang, 2007), as sirt's ``conf.detect(...,
    use_sum_score = TRUE)``. Under essential unidimensionality the conditional covariances are
    near (slightly below) zero, so DETECT is near zero or negative for any partition. A common
    classification (Jang & Roussos, 2007; Zhang, 2007) is DETECT < 0.2 essentially
    unidimensional, 0.2–0.4 weak, 0.4–1 moderate, > 1 strong multidimensionality, and ASSI > 0.25
    or RATIO > 0.36 an essential deviation from unidimensionality for the partition.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items, complete numeric item scores.
    clusters : pandas.Series, dict, list or numpy.ndarray
        Cluster label of every item: a mapping item name -> label, or labels in column order.

    Returns
    -------
    DetectResult

    Raises
    ------
    SpecificationError
        Missing responses, fewer than 3 items, or clusters that do not match the items.
    """
    names, values = _complete_scores(data, "detect()")
    codes = _coerce_clusters(clusters, names)
    ccov = _detect.conditional_covariances(values)
    indices = _detect.detect_indices(ccov, codes)
    return DetectResult(
        indices=_index_frame(indices),
        conditional_covariance=pd.DataFrame(ccov, index=names, columns=names),
        clusters=pd.Series(codes + 1, index=names, name="cluster"),
        n_obs=int(values.shape[0]),
        n_items=int(values.shape[1]),
    )


@dataclass(frozen=True)
class ExploratoryDetectResult(ResultMixin):
    """Result of :func:`exploratory_detect`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per number of clusters ``k``: ``n_clusters``, ``cluster_sizes`` and the
        unweighted ``DETECT``, ``ASSI``, ``RATIO`` on the estimation half (``*_estimation``) and
        the validation half (``*_validation``).
    clusters : dict of int to pandas.Series
        The partition into ``k`` clusters (labels numbered by first appearance).
    n_clusters : int
        ``k`` with the largest estimation-half DETECT (sirt's choice).
    estimation_rows, validation_rows : numpy.ndarray
        Row positions of the two halves.
    n_items : int or None
        Number of items.
    n_obs : int or None
        Respondents used (both halves).
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "n_clusters",
        "n_items",
        "n_obs",
        "table",
    )

    table: pd.DataFrame
    clusters: dict[int, pd.Series]
    n_clusters: int
    estimation_rows: np.ndarray
    validation_rows: np.ndarray
    n_items: int | None = None
    n_obs: int | None = None


def exploratory_detect(
    data: pd.DataFrame | np.ndarray,
    *,
    max_clusters: int = 4,
    rng: np.random.Generator | int | None = None,
    estimation_rows: np.ndarray | list[int] | None = None,
) -> ExploratoryDetectResult:
    r"""Exploratory DETECT with a cross-validated partition search.

    The rows are split into an estimation half and a validation half. On the estimation half
    the items are clustered by Ward's method on :math:`\max(\mathrm{ccov})-\mathrm{ccov}`
    (sirt's ``expl.detect``); every partition into :math:`k=2,\dots,` ``max_clusters`` clusters
    is then evaluated by DETECT on both halves (Zhang & Stout, 1999, recommend judging the
    selected partition on data not used to select it). The reported ``n_clusters`` maximizes
    the estimation-half DETECT, as in sirt; compare it with the validation columns.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items, complete numeric item scores.
    max_clusters : int, default 4
        Largest number of clusters (at least 2, at most the number of items).
    rng : numpy.random.Generator or int, optional
        Random number generator, or an integer seed, for the random split into halves
        (``floor(N/2)`` estimation rows).
    estimation_rows : array-like of int, optional
        Row positions of the estimation half instead of a random split (the rest validate). An
        empty validation half is not allowed. Exactly one of ``rng`` and ``estimation_rows`` is
        needed.

    Returns
    -------
    ExploratoryDetectResult

    Raises
    ------
    SpecificationError
        Invalid options or data.
    """
    names, values = _complete_scores(data, "exploratory_detect()")
    n_obs, n_items = values.shape
    if not (isinstance(max_clusters, (int, np.integer)) and 2 <= max_clusters <= n_items):
        raise SpecificationError(
            f"max_clusters must be an integer in [2, {n_items}], got {max_clusters!r}."
        )
    if (rng is None) == (estimation_rows is None):
        raise SpecificationError("Pass exactly one of rng= and estimation_rows=.")
    est: np.ndarray
    if estimation_rows is None:
        assert rng is not None
        perm = as_generator(rng, required=True).permutation(n_obs)
        est = np.sort(perm[: n_obs // 2])
    else:
        est = np.unique(np.asarray(estimation_rows, dtype=np.int64))
        if est.size == 0 or est.min() < 0 or est.max() >= n_obs:
            raise SpecificationError("estimation_rows must be row positions within the data.")
    val = np.setdiff1d(np.arange(n_obs), est)
    if val.size == 0:
        raise SpecificationError("The validation half is empty.")
    ccov_est = _detect.conditional_covariances(values[est])
    ccov_val = _detect.conditional_covariances(values[val])
    ks = list(range(2, int(max_clusters) + 1))
    partitions = _detect.ward_clusters(ccov_est, ks)
    rows = []
    clusters: dict[int, pd.Series] = {}
    for k in ks:
        labels = partitions[k]
        clusters[k] = pd.Series(labels, index=names, name="cluster")
        on_est = _detect.detect_indices(ccov_est, labels)
        on_val = _detect.detect_indices(ccov_val, labels)
        rows.append(
            {
                "n_clusters": k,
                "cluster_sizes": "-".join(str(int(s)) for s in np.bincount(labels)[1:]),
                **{f"{n}_estimation": on_est[n][0] for n in ("DETECT", "ASSI", "RATIO")},
                **{f"{n}_validation": on_val[n][0] for n in ("DETECT", "ASSI", "RATIO")},
            }
        )
    table = pd.DataFrame(rows)
    best = int(table["n_clusters"].to_numpy()[np.argmax(table["DETECT_estimation"].to_numpy())])
    return ExploratoryDetectResult(
        table=table,
        clusters=clusters,
        n_clusters=best,
        estimation_rows=est,
        validation_rows=val,
        n_items=int(n_items),
        n_obs=int(n_obs),
    )


# ----------------------------------------------------------------------------- rotation
RotationMethod = Literal["varimax", "quartimax", "oblimin", "geomin", "promax"]
"""Rotations of :func:`factor_rotation`: two orthogonal, then three oblique."""
EFARotation = Literal["none", "varimax", "quartimax", "oblimin", "geomin", "promax"]
"""Rotations of :func:`efa`: none, or a method of :func:`factor_rotation`."""
_ROTATIONS: tuple[str, ...] = ("varimax", "quartimax", "oblimin", "geomin", "promax")
_OBLIQUE_ROTATIONS: tuple[str, ...] = ("oblimin", "geomin", "promax")
_ROTATION_TOL = 1e-10
_ROTATION_MAX_ITER = 10000


@dataclass(frozen=True)
class RotationResult(ResultMixin):
    r"""Result of :func:`factor_rotation`.

    Attributes
    ----------
    loadings : pandas.DataFrame
        Rotated pattern loadings :math:`L=AM` (items x factors). The factors are named ``F1``,
        ``F2``, ... in order of decreasing sum of squared loadings, each reflected so that the
        sum of its loadings is non-negative.
    factor_correlations : pandas.DataFrame
        :math:`\Phi=(M^\top M)^{-1}`; the identity for an orthogonal rotation.
    structure : pandas.DataFrame
        Structure matrix :math:`L\Phi`, the correlations of the items with the factors (equal
        to ``loadings`` for an orthogonal rotation).
    rotation_matrix : pandas.DataFrame
        :math:`M` (factors of the input x rotated factors), with ``loadings`` equal to the
        input loadings times :math:`M`.
    criterion : float
        Minimized value of the rotation criterion, on the normalized loadings if ``normalize``;
        for promax, the varimax criterion of its first step.
    converged : bool
        Whether the projected gradient fell below ``tol`` within ``max_iter`` iterations.
    n_iter : int
        Iterations of the solution kept.
    method : str
        The rotation.
    normalize : bool
        Whether Kaiser normalization was applied.
    n_starts : int
        Number of starts tried.
    n_items : int
        Number of items (rows).
    n_factors : int
        Number of factors.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "method",
        "normalize",
        "criterion",
        "converged",
        "n_iter",
        "n_starts",
        "n_items",
        "n_factors",
        "loadings",
        "factor_correlations",
    )

    loadings: pd.DataFrame
    factor_correlations: pd.DataFrame
    structure: pd.DataFrame
    rotation_matrix: pd.DataFrame
    criterion: float
    converged: bool
    n_iter: int
    method: str
    normalize: bool
    n_starts: int
    n_items: int
    n_factors: int


def _as_loadings(loadings: pd.DataFrame | np.ndarray) -> tuple[list[str], list[str], np.ndarray]:
    """Return item names, factor names and a finite ``(p, k)`` matrix with ``p >= k >= 1``."""
    if isinstance(loadings, pd.DataFrame):
        items = [str(c) for c in loadings.index]
        factors = [str(c) for c in loadings.columns]
        try:
            mat = loadings.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(f"loadings must be numeric: {exc}") from exc
    else:
        try:
            mat = np.asarray(loadings, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(f"loadings must be numeric: {exc}") from exc
        if mat.ndim != 2:
            raise SpecificationError(
                f"loadings must be two-dimensional (items x factors), got shape {mat.shape}."
            )
        items = [f"item{j + 1}" for j in range(mat.shape[0])]
        factors = [f"F{f + 1}" for f in range(mat.shape[1])]
    if mat.ndim != 2 or mat.shape[1] < 1 or mat.shape[0] < mat.shape[1]:
        raise SpecificationError(
            "loadings must have at least one factor and at least as many items as factors, "
            f"got shape {mat.shape}."
        )
    if not np.isfinite(mat).all():
        raise SpecificationError("loadings must be finite.")
    return items, factors, mat


def _check_rotation_options(
    *,
    method: str,
    normalize: object,
    gamma: float,
    epsilon: float,
    power: float,
    n_starts: int,
    max_iter: int,
    tol: float,
) -> None:
    if method not in _ROTATIONS:
        raise SpecificationError(
            f"Unknown rotation {method!r}; use one of {', '.join(map(repr, _ROTATIONS))}."
        )
    if not isinstance(normalize, (bool, np.bool_)):
        raise SpecificationError(f"normalize must be True or False, got {normalize!r}.")
    if not np.isfinite(gamma):
        raise SpecificationError(f"gamma must be finite, got {gamma!r}.")
    if not (np.isfinite(epsilon) and epsilon > 0):
        raise SpecificationError(f"epsilon must be positive, got {epsilon!r}.")
    if not (np.isfinite(power) and power > 1):
        raise SpecificationError(f"power must be greater than 1, got {power!r}.")
    if isinstance(n_starts, bool) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
        raise SpecificationError(f"n_starts must be a positive integer, got {n_starts!r}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise SpecificationError(f"max_iter must be a positive integer, got {max_iter!r}.")
    if not (np.isfinite(tol) and tol > 0):
        raise SpecificationError(f"tol must be positive, got {tol!r}.")


def _rotate(
    items: list[str],
    mat: np.ndarray,
    *,
    method: str,
    normalize: bool,
    gamma: float = 0.0,
    epsilon: float = 0.01,
    power: float = 4.0,
    n_starts: int = 1,
    rng: np.random.Generator | int | None = None,
    max_iter: int = _ROTATION_MAX_ITER,
    tol: float = _ROTATION_TOL,
    input_factors: list[str] | None = None,
    stacklevel: int = 3,
) -> RotationResult:
    """Validate the options, rotate ``mat`` and wrap the result (shared with :func:`efa`)."""
    _check_rotation_options(
        method=method,
        normalize=normalize,
        gamma=gamma,
        epsilon=epsilon,
        power=power,
        n_starts=n_starts,
        max_iter=max_iter,
        tol=tol,
    )
    k = mat.shape[1]
    if normalize and not np.all(np.sum(mat**2, axis=1) > 0):
        raise SpecificationError(
            "normalize=True needs every item to have a non-zero loading (a positive communality)."
        )
    if k > 1 and np.linalg.matrix_rank(mat) < k:
        raise SpecificationError("loadings must have full column rank to be rotated.")
    starts = [np.eye(k)]
    if n_starts > 1:
        generator = as_generator(rng)
        starts += [_rotation.random_orthogonal(generator, k) for _ in range(int(n_starts) - 1)]
    elif rng is not None:
        as_generator(rng)
    solution = _rotation.rotate(
        mat,
        method,
        normalize=bool(normalize),
        gamma=float(gamma),
        epsilon=float(epsilon),
        power=float(power),
        starts=starts if k > 1 else starts[:1],
        tol=float(tol),
        max_iter=int(max_iter),
    )
    if not solution.converged:
        warnings.warn(
            f"The {method} rotation did not converge in {solution.n_iter} iterations "
            f"(tol={tol:g}); raise max_iter or try n_starts > 1.",
            ConvergenceWarning,
            stacklevel=stacklevel,
        )
    columns = [f"F{f + 1}" for f in range(k)]
    rows = input_factors if input_factors is not None else columns
    return RotationResult(
        loadings=pd.DataFrame(solution.loadings, index=items, columns=columns),
        factor_correlations=pd.DataFrame(solution.phi, index=columns, columns=columns),
        structure=pd.DataFrame(solution.loadings @ solution.phi, index=items, columns=columns),
        rotation_matrix=pd.DataFrame(solution.rotation, index=rows, columns=columns),
        criterion=solution.criterion,
        converged=solution.converged,
        n_iter=solution.n_iter,
        method=method,
        normalize=bool(normalize),
        n_starts=int(n_starts),
        n_items=mat.shape[0],
        n_factors=k,
    )


def factor_rotation(
    loadings: pd.DataFrame | np.ndarray,
    *,
    method: RotationMethod = "oblimin",
    normalize: bool = False,
    gamma: float = 0.0,
    epsilon: float = 0.01,
    power: float = 4.0,
    n_starts: int = 1,
    rng: np.random.Generator | int | None = None,
    max_iter: int = 10000,
    tol: float = 1e-10,
) -> RotationResult:
    r"""Rotate a matrix of factor loadings to simple structure.

    With :math:`A` the loadings given (:math:`p\times k`), the rotation matrix :math:`M`
    gives the pattern :math:`L=AM`, the factor correlations :math:`\Phi=(M^\top M)^{-1}` and
    the structure :math:`L\Phi`; :math:`L\Phi L^\top=AA^\top`, so the fit of the factor model
    is unchanged. :math:`M` minimizes a criterion :math:`Q(L)` over orthogonal matrices
    (``"varimax"``, ``"quartimax"``; :math:`\Phi=I`) or over matrices that give factors of
    unit variance (``"oblimin"``, ``"geomin"``):

    .. math::
        Q_{\text{varimax}}=-\tfrac14\sum_r\sum_i\bigl(l_{ir}^2-\overline{l^2_{\cdot r}}\bigr)^2,
        \qquad Q_{\text{quartimax}}=-\tfrac14\sum_{i,r}l_{ir}^4,

    .. math::
        Q_{\text{oblimin}}=\tfrac14\sum_{r\ne s}\Bigl(\sum_il_{ir}^2l_{is}^2
        -\frac{\gamma}{p}\sum_il_{ir}^2\sum_il_{is}^2\Bigr),\qquad
        Q_{\text{geomin}}=\sum_i\Bigl(\prod_r(l_{ir}^2+\epsilon)\Bigr)^{1/k}

    (Kaiser, 1958; Neuhaus & Wrigley, 1954; Jennrich, 1979, with :math:`\gamma=0` the
    quartimin criterion of Carroll, 1953; Yates, 1987, and Browne, 2001), by the gradient
    projection algorithm of Jennrich (2001, 2002; Bernaards & Jennrich, 2005).
    ``"promax"`` (Hendrickson & White, 1964) rotates by varimax to :math:`V`, forms the target
    :math:`P=V\circ|V|^{m-1}` and takes :math:`U=(V^\top V)^{-1}V^\top P` with its columns
    scaled to give factors of unit variance.

    These are GPArotation's ``Varimax()``, ``quartimax()``, ``oblimin(gam = )`` and
    ``geominQ(delta = )``; ``method="varimax", normalize=True`` is also ``stats::varimax()``.
    ``method="promax"`` is psych's ``Promax()`` and, with ``normalize=True``, psych's
    ``kaiser(rotate = "Promax")``, which is the ``rotate = "promax"`` of its ``fa()``.
    ``stats::promax()`` normalizes in its varimax step only and builds the target from the
    varimax loadings in the original metric, which neither setting reproduces.

    Parameters
    ----------
    loadings : pandas.DataFrame or numpy.ndarray
        Items x factors, for example ``efa(...).loadings``. Any orthogonal solution; an oblique
        one is rotated as if its factors were uncorrelated.
    method : {"varimax", "quartimax", "oblimin", "geomin", "promax"}, default "oblimin"
        The rotation: the first two are orthogonal, the others oblique.
    normalize : bool, default False
        Kaiser normalization: find the rotation for the loadings with each row divided by the
        root of its communality, and apply it to ``loadings``.
    gamma : float, default 0.0
        The :math:`\gamma` of oblimin: 0 is quartimin; negative values give less correlated
        factors, positive values more correlated ones (and may have no minimum).
    epsilon : float, default 0.01
        The :math:`\epsilon` of geomin.
    power : float, default 4.0
        The power :math:`m` of promax.
    n_starts : int, default 1
        Number of starts. The first is the identity (the loadings as given), so the default is
        deterministic; the others are random orthogonal matrices, and the solution with the
        smallest criterion is kept. Rotation criteria have local minima: try several starts.
    rng : numpy.random.Generator or int, optional
        Generator or seed for the random starts.
    max_iter : int, default 10000
        Iteration limit of each start.
    tol : float, default 1e-10
        Convergence criterion: the Frobenius norm of the projected gradient.

    Returns
    -------
    RotationResult

    Raises
    ------
    SpecificationError
        Invalid options, loadings that are not finite or not of full column rank, or
        ``normalize=True`` with an item that loads on no factor.

    Warns
    -----
    ConvergenceWarning
        If the rotation did not converge.

    Notes
    -----
    A rotated solution is defined only up to the order and the signs of the factors. Here each
    factor is reflected so that its loadings sum to a non-negative number and the factors are
    ordered by decreasing sum of squared loadings. With one factor there is nothing to rotate
    and only the reflection is applied.

    References
    ----------
    Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software
    for arbitrary rotation criteria in factor analysis. *Educational and Psychological
    Measurement, 65*, 676-696.

    Browne, M. W. (2001). An overview of analytic rotation in exploratory factor analysis.
    *Multivariate Behavioral Research, 36*, 111-150.

    Hendrickson, A. E., & White, P. O. (1964). Promax: A quick method for rotation to oblique
    simple structure. *British Journal of Statistical Psychology, 17*, 65-70.

    Jennrich, R. I. (2001). A simple general procedure for orthogonal rotation.
    *Psychometrika, 66*, 289-306.

    Jennrich, R. I. (2002). A simple general method for oblique rotation. *Psychometrika, 67*,
    7-19.

    Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis.
    *Psychometrika, 23*, 187-200.
    """
    items, factors, mat = _as_loadings(loadings)
    return _rotate(
        items,
        mat,
        method=method,
        normalize=normalize,
        gamma=gamma,
        epsilon=epsilon,
        power=power,
        n_starts=n_starts,
        rng=rng,
        max_iter=max_iter,
        tol=tol,
        input_factors=factors,
    )


@dataclass(frozen=True)
class SchmidLeimanResult(ResultMixin):
    r"""Result of :func:`schmid_leiman`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per item: ``general`` (the loading :math:`g_j` on the general factor), one
        column per group factor with the residualized loadings :math:`f^*_{jr}` (named as the
        columns of the loadings given), ``communality`` (:math:`h_j^2=(F\Phi F^\top)_{jj}`),
        ``uniqueness`` (:math:`1-h_j^2`) and ``general_share`` (:math:`g_j^2/h_j^2`, psych's
        ``p2``; NaN where :math:`h_j^2=0`).
    second_order_loadings : pandas.Series
        The loadings :math:`\gamma_r` of the first-order factors on the general factor.
    heywood : bool
        Whether the uniqueness of a first-order factor in the second-order model is at its
        bound 0.005. Its :math:`\gamma_r` may then be 1 or more; :math:`1-\gamma_r^2` is taken
        as 0, so that factor keeps no group loadings.
    converged : bool
        Whether the second-order factor analysis converged.
    n_items : int
        Number of items.
    n_factors : int
        Number of group factors.
    """

    table: pd.DataFrame
    second_order_loadings: pd.Series
    heywood: bool
    converged: bool
    n_items: int
    n_factors: int


def _as_factor_correlations(factor_correlations: pd.DataFrame | np.ndarray, k: int) -> np.ndarray:
    try:
        phi = np.asarray(
            factor_correlations.to_numpy()
            if isinstance(factor_correlations, pd.DataFrame)
            else factor_correlations,
            dtype=np.float64,
        )
    except (TypeError, ValueError) as exc:
        raise SpecificationError(f"factor_correlations must be numeric: {exc}") from exc
    if phi.shape != (k, k):
        raise SpecificationError(
            f"factor_correlations must be {k} x {k} (one row per column of loadings), got shape "
            f"{phi.shape}."
        )
    if not np.isfinite(phi).all():
        raise SpecificationError("factor_correlations must be finite.")
    if not np.allclose(phi, phi.T, rtol=0.0, atol=1e-8):
        raise SpecificationError("factor_correlations must be symmetric.")
    if not np.allclose(np.diag(phi), 1.0, rtol=0.0, atol=1e-8):
        raise SpecificationError("factor_correlations must have a unit diagonal.")
    phi = (phi + phi.T) / 2.0
    if np.linalg.eigvalsh(phi).min() <= 0:
        raise SpecificationError("factor_correlations must be positive definite.")
    return phi


def _schmid_leiman(
    items: list[str], factors: list[str], pattern: np.ndarray, phi: np.ndarray, stacklevel: int
) -> SchmidLeimanResult:
    k = pattern.shape[1]
    second = _rotation.second_order(pattern, phi)
    if k == 2:
        warnings.warn(
            "With two group factors the general factor is not identified; the two "
            "second-order loadings were set equal in absolute value, sqrt(|phi_12|) (as "
            "psych's option = 'equal').",
            FlexpycttWarning,
            stacklevel=stacklevel,
        )
    if not second.converged:
        warnings.warn(
            "The second-order factor analysis did not converge.",
            ConvergenceWarning,
            stacklevel=stacklevel,
        )
    if second.heywood:
        warnings.warn(
            "A second-order loading is at its bound (Heywood case): a group factor is "
            "almost the general factor, and the general loadings rest on a boundary solution.",
            HeywoodWarning,
            stacklevel=stacklevel,
        )
    general = pattern @ second.gamma
    group = pattern * np.sqrt(np.clip(1.0 - second.gamma**2, 0.0, None))
    communality = np.einsum("ir,rs,is->i", pattern, phi, pattern)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(communality > 0, general**2 / communality, np.nan)
    table = pd.DataFrame({"general": general}, index=items)
    for r, name in enumerate(factors):
        table[name] = group[:, r]
    table["communality"] = communality
    table["uniqueness"] = 1.0 - communality
    table["general_share"] = share
    return SchmidLeimanResult(
        table=table,
        second_order_loadings=pd.Series(second.gamma, index=factors, name="general"),
        heywood=second.heywood,
        converged=second.converged,
        n_items=pattern.shape[0],
        n_factors=k,
    )


def schmid_leiman(
    loadings: pd.DataFrame | np.ndarray,
    *,
    factor_correlations: pd.DataFrame | np.ndarray,
) -> SchmidLeimanResult:
    r"""Schmid–Leiman transformation of an oblique factor solution.

    The correlations :math:`\Phi` of the :math:`k` first-order factors are explained by one
    second-order general factor,
    :math:`\Phi=\boldsymbol\gamma\boldsymbol\gamma^\top+\operatorname{diag}(1-\gamma_r^2)`, and
    the pattern loadings :math:`F` are turned into loadings on that general factor and on
    :math:`k` group factors, all uncorrelated (Schmid & Leiman, 1957):

    .. math::
        \mathbf g=F\boldsymbol\gamma,\qquad
        F^{*}=F\operatorname{diag}\bigl(\sqrt{1-\gamma_r^2}\bigr).

    :math:`\boldsymbol\gamma` is the one-factor ULS (minres) solution of :math:`\Phi`
    (uniquenesses bounded below at 0.005), signed so that the general loadings sum to a
    non-negative number. With three factors
    the second-order model is just identified. With two it is not identified and the loadings
    are set equal in absolute value, :math:`\gamma_1=\sqrt{|\phi_{12}|}` and
    :math:`\gamma_2=\operatorname{sign}(\phi_{12})\sqrt{|\phi_{12}|}`. With one factor
    :math:`\gamma=1`: the factor is the general factor and its group loadings are zero. This is
    psych's ``schmid()`` (``omega(m = F, Phi = Phi)$schmid$sl``, with ``option = "equal"`` for
    two factors).

    Parameters
    ----------
    loadings : pandas.DataFrame or numpy.ndarray
        Pattern loadings of an oblique solution (items x factors), for standardized items:
        for example ``efa(..., rotation="oblimin").loadings``.
    factor_correlations : pandas.DataFrame or numpy.ndarray
        The correlations of its factors, in the order of the columns of ``loadings``: for
        example ``efa(..., rotation="oblimin").factor_correlations``.

    Returns
    -------
    SchmidLeimanResult

    Raises
    ------
    SpecificationError
        Loadings that are not finite, or ``factor_correlations`` that is not a positive
        definite correlation matrix of the right size.

    Warns
    -----
    FlexpycttWarning
        With two factors: the general factor is not identified.
    HeywoodWarning
        If the uniqueness of a factor in the second-order model is at its bound.
    ConvergenceWarning
        If the second-order factor analysis did not converge.

    Notes
    -----
    With uncorrelated factors (:math:`\Phi=I`, an orthogonal rotation) there is no general
    factor: :math:`\boldsymbol\gamma=\mathbf 0` and the general loadings are zero. The
    communalities are those of the first-order solution; with four or more factors the
    second-order model need not fit exactly, and the squared Schmid–Leiman loadings of an item
    then do not sum exactly to its communality.

    References
    ----------
    Schmid, J., & Leiman, J. M. (1957). The development of hierarchical factor solutions.
    *Psychometrika, 22*, 53-61.
    """
    items, factors, pattern = _as_loadings(loadings)
    phi = _as_factor_correlations(factor_correlations, pattern.shape[1])
    return _schmid_leiman(items, factors, pattern, phi, stacklevel=3)


# ----------------------------------------------------------------------------- EFA and Hull
EFAMethod = Literal["uls", "ml"]
"""Estimators of :func:`efa` and :func:`hull`."""
HullFitIndex = Literal["caf", "cfi", "rmsea"]
"""Fit indices of :func:`hull`."""
_EFA_METHODS: tuple[str, ...] = ("uls", "ml")
_HULL_FIT: tuple[str, ...] = ("caf", "cfi", "rmsea")


@dataclass(frozen=True)
class EFAResult(ResultMixin):
    r"""Result of :func:`efa`.

    Attributes
    ----------
    loadings : pandas.DataFrame
        Loadings (items x factors), each column signed to a non-negative sum: unrotated with
        ``rotation="none"``, otherwise the rotated pattern loadings.
    uniquenesses : pandas.Series
        Estimated uniquenesses :math:`\psi_i`.
    communalities : pandas.Series
        :math:`h_i^2=\sum_f\lambda_{if}^2`.
    method : str
        ``"uls"`` or ``"ml"``.
    converged : bool
        Whether the solution is a minimum of the bounded problem: the projected gradient of the
        objective is zero to :math:`10^{-5}`. A uniqueness on its bound may keep a gradient that
        points out of the feasible region, so a Heywood case can be converged. The flag does not
        depend on the message the optimizer ended with.
    heywood : bool
        Whether some uniqueness is at the lower bound 0.005.
    objective : float
        Minimized objective.
    fit : dict of str to float
        ``chi2`` (Bartlett-corrected), ``df``, ``p``, ``caf``, ``cfi``, ``rmsea`` when ``n_obs``
        was given; otherwise only ``caf`` and ``df``.
    rotation : str
        ``"none"`` or the rotation applied.
    rotated : RotationResult or None
        The result of the rotation (rotation matrix, criterion value, convergence); ``None``
        without a rotation.
    n_items : int or None
        Number of items (variables of the correlation matrix).
    n_obs : int or None
        Sample size used for the fit indices; ``None`` when it was not given.
    factor_correlations : pandas.DataFrame
        Property: the correlations of the factors, the identity unless the rotation is oblique.
    structure : pandas.DataFrame
        Property: the structure matrix, ``loadings`` times ``factor_correlations`` (the
        correlations of the items with the factors).

    Notes
    -----
    ``uniquenesses``, ``communalities``, ``converged``, ``heywood``, ``objective`` and ``fit``
    describe the extraction and are the same for every rotation.
    """

    loadings: pd.DataFrame
    uniquenesses: pd.Series
    communalities: pd.Series
    method: str
    converged: bool
    heywood: bool
    objective: float
    fit: dict[str, float]
    rotation: str = "none"
    rotated: RotationResult | None = None
    n_items: int | None = None
    n_obs: int | None = None

    @property
    def factor_correlations(self) -> pd.DataFrame:
        """Correlations of the factors (the identity unless the rotation is oblique)."""
        if self.rotated is not None:
            return self.rotated.factor_correlations
        columns = list(self.loadings.columns)
        return pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)

    @property
    def structure(self) -> pd.DataFrame:
        """Structure matrix: ``loadings`` times ``factor_correlations``."""
        return self.loadings if self.rotated is None else self.rotated.structure

    def _summary_items(self) -> list[tuple[str, Any]]:
        items = [(name, value) for name, value in super()._summary_items() if name != "rotated"]
        if self.rotated is not None:
            items.append(("factor_correlations", self.rotated.factor_correlations))
        return items


def efa(
    correlation: pd.DataFrame | np.ndarray | PolychoricResult,
    *,
    n_factors: int,
    method: EFAMethod = "uls",
    n_obs: int | None = None,
    rotation: EFARotation = "none",
    normalize: bool = False,
    n_starts: int = 1,
    rng: np.random.Generator | int | None = None,
) -> EFAResult:
    r"""Exploratory factor analysis of a correlation matrix, with an optional rotation.

    The uniquenesses :math:`\Psi` minimize the ULS (minres) criterion
    :math:`\tfrac12\lVert R-\Psi-\Lambda\Lambda^\top\rVert_F^2` (Harman & Jones, 1966) or the
    ML discrepancy (Jöreskog, 1967), with :math:`\Lambda` from the leading eigenvectors of
    :math:`R-\Psi` (ULS) or :math:`\Psi^{-1/2}R\Psi^{-1/2}` (ML), by L-BFGS-B with analytic
    gradients from :math:`\psi_i=1-\mathrm{SMC}_i`, bounded to :math:`[0.005,\max(1,
    \mathrm{SMC})]`. This is psych's ``fa(fm = "minres" / "ml", rotate = "none")`` and EFAtools'
    ``EFA(method = "ULS" / "ML", rotation = "none")``. Fit indices follow EFAtools (CAF,
    Bartlett-corrected :math:`\chi^2`, CFI, RMSEA; see :func:`flexpyctt._efa.fit_indices`).

    With ``rotation`` the solution is then rotated by :func:`factor_rotation` with its default
    options (quartimin for ``"oblimin"``, :math:`\epsilon=0.01` for ``"geomin"``, power 4 for
    ``"promax"``), which changes the loadings and the factor correlations but not the fit:
    psych's ``fa(rotate = )`` with ``n.rotations = 1``. To set the other options, rotate
    ``efa(...).loadings`` with :func:`factor_rotation`.

    Parameters
    ----------
    correlation : pandas.DataFrame, numpy.ndarray or PolychoricResult
        Positive definite correlation matrix.
    n_factors : int
        Number of factors (at least 1, with positive degrees of freedom).
    method : {"uls", "ml"}, default "uls"
        Estimator.
    n_obs : int, optional
        Sample size for :math:`\chi^2`, CFI and RMSEA (default for a ``PolychoricResult``: its
        smallest pairwise :math:`n`).
    rotation : {"none", "varimax", "quartimax", "oblimin", "geomin", "promax"}, default "none"
        The rotation: none, orthogonal (``"varimax"``, ``"quartimax"``) or oblique.
    normalize : bool, default False
        Kaiser normalization in the rotation (see :func:`factor_rotation`).
    n_starts : int, default 1
        Number of starts of the rotation: the unrotated solution, then random ones; the
        solution with the smallest criterion is kept.
    rng : numpy.random.Generator or int, optional
        Generator or seed for the random starts.

    Returns
    -------
    EFAResult

    Raises
    ------
    SpecificationError
        Invalid options or a matrix that is not positive definite.

    Warns
    -----
    ConvergenceWarning
        If the solution is not a minimum (the projected gradient of the objective is above
        :math:`10^{-5}`) or the rotation did not converge.
    HeywoodWarning
        If a uniqueness is at its lower bound.
    """
    names, mat = _as_correlation(correlation)
    if method not in _EFA_METHODS:
        raise SpecificationError(f"method must be one of {_EFA_METHODS}, got {method!r}.")
    if rotation != "none" and rotation not in _ROTATIONS:
        raise SpecificationError(
            f"Unknown rotation={rotation!r}; use 'none' or one of "
            f"{', '.join(map(repr, _ROTATIONS))}."
        )
    p = mat.shape[0]
    max_k = _efa.max_identified_factors(p)
    if not (isinstance(n_factors, (int, np.integer)) and 1 <= n_factors <= max_k):
        raise SpecificationError(
            f"n_factors must be an integer in [1, {max_k}] for {p} variables (positive "
            f"degrees of freedom), got {n_factors!r}."
        )
    if np.linalg.eigvalsh(mat).min() <= 0:
        raise SpecificationError("efa() needs a positive definite correlation matrix.")
    n = None
    if n_obs is not None or isinstance(correlation, PolychoricResult):
        n = _default_n_obs(correlation, n_obs)
    sol = _efa.fit_factors(mat, int(n_factors), method)
    _warn_efa(sol, int(n_factors))
    fit: dict[str, float]
    if n is None:
        full = _efa.fit_indices(sol.loadings, mat, 2)
        fit = {"caf": full["caf"], "df": full["df"]}
    else:
        fit = _efa.fit_indices(sol.loadings, mat, n)
    columns = [f"F{f + 1}" for f in range(int(n_factors))]
    h2 = np.sum(sol.loadings**2, axis=1)
    rotated = None
    if rotation != "none":
        rotated = _rotate(
            names, sol.loadings, method=rotation, normalize=normalize, n_starts=n_starts, rng=rng
        )
    return EFAResult(
        loadings=(
            pd.DataFrame(sol.loadings, index=names, columns=columns)
            if rotated is None
            else rotated.loadings
        ),
        uniquenesses=pd.Series(sol.uniquenesses, index=names, name="uniqueness"),
        communalities=pd.Series(h2, index=names, name="communality"),
        method=method,
        converged=sol.converged,
        heywood=bool(np.any(sol.uniquenesses <= _efa.UNIQUENESS_FLOOR * (1 + 1e-9))),
        objective=sol.objective,
        fit=fit,
        rotation=rotation,
        rotated=rotated,
        n_items=int(p),
        n_obs=n,
    )


def _warn_efa(sol: _efa.FactorSolution, k: int) -> None:
    if not sol.converged:
        warnings.warn(
            f"The {k}-factor solution did not converge.", ConvergenceWarning, stacklevel=3
        )
    if np.any(sol.uniquenesses <= _efa.UNIQUENESS_FLOOR * (1 + 1e-9)):
        warnings.warn(
            f"The {k}-factor solution has a uniqueness at its lower bound (Heywood case).",
            HeywoodWarning,
            stacklevel=3,
        )


@dataclass(frozen=True)
class HullResult(ResultMixin):
    """Result of :func:`hull`.

    Attributes
    ----------
    n_factors : int
        Selected number of factors.
    table : pandas.DataFrame
        Rows ``k = 0..max_factors``: ``n_factors``, ``fit`` (CAF, CFI or 1 - RMSEA), ``df``,
        ``st`` (scree test value, NaN off the hull's interior), ``on_hull``, ``heywood`` and
        ``converged`` (of each EFA solution).
    fit_index : str
        ``"caf"``, ``"cfi"`` or ``"rmsea"``.
    method : str
        EFA estimator.
    max_factors : int
        Largest number of factors fitted.
    n_items : int or None
        Number of items (variables of the correlation matrix).
    n_obs : int or None
        Sample size used; ``None`` when it was not given.
    """

    n_factors: int
    table: pd.DataFrame
    fit_index: str
    method: str
    max_factors: int
    n_items: int | None = None
    n_obs: int | None = None


def hull(
    correlation: pd.DataFrame | np.ndarray | PolychoricResult,
    *,
    n_obs: int | None = None,
    max_factors: int | None = None,
    rng: np.random.Generator | int | None = None,
    method: EFAMethod = "uls",
    fit_index: HullFitIndex = "caf",
    n_replications: int = 1000,
) -> HullResult:
    r"""Hull method for the number of factors (Lorenzo-Seva, Timmerman & Kiers, 2011).

    Factor solutions with :math:`k=0,\dots,J` factors are placed by their fit :math:`f_k` and
    degrees of freedom :math:`df_k`; the solutions on the upper convex boundary are kept and the
    selected :math:`k` maximizes

    .. math::
        st_k=\frac{(f_k-f_{k-1})/(df_k-df_{k-1})}{(f_{k+1}-f_k)/(df_{k+1}-df_k)},

    the point after which more factors buy little fit. Fit is CAF (common part accounted for,
    :math:`1-\mathrm{KMO}` of the residual matrix), CFI or :math:`1-\mathrm{RMSEA}`; the
    :math:`k=0` row uses the correlation matrix itself. This is EFAtools' ``HULL()``. By default
    :math:`J` is one more than parallel analysis (SMC eigenvalues of normal data, mean rule, as
    EFAtools), capped at the largest :math:`k` with positive degrees of freedom and at least 3.

    Parameters
    ----------
    correlation : pandas.DataFrame, numpy.ndarray or PolychoricResult
        Positive definite correlation matrix of at least 6 variables.
    n_obs : int, optional
        Sample size (needed for CFI and RMSEA and for the default ``max_factors``; default for a
        ``PolychoricResult``: its smallest pairwise :math:`n`).
    max_factors : int, optional
        :math:`J`. If omitted, from parallel analysis with ``rng``.
    rng : numpy.random.Generator or int, optional
        Random number generator, or an integer seed, for the default ``max_factors``.
    method : {"uls", "ml"}, default "uls"
        EFA estimator (see :func:`efa`).
    fit_index : {"caf", "cfi", "rmsea"}, default "caf"
        Fit measure.
    n_replications : int, default 1000
        Parallel-analysis data sets for the default ``max_factors``.

    Returns
    -------
    HullResult

    Raises
    ------
    SpecificationError
        Invalid options, fewer than 6 variables, or missing ``n_obs`` / ``rng`` when needed.

    Warns
    -----
    HeywoodWarning
        If the selected solution has a Heywood case or did not converge (as EFAtools).
    FlexpycttWarning
        If fewer than three solutions are on the hull.
    """
    _, mat = _as_correlation(correlation)
    p = mat.shape[0]
    if p < 6:
        raise SpecificationError("hull() needs at least 6 variables.")
    if method not in _EFA_METHODS:
        raise SpecificationError(f"method must be one of {_EFA_METHODS}, got {method!r}.")
    if fit_index not in _HULL_FIT:
        raise SpecificationError(f"fit_index must be one of {_HULL_FIT}, got {fit_index!r}.")
    if np.linalg.eigvalsh(mat).min() <= 0:
        raise SpecificationError("hull() needs a positive definite correlation matrix.")
    needs_n = fit_index != "caf" or max_factors is None
    n = None
    if n_obs is not None or isinstance(correlation, PolychoricResult):
        n = _default_n_obs(correlation, n_obs)
    elif needs_n:
        raise SpecificationError(
            "n_obs is required for CFI / RMSEA and for the default max_factors."
        )
    cap = _efa.max_identified_factors(p)
    if max_factors is None:
        if rng is None:
            raise SpecificationError("Pass max_factors= or rng= for parallel analysis.")
        assert n is not None
        reps = _normal_reference(
            as_generator(rng, required=True), n, p, int(n_replications), "smc", chunk=500
        )
        n_pa = _count_leading(_eigenvalues(mat, "smc"), reps.mean(axis=0))
        j = min(n_pa + 1, cap)
        j = max(j, min(3, cap))
    else:
        if not (isinstance(max_factors, (int, np.integer)) and 1 <= max_factors <= cap):
            raise SpecificationError(
                f"max_factors must be an integer in [1, {cap}] for {p} variables, "
                f"got {max_factors!r}."
            )
        j = int(max_factors)
    n_eval = n if n is not None else 2
    rows = [{**_efa.null_row(mat, n_eval), "heywood": False, "converged": True}]
    for k in range(1, j + 1):
        sol = _efa.fit_factors(mat, k, method)
        idx = _efa.fit_indices(sol.loadings, mat, n_eval)
        rows.append(
            {
                "caf": idx["caf"],
                "cfi": idx["cfi"],
                "rmsea": 1.0 - idx["rmsea"],
                "df": idx["df"],
                "heywood": bool(np.any(sol.uniquenesses <= _efa.UNIQUENESS_FLOOR * (1 + 1e-9))),
                "converged": sol.converged,
            }
        )
    fit = np.array([r[fit_index] for r in rows], dtype=np.float64)
    df = np.array([r["df"] for r in rows], dtype=np.float64)
    selected, st, on_hull = _efa.hull_select(fit, df)
    if int(np.sum(on_hull)) < 3:
        warnings.warn(
            "Fewer than three solutions are on the hull; the solution with the best fit is "
            "returned.",
            FlexpycttWarning,
            stacklevel=2,
        )
    table = pd.DataFrame(
        {
            "n_factors": np.arange(j + 1),
            "fit": fit,
            "df": df,
            "st": st,
            "on_hull": on_hull,
            "heywood": [bool(r["heywood"]) for r in rows],
            "converged": [bool(r["converged"]) for r in rows],
        }
    )
    if rows[selected]["heywood"] or not rows[selected]["converged"]:
        warnings.warn(
            f"The selected {selected}-factor solution has a Heywood case or did not converge; "
            "cross-check the number of factors with other criteria.",
            HeywoodWarning,
            stacklevel=2,
        )
    return HullResult(
        n_factors=selected,
        table=table,
        fit_index=fit_index,
        method=method,
        max_factors=j,
        n_items=int(p),
        n_obs=n,
    )


# ----------------------------------------------------------------------------- comparison data
@dataclass(frozen=True)
class ComparisonDataResult(ResultMixin):
    """Result of :func:`comparison_data`.

    Attributes
    ----------
    n_factors : int
        Suggested number of factors.
    rmse : pandas.DataFrame
        Eigenvalue RMSE of every bootstrap sample (rows) for each tested number of factors
        (columns ``1..``).
    p_values : pandas.Series
        For ``k >= 2``, the one-sided rank-sum :math:`p` of "RMSE with ``k`` factors is smaller
        than with ``k - 1``".
    population_rmse : pandas.Series
        RMSE of the generated populations' correlations against the observed ones.
    max_factors : int
        Largest number of factors that could be tested.
    n_items : int or None
        Number of items (variables).
    n_obs : int or None
        Respondents.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "n_factors",
        "max_factors",
        "n_items",
        "n_obs",
        "p_values",
        "population_rmse",
    )

    n_factors: int
    rmse: pd.DataFrame
    p_values: pd.Series
    population_rmse: pd.Series
    max_factors: int
    n_items: int | None = None
    n_obs: int | None = None


@renamed_arguments(n_samples="n_replications")
def comparison_data(
    data: pd.DataFrame | np.ndarray,
    *,
    rng: np.random.Generator | int,
    max_factors: int | None = None,
    n_population: int = 10000,
    n_replications: int = 500,
    alpha: float = 0.30,
    max_iter: int = 50,
) -> ComparisonDataResult:
    r"""Comparison-data method for the number of factors (Ruscio & Roche, 2012).

    For :math:`k=1,2,\dots`, a population of ``n_population`` cases with :math:`k` common
    factors that reproduces the observed Pearson correlations and every variable's observed
    distribution is generated (Ruscio & Kaczetow, 2008); ``n_replications`` samples of the data's
    size are drawn from it and the RMSE between their eigenvalues and the observed eigenvalues is
    recorded. Adding the :math:`k`-th factor is kept while the RMSE with :math:`k` factors is
    smaller than with :math:`k-1` by a one-sided Mann–Whitney test at ``alpha`` (0.30, as
    recommended); the suggestion is the last kept :math:`k`. This is EFAtools' ``CD()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x variables, complete numeric data (Pearson correlations).
    rng : numpy.random.Generator or int
        Random number generator, or an integer seed.
    max_factors : int, optional
        Largest :math:`k` (default and cap: the largest :math:`k` with positive degrees of
        freedom).
    n_population : int, default 10000
        Size of each comparison population.
    n_replications : int, default 500
        Samples drawn from each population (EFAtools' ``N_samples``).
    alpha : float, default 0.30
        Level of the sequential tests.
    max_iter : int, default 50
        Iterations of the principal axis factoring inside the generator.

    Returns
    -------
    ComparisonDataResult

    Raises
    ------
    SpecificationError
        Missing responses, a constant variable, too few variables, or invalid options; both
        ``n_replications`` and its former name ``n_samples`` given.

    Warns
    -----
    DeprecationWarning
        ``n_samples`` was passed.

    Notes
    -----
    .. deprecated:: 0.2
        ``n_samples`` is the former name of ``n_replications``. It is still accepted as a
        keyword, with a ``DeprecationWarning``, and will be removed in 0.3.
    """
    generator = as_generator(rng, required=True)
    _, values = _coerce_ordinal(data)
    if np.isnan(values).any():
        raise SpecificationError("comparison_data() needs complete data.")
    n_obs, p = values.shape
    if np.any(np.ptp(values, axis=0) == 0):
        raise SpecificationError("Every variable must have at least two distinct values.")
    cap = _efa.max_identified_factors(p)
    if cap < 1:
        raise SpecificationError("comparison_data() needs enough variables for one factor.")
    if max_factors is None:
        k_max = cap
    elif isinstance(max_factors, (int, np.integer)) and max_factors >= 1:
        k_max = min(int(max_factors), cap)
    else:
        raise SpecificationError(f"max_factors must be a positive integer, got {max_factors!r}.")
    for name, value in (("n_population", n_population), ("n_replications", n_replications)):
        if not (isinstance(value, (int, np.integer)) and value >= 2):
            raise SpecificationError(f"{name} must be an integer of at least 2, got {value!r}.")
    if not (0.0 < float(alpha) < 1.0):
        raise SpecificationError(f"alpha must be in (0, 1), got {alpha!r}.")

    corr = np.corrcoef(values, rowvar=False)
    observed = _descending_eigenvalues(corr)
    rmse: dict[int, np.ndarray] = {}
    p_values: dict[int, float] = {}
    population_rmse: dict[int, float] = {}
    chunk = max(1, int(2e7 // (n_obs * p)))
    k = 1  # as EFAtools: k is kept while adding it helps; the result is the last kept k
    for _ in range(k_max):
        rows = generator.integers(0, n_obs, size=(int(n_population), p))
        dists = np.sort(values[rows, np.arange(p)], axis=0)
        if np.any(dists[0] == dists[-1]):
            raise SpecificationError(
                "Resampling a variable's distribution gave a constant column; increase "
                "n_population or collapse very rare categories."
            )
        shared = generator.standard_normal((int(n_population), k))
        unique = generator.standard_normal((int(n_population), p))
        pop, pop_rmse = _comparison_data.generate_population(
            corr, dists, shared, unique, max_iter=int(max_iter)
        )
        population_rmse[k] = pop_rmse
        boot = generator.integers(0, int(n_population), size=(int(n_replications), n_obs))
        rmse[k] = np.concatenate(
            [
                _comparison_data.eigenvalue_rmse(pop[boot[s : s + chunk]], observed)
                for s in range(0, int(n_replications), chunk)
            ]
        )
        if k > 1:
            p_values[k] = _comparison_data.wilcoxon_less(rmse[k], rmse[k - 1])
            if not p_values[k] < float(alpha):
                break
        k += 1
    return ComparisonDataResult(
        n_factors=k - 1,
        rmse=pd.DataFrame(rmse),
        p_values=pd.Series(p_values, name="p", dtype=np.float64),
        population_rmse=pd.Series(population_rmse, name="population_rmse"),
        max_factors=k_max,
        n_items=int(p),
        n_obs=int(n_obs),
    )


# ----------------------------------------------------------------------------- DIMTEST
@dataclass(frozen=True)
class DimtestResult(ResultMixin):
    r"""Result of :func:`dimtest`.

    Attributes
    ----------
    statistic : float
        Bias-corrected :math:`T=(T_L-\bar T_G)/\sqrt{1+1/B}`, standard normal under essential
        unidimensionality.
    p_value : float
        One-sided :math:`1-\Phi(T)`.
    t_l : float
        :math:`T_L` on the test sample.
    t_g : numpy.ndarray
        :math:`T_L` of the ``B`` bootstrap data sets.
    assessment_items, partitioning_items : list of str
        The AT and PT items.
    n_groups : int
        Partitioning-score groups used on the test sample.
    training_rows, test_rows : numpy.ndarray
        Row positions used to select the AT (empty when ``assessment_items`` is given) and to test.
    n_items : int or None
        Number of items (AT and PT together).
    n_obs : int or None
        Respondents (training and test rows together).
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "statistic",
        "p_value",
        "t_l",
        "n_groups",
        "n_items",
        "n_obs",
        "assessment_items",
        "partitioning_items",
    )

    statistic: float
    p_value: float
    t_l: float
    t_g: np.ndarray
    assessment_items: list[str]
    partitioning_items: list[str]
    n_groups: int
    training_rows: np.ndarray
    test_rows: np.ndarray
    n_items: int | None = None
    n_obs: int | None = None


def _select_assessment_items(x: np.ndarray, max_size: int) -> np.ndarray:
    """AT = the cluster (Ward on conditional covariances) with the largest DETECT vs the rest."""
    n_items = x.shape[1]
    ccov = _detect.conditional_covariances(x)
    partitions = _detect.ward_clusters(ccov, list(range(2, min(6, n_items) + 1)))
    best: tuple[float, tuple[int, ...]] | None = None
    seen: set[tuple[int, ...]] = set()
    for labels in partitions.values():
        for label in np.unique(labels):
            members = tuple(int(i) for i in np.flatnonzero(labels == label))
            if not (2 <= len(members) <= max_size) or members in seen:
                continue
            seen.add(members)
            split = np.where(np.isin(np.arange(n_items), members), 1, 2)
            value = _detect.detect_indices(ccov, split)["DETECT"][0]
            if best is None or value > best[0]:
                best = (value, members)
    if best is None:
        raise SpecificationError("No assessment subtest of the allowed size could be formed.")
    return np.asarray(best[1], dtype=np.int64)


@renamed_arguments(n_bootstrap="n_replications")
def dimtest(
    data: pd.DataFrame | np.ndarray,
    *,
    rng: np.random.Generator | int,
    assessment_items: Sequence[str] | None = None,
    training_fraction: float = 1 / 3,
    n_replications: int = 100,
    min_group: int = 20,
    max_assessment_size: int | None = None,
) -> DimtestResult:
    r"""DIMTEST: test essential unidimensionality (Stout, 1987; Stout, Froelich & Gao, 2001).

    The items are split into an assessment subtest (AT) and a partitioning subtest (PT). Given
    the PT score, the AT items' conditional covariances are near zero under essential
    unidimensionality and positive when the AT measures a dimension the PT does not;
    :math:`T_L` (Nandakumar & Stout, 1993; :func:`flexpyctt._dimtest.t_l_statistic`) sums their
    standardized group-wise totals. Its bias is estimated by the mean :math:`\bar T_G` of
    :math:`T_L` over ``n_replications`` unidimensional data sets generated from kernel-smoothed
    item response functions of the test sample (Ramsay, 1991, bandwidth :math:`1.1N^{-1/5}`;
    :math:`\theta\sim N(0,1)`), and

    .. math::
        T=\frac{T_L-\bar T_G}{\sqrt{1+1/B}},\qquad p=1-\Phi(T)

    (Stout, Froelich & Gao, 2001). Without ``assessment_items`` the AT is chosen on a random
    ``training_fraction`` of the respondents (Froelich & Habing, 2008, use a separate subsample):
    among the clusters of a Ward clustering of conditional covariances (:func:`exploratory_detect`)
    with 2 to ``max_assessment_size`` items, the one whose split from the rest has the largest
    DETECT; the test then uses the other respondents only. This AT search is in the spirit of
    Froelich & Habing's conditional-covariance selection, not their exact procedure. The test is
    accepted on a simulation study (no reference implementation outside DIMPACK; DESIGN.md
    §7).

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items, complete binary (0/1) responses.
    rng : numpy.random.Generator or int
        Random number generator, or an integer seed (split, tie breaking, bootstrap).
    assessment_items : sequence of str, optional
        The AT items (then all respondents are used for the test; choose them without looking at
        these data, or the test is biased).
    training_fraction : float, default 1/3
        Share of respondents used to select the AT.
    n_replications : int, default 100
        Bootstrap data sets :math:`B`.
    min_group : int, default 20
        Smallest PT-score group used.
    max_assessment_size : int, optional
        Largest AT (default half the items).

    Returns
    -------
    DimtestResult

    Raises
    ------
    SpecificationError
        Non-binary or incomplete data, fewer than 4 items, invalid options, or no usable
        PT-score group; both ``n_replications`` and its former name ``n_bootstrap`` given.

    Warns
    -----
    DeprecationWarning
        ``n_bootstrap`` was passed.

    Notes
    -----
    .. deprecated:: 0.2
        ``n_bootstrap`` is the former name of ``n_replications``. It is still accepted as a
        keyword, with a ``DeprecationWarning``, and will be removed in 0.3.
    """
    generator = as_generator(rng, required=True)
    names, values = _coerce_ordinal(data)
    if np.isnan(values).any() or not np.isin(values, (0.0, 1.0)).all():
        raise SpecificationError("dimtest() needs complete binary (0/1) responses.")
    n_obs, n_items = values.shape
    if n_items < 4:
        raise SpecificationError("dimtest() needs at least 4 items.")
    max_size = n_items // 2 if max_assessment_size is None else int(max_assessment_size)
    if not 2 <= max_size <= n_items - 2:
        raise SpecificationError(
            f"max_assessment_size must be in [2, {n_items - 2}], got {max_assessment_size!r}."
        )
    if not (isinstance(n_replications, (int, np.integer)) and n_replications >= 2):
        raise SpecificationError(
            f"n_replications must be an integer of at least 2, got {n_replications!r}."
        )
    if not (isinstance(min_group, (int, np.integer)) and min_group >= 2):
        raise SpecificationError(f"min_group must be an integer of at least 2, got {min_group!r}.")
    if assessment_items is None:
        if not (0.0 < float(training_fraction) < 1.0):
            raise SpecificationError(
                f"training_fraction must be in (0, 1), got {training_fraction!r}."
            )
        perm = generator.permutation(n_obs)
        n_train = int(np.floor(n_obs * float(training_fraction)))
        if n_train < 2 or n_obs - n_train < 2:
            raise SpecificationError("Too few respondents for the training / test split.")
        train = np.sort(perm[:n_train])
        test = np.sort(perm[n_train:])
        at_idx = _select_assessment_items(values[train], max_size)
    else:
        chosen = list(dict.fromkeys(str(i) for i in assessment_items))
        unknown = [i for i in chosen if i not in names]
        if unknown:
            raise SpecificationError(f"Unknown assessment_items: {unknown}.")
        if not 2 <= len(chosen) <= n_items - 2:
            raise SpecificationError("The AT needs at least 2 items and the PT at least 2.")
        at_idx = np.asarray([names.index(i) for i in chosen], dtype=np.int64)
        train = np.zeros(0, dtype=np.int64)
        test = np.arange(n_obs)
    pt_idx = np.setdiff1d(np.arange(n_items), at_idx)
    x = values[test]
    t_l, n_groups = _dimtest.t_l_statistic(x[:, at_idx], x[:, pt_idx].sum(axis=1), int(min_group))
    if n_groups == 0:
        raise SpecificationError(
            f"No partitioning-score group has at least min_group={min_group} respondents."
        )
    n_test = x.shape[0]
    grid = np.linspace(-4.0, 4.0, 161)
    tie_noise = generator.random(size=(n_test,))
    irfs = _dimtest.kernel_irfs(x, tie_noise, grid, 1.1 * n_test ** (-0.2))
    t_g = []
    for _ in range(int(n_replications)):
        theta = generator.standard_normal(size=(n_test,))
        unif = generator.random(size=(n_test, n_items))
        sim = _dimtest.simulate_from_irfs(irfs, grid, theta, unif)
        value, groups = _dimtest.t_l_statistic(
            sim[:, at_idx], sim[:, pt_idx].sum(axis=1), int(min_group)
        )
        if groups > 0:
            t_g.append(value)
    t_g_arr = np.asarray(t_g)
    statistic = float((t_l - t_g_arr.mean()) / np.sqrt(1.0 + 1.0 / t_g_arr.size))
    return DimtestResult(
        statistic=statistic,
        p_value=float(norm.sf(statistic)),
        t_l=float(t_l),
        t_g=t_g_arr,
        assessment_items=[names[i] for i in at_idx],
        partitioning_items=[names[i] for i in pt_idx],
        n_groups=int(n_groups),
        training_rows=train,
        test_rows=test,
        n_items=int(n_items),
        n_obs=int(n_obs),
    )
