"""Lower bounds to reliability from the item covariance matrix (DESIGN.md §12).

Split-half reliability for a given split (:func:`split_half`), Guttman's six lower bounds
(:func:`guttman_lambda`), with the best, worst and average split-half coefficient, Revelle's
beta (:func:`revelle_beta`), the worst split-half coefficient over splits of any sizes on the
item correlation matrix, and distribution-free standard errors of lambda 1, lambda 2, alpha
and the Spearman-Brown coefficient (:func:`reliability_standard_errors`), Bayesian
estimation of alpha, lambda 2, lambda 6 and omega (:func:`bayesian_reliability`), ten Berge
and Zegers' series of bounds (:func:`ten_berge_mu`), the greatest lower bound
(:func:`greatest_lower_bound`), and hierarchical omega with omega total from a
Schmid-Leiman solution (:func:`hierarchical_omega`). Coefficients alpha and omega of a
one-factor model are in :mod:`flexpyctt.item_analysis`. NumPy / SciPy / pandas only.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import combinations
from math import comb
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import ndtri

from flexpyctt import _efa
from flexpyctt._result import ResultMixin
from flexpyctt._validation import as_generator
from flexpyctt.correlation import polychoric, smooth_correlation
from flexpyctt.dimensionality import (
    _EFA_METHODS,
    _OBLIQUE_ROTATIONS,
    EFAMethod,
    _pearson,
    _rotate,
    _schmid_leiman,
)
from flexpyctt.errors import (
    ConvergenceWarning,
    FlexpycttWarning,
    HeywoodWarning,
    NotPositiveDefiniteWarning,
    SpecificationError,
)
from flexpyctt.item_analysis import (
    _OMEGA_CORRELATIONS,
    MissingRule,
    OmegaCorrelation,
    _apply_missing_rule,
    _check_items,
    _coerce_scores,
    _pairwise_covariance,
)

__all__ = [
    "BayesianReliabilityPrior",
    "BayesianReliabilityResult",
    "GreatestLowerBoundResult",
    "GuttmanResult",
    "HierarchicalOmegaResult",
    "ReliabilitySEResult",
    "RevelleBetaResult",
    "SplitHalfResult",
    "TenBergeMuResult",
    "bayesian_reliability",
    "greatest_lower_bound",
    "guttman_lambda",
    "hierarchical_omega",
    "reliability_standard_errors",
    "revelle_beta",
    "split_half",
    "ten_berge_mu",
]

RevelleMethod = Literal["auto", "exhaustive", "hcsvd"]
"""Searches of :func:`revelle_beta` for the worst split."""

_REVELLE_METHODS = ("auto", "exhaustive", "hcsvd")
_ENUMERATION_CHUNK = 1 << 15
_SPARSE_MAX_ITER = 500
_SPARSE_TOL = 1e-8
_SE_COLUMNS = ["estimate", "se", "lower", "upper"]
_SE_ZERO = 1e-10

BayesianCoefficient = Literal["alpha", "lambda2", "lambda6", "omega"]
"""Coefficients of :func:`bayesian_reliability`."""
CredibleInterval = Literal["hpd", "equal_tailed"]
"""Credible intervals of :func:`bayesian_reliability`."""

_BAYES_COEFFICIENTS = ("alpha", "lambda2", "lambda6", "omega")
_CREDIBLE_INTERVALS = ("hpd", "equal_tailed")
_DRAW_CHUNK = 4096
_RHAT_LIMIT = 1.1
_SCALE_CONDITION = 1e-9

ObliqueRotation = Literal["oblimin", "geomin", "promax"]
"""Rotations of :func:`hierarchical_omega`: the oblique ones of ``factor_rotation()``."""

_GLB_SINGULAR = 1e-13
_GLB_INDEFINITE = 1e-8
_GLB_SUPPORT = 1e-8
_GLB_SHRINK = 0.2
_GLB_CENTRED = 0.25
_GLB_ARMIJO = 1e-4


def _covariance(
    data: pd.DataFrame | np.ndarray, missing: str, what: str
) -> tuple[list[str], np.ndarray, int]:
    """Item names, pairwise-complete covariance matrix and number of respondents used."""
    names, raw = _coerce_scores(data, what=what, min_items=2)
    values = _apply_missing_rule(raw, missing)
    _check_items(names, values)
    cov = _pairwise_covariance(values)
    if not cov.sum() > 0.0:
        raise SpecificationError(
            f"{what}() needs a total score with positive variance; the item covariances sum to "
            f"{cov.sum():.3g}."
        )
    return names, cov, int(values.shape[0])


def _first_half_mask(names: list[str], first_half: Sequence[str] | None) -> np.ndarray:
    """Boolean mask of the items in the first half (default: odd positions)."""
    if first_half is None:
        in_first = np.arange(len(names)) % 2 == 0
    else:
        if isinstance(first_half, str):
            raise SpecificationError("first_half must be a sequence of item names, not a string.")
        chosen = [str(name) for name in first_half]
        unknown = [name for name in chosen if name not in names]
        if unknown:
            raise SpecificationError(f"first_half has unknown items: {unknown}.")
        if len(set(chosen)) != len(chosen):
            raise SpecificationError("first_half names an item more than once.")
        in_first = np.isin(names, chosen)
    if in_first.all() or not in_first.any():
        raise SpecificationError("Each half needs at least one item.")
    out: np.ndarray = in_first
    return out


# --------------------------------------------------------------------------------------------
# Split-half reliability
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitHalfResult(ResultMixin):
    r"""Result of :func:`split_half`.

    Attributes
    ----------
    correlation : float
        Correlation between the two half scores.
    spearman_brown : float
        The correlation stepped up to full length with the Spearman–Brown formula.
    guttman : float
        The Flanagan–Rulon / Guttman coefficient of the split (Guttman's :math:`\\lambda_4`).
    halves : tuple of list of str
        The items of the two halves.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used.
    """

    correlation: float
    spearman_brown: float
    guttman: float
    halves: tuple[list[str], list[str]]
    n_items: int
    n_obs: int


def split_half(
    data: pd.DataFrame | np.ndarray,
    *,
    first_half: Sequence[str] | None = None,
    missing: MissingRule = "pairwise",
) -> SplitHalfResult:
    r"""Split-half reliability of the total score for one split of the items.

    With half scores :math:`A` and :math:`B`, :math:`X=A+B`, and variances and covariance taken
    from the item covariance matrix,

    .. math::
        r_{AB}=\frac{\sigma_{AB}}{\sigma_A\sigma_B},\qquad
        \rho_{SB}=\frac{2r_{AB}}{1+r_{AB}},\qquad
        \lambda_4=\frac{4\sigma_{AB}}{\sigma_X^2}
        =2\Bigl(1-\frac{\sigma_A^2+\sigma_B^2}{\sigma_X^2}\Bigr).

    :math:`\rho_{SB}` (Spearman, 1910; Brown, 1910) assumes halves with equal variances;
    :math:`\lambda_4` (Flanagan, 1937; Rulon, 1939; Guttman, 1945) does not, and
    :math:`\lambda_4\le\rho_{SB}` with equality when :math:`\sigma_A=\sigma_B`. The value
    depends on the split: :func:`guttman_lambda` reports the largest, smallest and average
    :math:`\lambda_4` over the splits into halves.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing.
    first_half : sequence of str, optional
        Items of the first half; the other items form the second. Default: the items in odd
        positions (first, third, ...) against those in even positions.
    missing : {"pairwise", "listwise"}, default "pairwise"
        ``"pairwise"`` uses the pairwise-complete covariance matrix; ``"listwise"`` drops
        incomplete rows first.

    Returns
    -------
    SplitHalfResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an unknown or repeated item in ``first_half``, an empty half, an
        item or half score without variance, or too few respondents.

    References
    ----------
    Brown, W. (1910). Some experimental results in the correlation of mental abilities.
    *British Journal of Psychology, 3*(3), 296–322.

    Guttman, L. (1945). A basis for analyzing test-retest reliability. *Psychometrika, 10*(4),
    255–282.

    Rulon, P. J. (1939). A simplified procedure for determining the reliability of a test by
    split-halves. *Harvard Educational Review, 9*, 99–103.

    Spearman, C. (1910). Correlation calculated from faulty data. *British Journal of
    Psychology, 3*(3), 271–295.
    """
    names, cov, n_obs = _covariance(data, missing, "split_half")
    in_first = _first_half_mask(names, first_half)
    a = in_first.astype(np.float64)
    var_a = float(a @ cov @ a)
    var_b = float((1.0 - a) @ cov @ (1.0 - a))
    cov_ab = float(a @ cov @ (1.0 - a))
    if not (var_a > 0.0 and var_b > 0.0):
        raise SpecificationError("A half score has no variance.")
    r = cov_ab / float(np.sqrt(var_a * var_b))
    return SplitHalfResult(
        correlation=r,
        spearman_brown=2.0 * r / (1.0 + r) if r > -1.0 else float("nan"),
        guttman=4.0 * cov_ab / float(cov.sum()),
        halves=(
            [n for n, first in zip(names, in_first, strict=True) if first],
            [n for n, first in zip(names, in_first, strict=True) if not first],
        ),
        n_items=len(names),
        n_obs=n_obs,
    )


# --------------------------------------------------------------------------------------------
# Guttman's lower bounds
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GuttmanResult(ResultMixin):
    r"""Result of :func:`guttman_lambda`.

    Attributes
    ----------
    lambda1, lambda2, lambda3, lambda4, lambda5, lambda6 : float
        Guttman's lower bounds. ``lambda3`` is coefficient alpha; ``lambda4`` is the largest
        split-half coefficient found; ``lambda6`` is NaN when the covariance matrix is not
        positive definite.
    min_split_half, mean_split_half : float
        Smallest and average split-half coefficient over the splits examined.
    max_split, min_split : tuple of list of str
        The splits with the largest and the smallest coefficient.
    n_splits : int
        Number of splits examined.
    exhaustive : bool
        Whether every split into halves was examined (otherwise a random sample).
    n_items : int
        Number of items.
    n_obs : int
        Respondents used.
    lambda5_prime : float
        psych's :math:`\lambda_5'` (``lambda.5p``), :math:`\lambda_5` with its correction to
        :math:`\lambda_1` multiplied by :math:`k/(k-1)`. **Not a lower bound to reliability**
        (see :func:`guttman_lambda`), and not part of ``lambdas``. NaN in a result that was not
        made by :func:`guttman_lambda`.
    """

    lambda1: float
    lambda2: float
    lambda3: float
    lambda4: float
    lambda5: float
    lambda6: float
    min_split_half: float
    mean_split_half: float
    max_split: tuple[list[str], list[str]]
    min_split: tuple[list[str], list[str]]
    n_splits: int
    exhaustive: bool
    n_items: int
    n_obs: int
    lambda5_prime: float = float("nan")

    @property
    def lambdas(self) -> pd.Series:
        """The six lower bounds as a Series indexed ``lambda1`` ... ``lambda6``."""
        labels = [f"lambda{i}" for i in range(1, 7)]
        return pd.Series([getattr(self, label) for label in labels], index=labels, name="value")


def _half_indicators(
    n_items: int, max_splits: int, rng: np.random.Generator | int | None
) -> tuple[np.ndarray, bool]:
    """0 / 1 rows marking the first half of each split into halves of ``n_items // 2`` items.

    Every distinct split once when there are at most ``max_splits`` (for an even number of
    items the first item is kept in the first half, as a split and its mirror image are the
    same); otherwise ``max_splits`` random splits.
    """
    half = n_items // 2
    even = n_items % 2 == 0
    count = comb(n_items - 1, half - 1) if even else comb(n_items, half)
    if count <= max_splits:
        if even:
            rest = np.array(list(combinations(range(1, n_items), half - 1)), dtype=np.intp)
            index = np.column_stack([np.zeros(count, dtype=np.intp), rest.reshape(count, half - 1)])
        else:
            index = np.array(list(combinations(range(n_items), half)), dtype=np.intp)
        exhaustive = True
    else:
        generator = as_generator(rng)
        index = np.argsort(generator.random((max_splits, n_items)), axis=1)[:, :half]
        exhaustive = False
    indicators = np.zeros((index.shape[0], n_items))
    np.put_along_axis(indicators, index, 1.0, axis=1)
    return indicators, exhaustive


def guttman_lambda(
    data: pd.DataFrame | np.ndarray,
    *,
    missing: MissingRule = "pairwise",
    max_splits: int = 100_000,
    rng: np.random.Generator | int | None = None,
) -> GuttmanResult:
    r"""Guttman's (1945) six lower bounds to the reliability of the total score.

    With :math:`k` items, item covariance matrix :math:`C` and
    :math:`\sigma_X^2=\mathbf 1^\top C\mathbf 1`,

    .. math::
        \lambda_1&=1-\frac{\operatorname{tr}C}{\sigma_X^2},&
        \lambda_2&=\lambda_1+\frac{\sqrt{\frac{k}{k-1}\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},&
        \lambda_3&=\frac{k}{k-1}\lambda_1,\\
        \lambda_4&=\max_{(A,B)}\frac{4\sigma_{AB}}{\sigma_X^2},&
        \lambda_5&=\lambda_1+\frac{2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},&
        \lambda_6&=1-\frac{\sum_je_j^2}{\sigma_X^2},

    where :math:`e_j^2=1/(C^{-1})_{jj}` is the residual variance of item :math:`j` regressed on
    the other items and the maximum for :math:`\lambda_4` is over the splits of the items into
    halves of :math:`\lfloor k/2\rfloor` and :math:`\lceil k/2\rceil` items. :math:`\lambda_3`
    is coefficient alpha, and :math:`\lambda_1<\lambda_3\le\lambda_2`. Each is a lower bound to
    the reliability in the population; in a sample the maximized :math:`\lambda_4` capitalizes
    on chance and can overestimate it, the more so with many items and few respondents
    (ten Berge & Sočan, 2004). The smallest and the average split-half coefficient are also
    returned; with halves of equal size the average over all splits is close to alpha.

    When there are more than ``max_splits`` distinct splits (20 items have 92,378; 22 have
    352,716), ``max_splits`` random splits are examined: ``lambda4`` is then the largest
    coefficient found, a value not above the true maximum, and ``exhaustive`` is ``False``.
    psych: ``splitHalf(covar = TRUE)`` (``alpha``, ``lambda2``, ``lambda6``, ``maxrb``,
    ``minrb``, ``meanr``) and ``guttman()`` (on the correlation matrix).

    The result also carries psych's modification of :math:`\lambda_5` (``lambda.5p`` of
    ``guttman()``),

    .. math::
        \lambda_5'=\lambda_1+\frac{k}{k-1}\,
        \frac{2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},

    as ``lambda5_prime``. It is **not** a lower bound to reliability: nothing in Guttman's proof
    of :math:`\lambda_5` allows the factor :math:`k/(k-1)`, and for :math:`k` parallel items with
    reliability 1 it equals :math:`(k-1)/k+2/(k\sqrt{k-1})`, which is 1.5 for two items and
    1.039 for four. It can exceed the greatest lower bound (:func:`greatest_lower_bound`). It is
    reported because psych reports it; it is not Guttman's and is not in ``lambdas``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing.
    missing : {"pairwise", "listwise"}, default "pairwise"
        ``"pairwise"`` uses the pairwise-complete covariance matrix; ``"listwise"`` drops
        incomplete rows first.
    max_splits : int, default 100000
        Largest number of splits to examine.
    rng : numpy.random.Generator or int, optional
        Random number generator, or an integer seed, used only when the splits are sampled.

    Returns
    -------
    GuttmanResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an item without variance, a total score without variance, too few
        respondents, or ``max_splits`` below 1.

    Warns
    -----
    NotPositiveDefiniteWarning
        If the covariance matrix is not positive definite or is numerically singular
        (possible with pairwise-complete covariances or linearly dependent items);
        ``lambda6`` is then NaN.

    References
    ----------
    Guttman, L. (1945). A basis for analyzing test-retest reliability. *Psychometrika, 10*(4),
    255–282.

    ten Berge, J. M. F., & Sočan, G. (2004). The greatest lower bound to the reliability of a
    test and the hypothesis of unidimensionality. *Psychometrika, 69*(4), 613–625.
    """
    if max_splits < 1:
        raise SpecificationError(f"max_splits must be at least 1, got {max_splits}.")
    names, cov, n_obs = _covariance(data, missing, "guttman_lambda")
    k = len(names)
    total = float(cov.sum())
    off = cov - np.diag(np.diag(cov))
    lambda1 = 1.0 - float(np.trace(cov)) / total
    lambda2 = lambda1 + float(np.sqrt(k / (k - 1) * np.sum(off**2))) / total
    correction5 = 2.0 * float(np.sqrt(np.max(np.sum(off**2, axis=0)))) / total
    lambda5 = lambda1 + correction5
    eigenvalues = np.linalg.eigvalsh(cov)
    if eigenvalues[0] <= 1e-10 * eigenvalues[-1]:
        warnings.warn(
            "The item covariance matrix is not positive definite; lambda6 is not computed.",
            NotPositiveDefiniteWarning,
            stacklevel=2,
        )
        lambda6 = float("nan")
    else:
        lambda6 = 1.0 - float(np.sum(1.0 / np.diag(np.linalg.inv(cov)))) / total

    indicators, exhaustive = _half_indicators(k, max_splits, rng)
    projected = indicators @ cov
    coefficient = 4.0 * (projected.sum(axis=1) - np.sum(projected * indicators, axis=1)) / total
    best, worst = int(np.argmax(coefficient)), int(np.argmin(coefficient))

    def halves(row: int) -> tuple[list[str], list[str]]:
        first = indicators[row] == 1.0
        return (
            [n for n, f in zip(names, first, strict=True) if f],
            [n for n, f in zip(names, first, strict=True) if not f],
        )

    return GuttmanResult(
        lambda1=lambda1,
        lambda2=lambda2,
        lambda3=k / (k - 1) * lambda1,
        lambda4=float(coefficient[best]),
        lambda5=lambda5,
        lambda6=lambda6,
        min_split_half=float(coefficient[worst]),
        mean_split_half=float(coefficient.mean()),
        max_split=halves(best),
        min_split=halves(worst),
        n_splits=int(coefficient.size),
        exhaustive=exhaustive,
        n_items=k,
        n_obs=n_obs,
        lambda5_prime=lambda1 + k / (k - 1) * correction5,
    )


# --------------------------------------------------------------------------------------------
# Revelle's beta
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RevelleBetaResult(ResultMixin):
    """Result of :func:`revelle_beta`.

    Attributes
    ----------
    beta : float
        Revelle's beta: the smallest split coefficient found. It is beta itself when
        ``exhaustive`` is ``True`` and otherwise a value not below it.
    split : tuple of list of str
        The two item sets of the split with the smallest coefficient (the worst split); the
        first holds the first item.
    between_correlation : float
        Mean absolute correlation between the items of the two sets of that split.
    mean_correlation : float
        Mean absolute entry of the item correlation matrix, its unit diagonal included.
    n_splits : int
        Number of splits evaluated (with the HC-SVD search, candidate splits, some of which
        can be the same split).
    exhaustive : bool
        Whether every split of the items into two non-empty sets was examined.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used.
    """

    beta: float
    split: tuple[list[str], list[str]]
    between_correlation: float
    mean_correlation: float
    n_splits: int
    exhaustive: bool
    n_items: int
    n_obs: int


def _between_mean(abs_corr: np.ndarray, indicators: np.ndarray) -> np.ndarray:
    """Mean of ``abs_corr`` between the two item sets of each split (0 / 1 rows)."""
    projected = indicators @ abs_corr
    between = projected.sum(axis=1) - np.sum(projected * indicators, axis=1)
    size = indicators.sum(axis=1)
    out: np.ndarray = between / (size * (abs_corr.shape[0] - size))
    return out


def _worst_split_exhaustive(abs_corr: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Smallest between-set mean over all ``2**(p - 1) - 1`` splits, in chunks.

    The first item stays in the first set, as a split and its mirror image are the same.
    """
    p = abs_corr.shape[0]
    count = 2 ** (p - 1) - 1
    shifts = np.arange(p - 1, dtype=np.int64)
    best, best_row = np.inf, np.zeros(p, dtype=bool)
    for start in range(0, count, _ENUMERATION_CHUNK):
        codes = np.arange(start, min(start + _ENUMERATION_CHUNK, count), dtype=np.int64)
        indicators = np.ones((codes.size, p))
        indicators[:, 1:] = (codes[:, None] >> shifts) & 1
        values = _between_mean(abs_corr, indicators)
        row = int(np.argmin(values))
        if values[row] < best:
            best, best_row = float(values[row]), indicators[row] == 1.0
    return best, best_row, count


def _worst_split_hcsvd(
    corr: np.ndarray, abs_corr: np.ndarray, hadamard_power: int
) -> tuple[float, np.ndarray, int]:
    r"""Smallest between-set mean over the HC-SVD candidate splits (Bauer, 2025, 2026).

    For each of the first :math:`p-1` eigenpairs :math:`(l_k,\mathbf v_k)` of
    :math:`M=R^{\circ h}` and each :math:`s=1,\dots,p-1`, a sparse approximation of
    :math:`\mathbf v_k` with :math:`s` zero components is computed on the residual matrix
    :math:`M_k=M-\sum_{m<k}l_m\mathbf v_m\mathbf v_m^\top` by the rank-one iteration of Shen
    and Huang (2008) with soft thresholding, started at :math:`\mathbf u=\mathbf v_k`:

    .. math::
        \tilde{\mathbf v}=\operatorname{sign}(\mathbf z)\,(\lvert\mathbf z\rvert-\lambda_s)_+,
        \quad\mathbf z=M_k^\top\mathbf u,\qquad
        \mathbf u\leftarrow\frac{M_k\tilde{\mathbf v}}{\lVert M_k\tilde{\mathbf v}\rVert_2},

    with :math:`\lambda_s` the :math:`s`-th smallest :math:`\lvert z_j\rvert`. The zero against
    non-zero components of :math:`\tilde{\mathbf v}` give a candidate split. The patterns of
    all iterations are evaluated, not only the last, and the best candidate is then improved
    by moving one item at a time to the other set while that lowers the between-set mean.
    """
    p = corr.shape[0]
    base = corr**hadamard_power
    eigenvalues, eigenvectors = np.linalg.eigh(base)
    order = np.argsort(-np.abs(eigenvalues))
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    rank = np.arange(p - 1)
    best, best_row, examined = np.inf, np.zeros(p, dtype=bool), 0
    residual = base.copy()
    for k in range(p - 1):
        left = np.tile(eigenvectors[:, [k]], (1, p - 1))  # column s - 1: s zero components
        active = rank.copy()
        previous = np.zeros((p - 1, p), dtype=bool)
        for _ in range(_SPARSE_MAX_ITER):
            scores = residual.T @ left[:, active]
            size = np.abs(scores)
            threshold = np.sort(size, axis=0)[active, np.arange(active.size)]
            sparse = np.sign(scores) * np.maximum(size - threshold, 0.0)
            pattern = (sparse != 0.0).T
            n_nonzero = pattern.sum(axis=1)
            new = (pattern != previous[active]).any(axis=1) & (n_nonzero > 0) & (n_nonzero < p)
            previous[active] = pattern
            if new.any():
                candidates = pattern[new]
                values = _between_mean(abs_corr, candidates.astype(np.float64))
                examined += int(values.size)
                row = int(np.argmin(values))
                if values[row] < best:
                    best, best_row = float(values[row]), candidates[row]
            image = residual @ sparse
            norm = np.linalg.norm(image, axis=0)
            alive = norm > 0.0
            updated = image[:, alive] / norm[alive]
            moving = np.abs(updated - left[:, active[alive]]).max(axis=0) >= _SPARSE_TOL
            left[:, active[alive]] = updated
            active = active[alive][moving]
            if active.size == 0:
                break
        residual = residual - eigenvalues[k] * np.outer(eigenvectors[:, k], eigenvectors[:, k])

    # Single-item moves: a descent on the criterion itself from the best candidate.
    everyone = np.arange(p)
    while True:
        moves = np.tile(best_row, (p, 1))
        moves[everyone, everyone] ^= True
        n_first = moves.sum(axis=1)
        allowed = (n_first > 0) & (n_first < p)
        if not allowed.any():
            break
        values = _between_mean(abs_corr, moves[allowed].astype(np.float64))
        examined += int(values.size)
        row = int(np.argmin(values))
        if not values[row] < best:
            break
        best, best_row = float(values[row]), moves[allowed][row]
    return best, best_row, examined


def revelle_beta(
    data: pd.DataFrame | np.ndarray,
    *,
    missing: MissingRule = "pairwise",
    method: RevelleMethod = "auto",
    max_splits: int = 10_000_000,
    hadamard_power: int = 2,
) -> RevelleBetaResult:
    r"""Revelle's (1979) beta, the worst split-half coefficient, after Bauer (2026).

    With :math:`p` items, item correlation matrix :math:`R` and a split of the items into sets
    :math:`j` and :math:`j'` of :math:`p_j` and :math:`p_{j'}` items (any sizes,
    :math:`p_j+p_{j'}=p`), with :math:`R_{jj'}` the correlations between the two sets and
    :math:`\lVert A\rVert_{1,1}=\sum_k\sum_l\lvert a_{kl}\rvert`,

    .. math::
        \beta=\min_{(j,j')}
        \frac{\lVert R_{jj'}\rVert_{1,1}/(p_jp_{j'})}{\lVert R\rVert_{1,1}/p^2}

    (Bauer, 2026, eqs. 2–3): the mean absolute correlation between the two sets over the mean
    absolute entry of the whole matrix, minimized over all :math:`2^{p-1}-1` splits. When the
    two sets have :math:`p/2` items each and no correlation is negative, the coefficient of a
    split is the Flanagan–Rulon coefficient :math:`4\sigma_{AB}/\sigma_X^2` of the
    standardized items, and when all correlations are equal beta is the standardized alpha,
    :math:`pr/(1+(p-1)r)`. A low beta next to a high alpha says that the items fall into
    clusters that are only weakly related: beta is read as the saturation of the total score
    with a general factor (Revelle, 1979; Revelle & Zinbarg, 2009).

    This is not ``guttman_lambda().min_split_half``, which is the smallest
    :math:`4\sigma_{AB}/\sigma_X^2` over the splits into halves of equal size on the
    covariance matrix (psych's ``splitHalf()$minrb``). Beta is defined on the correlation
    matrix, so it is the coefficient of the standardized items, and the two sets of the worst
    split can have any sizes. Because the definition uses absolute correlations, a
    reverse-keyed item need not be rescored: reversing an item changes neither beta nor the
    worst split, and negative correlations count with their size.

    **Search.** ``method="exhaustive"`` evaluates every split, so ``beta`` is exact.
    ``method="hcsvd"`` evaluates the candidate splits of HC-SVD (Bauer, 2025, 2026): finding the
    worst split is divisive clustering with average linkage, and the zero against non-zero
    components of sparse approximations of the eigenvectors of :math:`R^{\circ h}` (the
    element-wise power, ``hadamard_power``), each with :math:`s=1,\dots,p-1` zero components
    (Shen & Huang, 2008), give on the order of :math:`(p-1)^2` candidates. The best candidate
    is then improved by moving single items between the two sets. The HC-SVD candidates are
    guaranteed to contain the worst split only under a condition on the correlations between
    its two sets (Bauer, 2026, Theorem 2.2), which cannot be checked without knowing that
    split; in general the value returned is an **upper bound** of beta, usually equal or close
    to it, and ``exhaustive`` is ``False``. ``method="auto"`` is exhaustive when there are at
    most ``max_splits`` splits (24 items have 8,388,607) and HC-SVD otherwise.
    blox: ``bd.approx()`` with ``hc.beta()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing.
    missing : {"pairwise", "listwise"}, default "pairwise"
        ``"pairwise"`` uses the pairwise-complete covariance matrix, scaled to correlations;
        ``"listwise"`` drops incomplete rows first.
    method : {"auto", "exhaustive", "hcsvd"}, default "auto"
        How the worst split is searched for.
    max_splits : int, default 10000000
        Largest number of splits to enumerate. ``"auto"`` switches to HC-SVD above it;
        ``"exhaustive"`` raises.
    hadamard_power : int, default 2
        Element-wise power of the correlation matrix whose sparse eigenvectors give the HC-SVD
        candidates. The coefficient itself is always computed from the correlations.

    Returns
    -------
    RevelleBetaResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an item without variance, too few respondents, an unknown
        ``method``, ``max_splits`` or ``hadamard_power`` below 1, or ``method="exhaustive"``
        with more than ``max_splits`` splits.

    References
    ----------
    Bauer, J. O. (2025). Divisive hierarchical clustering using block diagonal matrix
    approximations. arXiv:2308.06820.

    Bauer, J. O. (2026). Revelle's beta: The wait is over—computation becomes possible.
    *Psychometrika, 91*, 1348–1360.

    Revelle, W. (1979). Hierarchical cluster analysis and the internal structure of tests.
    *Multivariate Behavioral Research, 14*(1), 57–74.

    Revelle, W., & Zinbarg, R. E. (2009). Coefficients alpha, beta, omega, and the glb:
    Comments on Sijtsma. *Psychometrika, 74*(1), 145–154.

    Shen, H., & Huang, J. Z. (2008). Sparse principal component analysis via regularized low
    rank matrix approximation. *Journal of Multivariate Analysis, 99*(6), 1015–1034.
    """
    if method not in _REVELLE_METHODS:
        raise SpecificationError(f"method must be one of {_REVELLE_METHODS}, got {method!r}.")
    if max_splits < 1:
        raise SpecificationError(f"max_splits must be at least 1, got {max_splits}.")
    if hadamard_power < 1:
        raise SpecificationError(f"hadamard_power must be at least 1, got {hadamard_power}.")
    names, raw = _coerce_scores(data, what="revelle_beta", min_items=2)
    values = _apply_missing_rule(raw, missing)
    _check_items(names, values)
    cov = _pairwise_covariance(values)
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    abs_corr = np.abs(corr)
    p = len(names)

    count = 2 ** (p - 1) - 1
    if method == "exhaustive" and count > max_splits:
        raise SpecificationError(
            f'method="exhaustive" would enumerate {count} splits of {p} items, more than '
            f'max_splits={max_splits}; raise max_splits or use method="hcsvd".'
        )
    exhaustive = method == "exhaustive" or (method == "auto" and count <= max_splits)
    if exhaustive:
        between, first, n_splits = _worst_split_exhaustive(abs_corr)
    else:
        between, first, n_splits = _worst_split_hcsvd(corr, abs_corr, hadamard_power)
    if not first[0]:
        first = ~first
    mean_correlation = float(abs_corr.mean())
    return RevelleBetaResult(
        beta=between / mean_correlation,
        split=(
            [n for n, f in zip(names, first, strict=True) if f],
            [n for n, f in zip(names, first, strict=True) if not f],
        ),
        between_correlation=between,
        mean_correlation=mean_correlation,
        n_splits=n_splits,
        exhaustive=exhaustive,
        n_items=p,
        n_obs=int(values.shape[0]),
    )


# --------------------------------------------------------------------------------------------
# Distribution-free standard errors
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReliabilitySEResult(ResultMixin):
    r"""Result of :func:`reliability_standard_errors`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per coefficient (``lambda1``, ``lambda2``, ``alpha``, ``spearman_brown``) with
        the columns ``estimate``, ``se``, ``lower`` and ``upper``. ``alpha`` is Guttman's
        :math:`\lambda_3`; ``spearman_brown`` is the split-half coefficient of ``halves``.
    item_rest : pandas.DataFrame
        One row per item with the same columns: the correlation of the item with the sum of the
        other items (the corrected item-total correlation).
    alpha_if_deleted : pandas.DataFrame
        One row per item with the same columns: coefficient alpha of the other items (NaN with
        two items).
    halves : tuple of list of str
        The items of the two halves behind ``spearman_brown``.
    confidence_level : float
        Level of the Wald intervals.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used (complete rows).
    """

    table: pd.DataFrame
    item_rest: pd.DataFrame
    alpha_if_deleted: pd.DataFrame
    halves: tuple[list[str], list[str]]
    confidence_level: float
    n_items: int
    n_obs: int


def _delta_variance(influence: np.ndarray) -> float:
    r""":math:`\sum_ne_n^2-(\sum_ne_n)^2/N` (van der Ark, 2025, eq. 13, per respondent)."""
    if not np.all(np.isfinite(influence)):
        return float("nan")
    variance = float(influence @ influence) - float(influence.sum()) ** 2 / influence.shape[0]
    return variance if variance > 0.0 else 0.0


def _lambda1_terms(centred: np.ndarray) -> tuple[float, np.ndarray]:
    r""":math:`\hat\lambda_1` and its per-respondent terms :math:`e_n` from centred scores."""
    n = centred.shape[0]
    total = centred.sum(axis=1)
    squares = np.sum(centred * centred, axis=1)
    trace = float(squares.sum()) / (n - 1)
    variance = float(total @ total) / (n - 1)
    if not variance > 0.0:
        return float("nan"), np.full(n, np.nan)
    terms = (trace / variance**2 * total**2 - squares / variance) / (n - 1)
    return 1.0 - trace / variance, terms


def _lambda2_terms(centred: np.ndarray) -> tuple[float, np.ndarray]:
    r""":math:`\hat\lambda_2` and its per-respondent terms :math:`e_n` from centred scores.

    The terms are NaN when no covariance between items differs from 0: the square root is then
    not differentiable.
    """
    n, k = centred.shape
    lambda1, terms1 = _lambda1_terms(centred)
    cov = centred.T @ centred / (n - 1)
    off = cov - np.diag(np.diag(cov))
    total = centred.sum(axis=1)
    variance = float(total @ total) / (n - 1)
    root = float(np.sqrt(k / (k - 1) * np.sum(off**2)))
    estimate = lambda1 + root / variance
    if not root > 0.0:
        return estimate, np.full(n, np.nan)
    quadratic = np.einsum("ni,ij,nj->n", centred, off, centred)
    terms2 = (k / (k - 1) * quadratic / (root * variance) - root * total**2 / variance**2) / (n - 1)
    return estimate, terms1 + terms2


def _correlation_terms(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    r"""Correlation of two centred scores and its :math:`e_n` (van der Ark, 2025, eq. 23).

    Written with :math:`K/C_{XY}=1/(S_XS_Y)`, so that a covariance of 0 needs no special case.
    """
    n = x.shape[0]
    var_x, var_y = float(x @ x) / (n - 1), float(y @ y) / (n - 1)
    if not (var_x > 0.0 and var_y > 0.0):
        return float("nan"), np.full(n, np.nan)
    r = float(x @ y) / (n - 1) / float(np.sqrt(var_x * var_y))
    terms = (
        x * y / float(np.sqrt(var_x * var_y))
        - r * x * x / (2.0 * var_x)
        - r * y * y / (2.0 * var_y)
    ) / (n - 1)
    return r, terms


def _se_rows(
    estimates: list[float], terms: list[np.ndarray], z: float, index: pd.Index
) -> pd.DataFrame:
    """``estimate``, ``se``, ``lower``, ``upper`` rows; an SE below ``_SE_ZERO`` is 0."""
    rows = []
    for estimate, influence in zip(estimates, terms, strict=True):
        se = float(np.sqrt(_delta_variance(influence))) if np.isfinite(estimate) else float("nan")
        if se < _SE_ZERO:
            se = 0.0
        rows.append((estimate, se, estimate - z * se, estimate + z * se))
    return pd.DataFrame(rows, index=index, columns=_SE_COLUMNS)


def reliability_standard_errors(
    data: pd.DataFrame | np.ndarray,
    *,
    first_half: Sequence[str] | None = None,
    missing: Literal["listwise"] = "listwise",
    confidence_level: float = 0.95,
) -> ReliabilitySEResult:
    r"""Distribution-free standard errors of four reliability coefficients (van der Ark, 2025).

    The coefficients are Guttman's :math:`\lambda_1` and :math:`\lambda_2`, coefficient alpha
    (:math:`\lambda_3`) and the Spearman–Brown split-half coefficient, with the item-rest
    correlation and alpha-if-deleted of each item.

    The frequencies :math:`\mathbf n` of the observed response patterns are taken to be
    multinomial, and nothing else is assumed (no normality, no ANOVA model). For a coefficient
    :math:`\hat\theta=g(\mathbf n)` with Jacobian :math:`G`, the delta method gives
    :math:`\widehat{\operatorname{Var}}(\hat\theta)=G\bigl(D(\mathbf n)-\mathbf n\mathbf n^\top
    /N\bigr)G^\top` (van der Ark, 2025, eq. 11). Written per respondent, with
    :math:`\mathbf z_n` the centred item scores of respondent :math:`n`, :math:`C` the
    covariance matrix (divisor :math:`N-1`) and :math:`\Gamma=\partial g/\partial C`,

    .. math::
        \widehat{\mathrm{SE}}(\hat\theta)=\sqrt{\sum_ne_n^2-\frac1N\Bigl(\sum_ne_n\Bigr)^2},
        \qquad e_n=\frac{\mathbf z_n^\top\Gamma\,\mathbf z_n-\operatorname{tr}(\Gamma C)}{N-1}.

    The four coefficients do not change when :math:`C` is multiplied by a constant, so
    :math:`\operatorname{tr}(\Gamma C)=0=\sum_ne_n`. With :math:`k` items,
    :math:`t=\operatorname{tr}C`, :math:`\sigma_X^2=\mathbf 1^\top C\mathbf 1`, :math:`C^*` the
    matrix :math:`C` with a zero diagonal and
    :math:`q=\sqrt{\tfrac{k}{k-1}\sum_{i\ne j}c_{ij}^2}`,

    .. math::
        \Gamma_{\lambda_1}&=\frac{t}{\sigma_X^4}\mathbf 1\mathbf 1^\top-\frac{1}{\sigma_X^2}I,
        \qquad \Gamma_{\alpha}=\frac{k}{k-1}\Gamma_{\lambda_1},\\
        \Gamma_{\lambda_2}&=\Gamma_{\lambda_1}+\frac{k}{k-1}\frac{C^*}{q\,\sigma_X^2}
        -\frac{q}{\sigma_X^4}\mathbf 1\mathbf 1^\top

    (eqs. 25-27 and appendices G and H). For the half scores :math:`A` and :math:`B` with
    correlation :math:`r` (eqs. 23-24, centred scores :math:`a_n`, :math:`b_n`),

    .. math::
        e_n^{(r)}=\frac{1}{N-1}\Bigl(\frac{a_nb_n}{S_AS_B}-\frac{r\,a_n^2}{2S_A^2}
        -\frac{r\,b_n^2}{2S_B^2}\Bigr),\qquad
        e_n^{(\rho_{SB})}=\frac{2}{(1+r)^2}\,e_n^{(r)},\qquad\rho_{SB}=\frac{2r}{1+r}.

    The item-rest correlation of item :math:`j` uses :math:`e_n^{(r)}` with the item and the sum
    of the other items; alpha if the item is deleted uses :math:`\Gamma_\alpha` of the other
    items. The interval is the Wald interval
    :math:`\hat\theta\pm z_{1-\gamma/2}\widehat{\mathrm{SE}}`; it is not cut off at 1.

    The estimates are those of :func:`guttman_lambda`, :func:`coefficient_alpha`,
    :func:`split_half` and :func:`item_analysis` on complete data. Feldt's interval in
    :func:`coefficient_alpha` assumes the ANOVA model behind alpha (and normal scores); this
    one does not, and in the simulations of van der Ark (2025, Table 7) it kept the nominal
    coverage where Feldt's interval was too wide. Both are large-sample results: near the
    boundary of the parameter space (a coefficient close to 1, items almost without variance)
    or with few respondents the Wald interval covers less often than its level.
    :math:`\lambda_4`, :math:`\lambda_5`, :math:`\lambda_6` and Revelle's beta take a maximum
    or minimum over the data, which the delta method does not allow, so they have no standard
    error here.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing. At least two items.
    first_half : sequence of str, optional
        Items of the first half of the split-half coefficient; the other items form the second.
        Default: the items in odd positions against those in even positions.
    missing : {"listwise"}, default "listwise"
        Only complete rows are used: the standard errors are derived for the frequencies of
        complete response patterns, so there is no pairwise-complete version.
    confidence_level : float, default 0.95
        Level of the Wald intervals, in (0, 1).

    Returns
    -------
    ReliabilitySEResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an item, half score or total score without variance, too few
        complete rows, a ``first_half`` that is not a proper subset of the items, ``missing``
        other than ``"listwise"``, or ``confidence_level`` outside (0, 1).

    Warns
    -----
    FlexpycttWarning
        If a standard error is 0 or not defined. It is 0 when the estimate does not vary under
        the estimated distribution (for example two halves that correlate 1), and NaN when the
        coefficient is not differentiable at the data: a half-score correlation of -1,
        :math:`\lambda_2` when every covariance between items is 0, or a rest score without
        variance.

    References
    ----------
    van der Ark, L. A. (2025). Standard errors for reliability coefficients. *Psychometrika,
    90*(5), 1679–1704. https://doi.org/10.1017/psy.2025.10050
    """
    what = "reliability_standard_errors"
    if missing != "listwise":
        raise SpecificationError(
            f'{what}() uses complete rows only (missing="listwise"), got {missing!r}: the '
            "standard errors are derived for complete response patterns."
        )
    if not (0.0 < confidence_level < 1.0):
        raise SpecificationError(f"confidence_level must be in (0, 1), got {confidence_level!r}.")
    names, raw = _coerce_scores(data, what=what, min_items=2)
    values = _apply_missing_rule(raw, "listwise")
    _check_items(names, values)
    in_first = _first_half_mask(names, first_half)
    n, k = values.shape
    centred = values - values.mean(axis=0)
    total = centred.sum(axis=1)
    if not float(total @ total) > 0.0:
        raise SpecificationError(f"{what}() needs a total score with positive variance.")
    z = float(ndtri(0.5 + confidence_level / 2.0))

    lambda1, terms1 = _lambda1_terms(centred)
    lambda2, terms2 = _lambda2_terms(centred)
    half_a = centred[:, in_first].sum(axis=1)
    r, terms_r = _correlation_terms(half_a, total - half_a)
    if np.isnan(r):
        raise SpecificationError("A half score has no variance.")
    if 1.0 + r > _SE_ZERO:
        spearman_brown, terms_sb = 2.0 * r / (1.0 + r), 2.0 / (1.0 + r) ** 2 * terms_r
    else:
        spearman_brown, terms_sb = float("nan"), np.full(n, np.nan)
    scale = k / (k - 1)
    table = _se_rows(
        [lambda1, lambda2, scale * lambda1, spearman_brown],
        [terms1, terms2, scale * terms1, terms_sb],
        z,
        pd.Index(["lambda1", "lambda2", "alpha", "spearman_brown"], name="coefficient"),
    )

    items = pd.Index(names, name="item")
    rest = [_correlation_terms(centred[:, j], total - centred[:, j]) for j in range(k)]
    item_rest = _se_rows([e for e, _ in rest], [t for _, t in rest], z, items)
    if k > 2:
        deleted = [_lambda1_terms(np.delete(centred, j, axis=1)) for j in range(k)]
        shrink = (k - 1) / (k - 2)
        alpha_if_deleted = _se_rows(
            [shrink * e for e, _ in deleted], [shrink * t for _, t in deleted], z, items
        )
    else:
        alpha_if_deleted = pd.DataFrame(np.nan, index=items, columns=_SE_COLUMNS)

    frames = {"": table, "item_rest of ": item_rest}
    if k > 2:
        frames["alpha_if_deleted of "] = alpha_if_deleted
    flagged = [
        f"{prefix}{label}"
        for prefix, frame in frames.items()
        for label, se in frame["se"].items()
        if not se > 0.0
    ]
    if flagged:
        warnings.warn(
            "A standard error is 0 or not defined (the estimate is on the boundary of the "
            "parameter space, or the coefficient is not differentiable at the data): "
            + ", ".join(flagged)
            + ".",
            FlexpycttWarning,
            stacklevel=2,
        )
    return ReliabilitySEResult(
        table=table,
        item_rest=item_rest,
        alpha_if_deleted=alpha_if_deleted,
        halves=(
            [name for name, first in zip(names, in_first, strict=True) if first],
            [name for name, first in zip(names, in_first, strict=True) if not first],
        ),
        confidence_level=float(confidence_level),
        n_items=k,
        n_obs=int(n),
    )


# --------------------------------------------------------------------------------------------
# Bayesian estimation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BayesianReliabilityPrior:
    r"""Prior distributions of :func:`bayesian_reliability` (Pfadt et al., 2022).

    The defaults are those of the paper. The priors are on the scale of the item scores.

    Attributes
    ----------
    covariance_scale : float or numpy.ndarray, default 1e-10
        Scale matrix :math:`\Psi` of the inverse Wishart prior of the item covariance matrix;
        a number :math:`c` means :math:`cI_k`. The default is the paper's
        :math:`(\kappa_0^{-1}I_k)^{-1}`.
    covariance_df : float, optional
        Its degrees of freedom :math:`\nu_0`, above :math:`k-1`. Default: the number of items
        :math:`k`.
    mean : float or numpy.ndarray, default 0.0
        Prior means :math:`\boldsymbol\mu_0` of the items (a number, or one value per item).
    mean_precision : float, default 1e-10
        :math:`\kappa_0`, the weight of the prior means in units of respondents.
    factor_scale : float, optional
        Scale :math:`R_0` of the inverse Wishart prior of the factor variance. Default:
        :math:`k`.
    factor_df : float, optional
        Its degrees of freedom :math:`p_0`. Default: :math:`k+2`.
    residual_shape, residual_rate : float, default 2.0 and 1.0
        Shape :math:`\alpha_0` and rate :math:`\beta_0` of the gamma prior of the residual
        precisions :math:`\psi_j^{-1}`.
    loading_mean : float or numpy.ndarray, default 0.0
        Prior mean :math:`\lambda_0` of the loadings (a number, or one value per item). A
        value other than 0 removes the symmetry between the two signs of the factor: the
        posterior distribution of omega can then have two modes, and a chain stays in the one
        it starts near.
    loading_scale : float, default 1.0
        :math:`h_0`: the prior variance of loading :math:`j` is :math:`\psi_jh_0`.
    """

    covariance_scale: float | np.ndarray = 1e-10
    covariance_df: float | None = None
    mean: float | np.ndarray = 0.0
    mean_precision: float = 1e-10
    factor_scale: float | None = None
    factor_df: float | None = None
    residual_shape: float = 2.0
    residual_rate: float = 1.0
    loading_mean: float | np.ndarray = 0.0
    loading_scale: float = 1.0


@dataclass(frozen=True)
class BayesianReliabilityResult(ResultMixin):
    r"""Result of :func:`bayesian_reliability`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per coefficient with the posterior ``mean``, ``median`` and standard deviation
        (``sd``) and the limits ``lower`` and ``upper`` of the credible interval.
    diagnostics : pandas.DataFrame
        One row per coefficient: split-:math:`\hat R` (``rhat``), the effective sample size
        (``ess``) and the Monte Carlo standard error of the posterior mean (``mcse``).
    draws : pandas.DataFrame
        The posterior draws: one column per coefficient, rows indexed by ``chain`` and
        ``draw``.
    prior : BayesianReliabilityPrior
        The priors used, with the defaults filled in (``covariance_scale`` as a matrix, ``mean``
        and ``loading_mean`` as vectors).
    posterior_scale : pandas.DataFrame
        Scale matrix :math:`\Psi_n` of the inverse Wishart posterior of the covariance matrix.
    posterior_df : float
        Its degrees of freedom :math:`\nu_n`.
    credible_level : float
        Level of the credible intervals.
    interval : str
        ``"hpd"`` or ``"equal_tailed"``.
    n_chains, n_draws, n_burn_in, thin : int
        Chains, draws kept per chain, and the burn-in and thinning of the sampler for omega.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used (complete rows).
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "credible_level",
        "interval",
        "n_chains",
        "n_draws",
        "n_burn_in",
        "thin",
        "n_items",
        "n_obs",
        "table",
        "diagnostics",
    )

    table: pd.DataFrame
    diagnostics: pd.DataFrame
    draws: pd.DataFrame
    prior: BayesianReliabilityPrior
    posterior_scale: pd.DataFrame
    posterior_df: float
    credible_level: float
    interval: str
    n_chains: int
    n_draws: int
    n_burn_in: int
    thin: int
    n_items: int
    n_obs: int

    def probability(
        self, coefficient: str, *, lower: float = -np.inf, upper: float = np.inf
    ) -> float:
        """Posterior probability that ``coefficient`` lies between ``lower`` and ``upper``.

        The share of the draws strictly between the two values; with the defaults one side is
        open, so ``probability("alpha", lower=0.8)`` is the probability that alpha exceeds 0.8.
        """
        if coefficient not in self.draws.columns:
            raise SpecificationError(
                f"coefficient must be one of {list(self.draws.columns)}, got {coefficient!r}."
            )
        if not lower < upper:
            raise SpecificationError(f"lower must be below upper, got {lower!r} and {upper!r}.")
        values = self.draws[coefficient].to_numpy(dtype=np.float64)
        return float(np.mean((values > lower) & (values < upper)))


def _positive(value: float | None, name: str, *, default: float | None = None) -> float:
    """``value`` (or ``default``) as a positive finite float."""
    chosen = default if value is None else value
    try:
        out = float(chosen)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise SpecificationError(f"prior.{name} must be a number, got {chosen!r}.") from exc
    if not (np.isfinite(out) and out > 0.0):
        raise SpecificationError(f"prior.{name} must be positive, got {chosen!r}.")
    return out


def _per_item(value: float | np.ndarray, name: str, k: int) -> np.ndarray:
    """Return a number or one value per item as a finite ``(k,)`` array."""
    try:
        out = np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), (k,)))
    except (TypeError, ValueError) as exc:
        raise SpecificationError(
            f"prior.{name} must be a number or one value per item ({k})."
        ) from exc
    if not np.all(np.isfinite(out)):
        raise SpecificationError(f"prior.{name} must be finite.")
    return out


def _resolve_prior(prior: BayesianReliabilityPrior | None, k: int) -> BayesianReliabilityPrior:
    """Return the priors with the paper's defaults filled in and the arrays in full shape."""
    given = BayesianReliabilityPrior() if prior is None else prior
    if not isinstance(given, BayesianReliabilityPrior):
        raise SpecificationError(
            f"prior must be a BayesianReliabilityPrior, got {type(given).__name__}."
        )
    try:
        raw_scale = np.asarray(given.covariance_scale, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SpecificationError("prior.covariance_scale must be a number or a matrix.") from exc
    if raw_scale.ndim == 0:
        scale = _positive(float(raw_scale), "covariance_scale") * np.eye(k)
    else:
        if raw_scale.shape != (k, k) or not np.all(np.isfinite(raw_scale)):
            raise SpecificationError(
                f"prior.covariance_scale must be a positive number or a finite {k} x {k} matrix."
            )
        if not np.allclose(raw_scale, raw_scale.T, rtol=1e-10, atol=0.0):
            raise SpecificationError("prior.covariance_scale must be symmetric.")
        scale = (raw_scale + raw_scale.T) / 2.0
        if not np.linalg.eigvalsh(scale)[0] > 0.0:
            raise SpecificationError("prior.covariance_scale must be positive definite.")
    covariance_df = _positive(given.covariance_df, "covariance_df", default=float(k))
    if not covariance_df > k - 1:
        raise SpecificationError(
            f"prior.covariance_df must be above the number of items minus 1 ({k - 1}), got "
            f"{covariance_df!r}."
        )
    mean_precision = float(given.mean_precision)
    if not (np.isfinite(mean_precision) and mean_precision >= 0.0):
        raise SpecificationError(
            f"prior.mean_precision must not be negative, got {given.mean_precision!r}."
        )
    return BayesianReliabilityPrior(
        covariance_scale=scale,
        covariance_df=covariance_df,
        mean=_per_item(given.mean, "mean", k),
        mean_precision=mean_precision,
        factor_scale=_positive(given.factor_scale, "factor_scale", default=float(k)),
        factor_df=_positive(given.factor_df, "factor_df", default=float(k + 2)),
        residual_shape=_positive(given.residual_shape, "residual_shape"),
        residual_rate=_positive(given.residual_rate, "residual_rate"),
        loading_mean=_per_item(given.loading_mean, "loading_mean", k),
        loading_scale=_positive(given.loading_scale, "loading_scale"),
    )


def _posterior_scale(values: np.ndarray, prior: BayesianReliabilityPrior) -> np.ndarray:
    r""":math:`\Psi_n=\Psi+S+\frac{\kappa_0n}{\kappa_0+n}(\bar x-\mu_0)(\bar x-\mu_0)^\top`."""
    n = values.shape[0]
    mean = values.mean(axis=0)
    centred = values - mean
    shift = mean - np.asarray(prior.mean, dtype=np.float64)
    kappa = prior.mean_precision
    scale = (
        np.asarray(prior.covariance_scale, dtype=np.float64)
        + centred.T @ centred
        + kappa * n / (kappa + n) * np.outer(shift, shift)
    )
    out: np.ndarray = (scale + scale.T) / 2.0
    return out


def _inverse_wishart_draws(
    scale_root: np.ndarray, df: float, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    r"""Draws of :math:`\Sigma\sim W^{-1}(LL^\top,\nu)` and the diagonals of :math:`\Sigma^{-1}`.

    With the lower-triangular Bartlett factor :math:`A` of a :math:`W(I,\nu)` matrix
    (:math:`A_{ii}^2\sim\chi^2_{\nu-i+1}`, standard normal below the diagonal),
    :math:`\Sigma^{-1}=(A^\top L^{-1})^\top(A^\top L^{-1})` and
    :math:`\Sigma=(LA^{-\top})(LA^{-\top})^\top`. ``scale_root`` is :math:`L`.
    """
    k = scale_root.shape[0]
    rows, cols = np.tril_indices(k, -1)
    diagonal = np.arange(k)
    factor = np.zeros((size, k, k))
    factor[:, diagonal, diagonal] = np.sqrt(rng.chisquare(df - diagonal, size=(size, k)))
    factor[:, rows, cols] = rng.standard_normal((size, rows.size))
    root = scale_root @ np.swapaxes(np.linalg.inv(factor), -1, -2)
    inverse_root = np.swapaxes(factor, -1, -2) @ np.linalg.inv(scale_root)
    sigma: np.ndarray = root @ np.swapaxes(root, -1, -2)
    precision_diagonal: np.ndarray = np.sum(inverse_root**2, axis=-2)
    return sigma, precision_diagonal


def _covariance_coefficients(
    sigma: np.ndarray, precision_diagonal: np.ndarray, coefficients: Sequence[str]
) -> dict[str, np.ndarray]:
    """Alpha, lambda 2 and lambda 6 of each covariance matrix of a ``(D, k, k)`` stack."""
    k = sigma.shape[-1]
    total = sigma.sum(axis=(-1, -2))
    item_variances = np.diagonal(sigma, axis1=-2, axis2=-1)
    lambda1 = 1.0 - item_variances.sum(axis=-1) / total
    out: dict[str, np.ndarray] = {}
    if "alpha" in coefficients:
        out["alpha"] = k / (k - 1) * lambda1
    if "lambda2" in coefficients:
        off = np.sum(sigma**2, axis=(-1, -2)) - np.sum(item_variances**2, axis=-1)
        out["lambda2"] = lambda1 + np.sqrt(k / (k - 1) * np.maximum(off, 0.0)) / total
    if "lambda6" in coefficients:
        out["lambda6"] = 1.0 - np.sum(1.0 / precision_diagonal, axis=-1) / total
    return out


def _draw_factor_scores(
    centred: np.ndarray,
    loadings: np.ndarray,
    residual: np.ndarray,
    factor_variance: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Factor scores of every chain, ``(chains, n)`` (Pfadt et al., 2022, eq. 10).

    :math:`f_i\sim N(v\sum_j\lambda_jx_{ij}/\psi_j,\,v)` with
    :math:`v=(\phi^{-1}+\sum_j\lambda_j^2/\psi_j)^{-1}`; not yet standardized.
    """
    variance = 1.0 / (1.0 / factor_variance + np.sum(loadings**2 / residual, axis=1))
    mean = variance[:, None] * ((loadings / residual) @ centred.T)
    out: np.ndarray = mean + np.sqrt(variance)[:, None] * rng.standard_normal(mean.shape)
    return out


def _draw_factor_variance(
    scores: np.ndarray, prior: BayesianReliabilityPrior, rng: np.random.Generator
) -> np.ndarray:
    r""":math:`\phi\sim W^{-1}(\mathbf f^\top\mathbf f+R_0,\,n+p_0)` per chain (eq. 11).

    In one dimension this is an inverse gamma distribution with shape :math:`(n+p_0)/2` and
    scale :math:`(\mathbf f^\top\mathbf f+R_0)/2`.
    """
    assert prior.factor_scale is not None and prior.factor_df is not None
    scale = (np.sum(scores**2, axis=1) + prior.factor_scale) / 2.0
    shape = (scores.shape[1] + prior.factor_df) / 2.0
    out: np.ndarray = scale / rng.gamma(shape, size=scale.shape)
    return out


def _draw_residuals_and_loadings(
    centred: np.ndarray,
    scores: np.ndarray,
    factor_variance: np.ndarray,
    prior: BayesianReliabilityPrior,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Residual variances and loadings of every chain, ``(chains, k)`` each (eqs. 12-13).

    With :math:`a=(h_0^{-1}+\mathbf f^\top\mathbf f)^{-1}` and
    :math:`m_j=a(\lambda_0/h_0+\mathbf f^\top\mathbf x_j)`,
    :math:`\psi_j^{-1}\sim\Gamma(n/2+\alpha_0,\beta_j)` with rate
    :math:`\beta_j=\beta_0+\tfrac12(\mathbf x_j^\top\mathbf x_j-m_j^2/a+\lambda_0^2/h_0)`, and
    then :math:`\lambda_j\sim N(m_j\sqrt\phi,\,\psi_ja)`.
    """
    n = centred.shape[0]
    h0 = prior.loading_scale
    prior_mean = np.asarray(prior.loading_mean, dtype=np.float64)
    a = 1.0 / (1.0 / h0 + np.sum(scores**2, axis=1))[:, None]
    m = a * (prior_mean / h0 + scores @ centred)
    rate = prior.residual_rate + 0.5 * (np.sum(centred**2, axis=0) - m**2 / a + prior_mean**2 / h0)
    residual: np.ndarray = rate / rng.gamma(n / 2.0 + prior.residual_shape, size=rate.shape)
    loadings: np.ndarray = m * np.sqrt(factor_variance)[:, None] + np.sqrt(
        residual * a
    ) * rng.standard_normal(rate.shape)
    return residual, loadings


def _omega_draws(
    centred: np.ndarray,
    prior: BayesianReliabilityPrior,
    n_chains: int,
    n_draws: int,
    n_burn_in: int,
    thin: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """``(n_chains, n_draws)`` draws of omega from the sampler of Pfadt et al. (2022).

    Starting values come from the priors. One sweep: factor scores (divided by their standard
    deviation), factor variance, residual variances, loadings.
    """
    assert prior.factor_scale is not None and prior.factor_df is not None
    k = centred.shape[1]
    factor_variance = (prior.factor_scale / 2.0) / rng.gamma(prior.factor_df / 2.0, size=n_chains)
    residual = prior.residual_rate / rng.gamma(prior.residual_shape, size=(n_chains, k))
    loadings = np.asarray(prior.loading_mean, dtype=np.float64) + np.sqrt(
        residual * prior.loading_scale
    ) * rng.standard_normal((n_chains, k))
    out = np.empty((n_chains, n_draws))
    for sweep in range(n_burn_in + n_draws * thin):
        scores = _draw_factor_scores(centred, loadings, residual, factor_variance, rng)
        scores /= scores.std(axis=1, ddof=1)[:, None]
        factor_variance = _draw_factor_variance(scores, prior, rng)
        residual, loadings = _draw_residuals_and_loadings(
            centred, scores, factor_variance, prior, rng
        )
        kept = sweep - n_burn_in + 1
        if kept > 0 and kept % thin == 0:
            common = loadings.sum(axis=1) ** 2
            out[:, kept // thin - 1] = common / (common + residual.sum(axis=1))
    return out


def _hpd_interval(sorted_draws: np.ndarray, level: float) -> tuple[float, float]:
    r"""Shortest :math:`[x_{(i)},x_{(i+g)}]` with :math:`g` the integer nearest to :math:`cN`.

    A half is rounded to the even integer; of several shortest intervals the first is taken.
    """
    size = sorted_draws.shape[0]
    gap = min(max(round(level * size), 1), size - 1)
    start = int(np.argmin(sorted_draws[gap:] - sorted_draws[: size - gap]))
    return float(sorted_draws[start]), float(sorted_draws[start + gap])


def _split_chains(chains: np.ndarray) -> np.ndarray:
    """Each chain cut into its first and last half (the middle draw of an odd length is left)."""
    half = chains.shape[1] // 2
    return np.concatenate([chains[:, :half], chains[:, chains.shape[1] - half :]], axis=0)


def _rhat_and_ess(chains: np.ndarray) -> tuple[float, float]:
    r"""Split-:math:`\hat R` and effective sample size (Gelman et al., 2013, §11.4-11.5).

    For the :math:`m` half chains of length :math:`n`, with between-chain variance :math:`B`
    and mean within-chain variance :math:`W`,

    .. math::
        \widehat{\operatorname{var}}^+=\frac{n-1}{n}W+\frac1nB,\qquad
        \hat R=\sqrt{\widehat{\operatorname{var}}^+/W},\qquad
        \hat\rho_t=1-\frac{V_t}{2\,\widehat{\operatorname{var}}^+},\qquad
        n_{\mathrm{eff}}=\frac{mn}{1+2\sum_{t=1}^T\hat\rho_t},

    where :math:`V_t` is the mean squared difference of draws :math:`t` apart and :math:`T` is
    the first odd lag with :math:`\hat\rho_{T+1}+\hat\rho_{T+2}<0` (or the last lag for which
    both exist). Both are NaN when the half chains have fewer than two draws or do not vary.
    """
    split = _split_chains(chains)
    m, n = split.shape
    if n < 2:
        return float("nan"), float("nan")
    within = float(np.mean(np.var(split, axis=1, ddof=1)))
    between = n * float(np.var(split.mean(axis=1), ddof=1))
    if not within > 0.0:
        return float("nan"), float("nan")
    total = (n - 1) / n * within + between / n

    def autocorrelation(lag: int) -> float:
        difference = split[:, lag:] - split[:, : n - lag]
        return float(1.0 - np.mean(difference**2) / (2.0 * total))

    accumulated = 0.0
    lag = 1
    while lag <= n - 1:
        accumulated += autocorrelation(lag)
        if lag % 2 == 1 and (
            lag + 2 > n - 1 or autocorrelation(lag + 1) + autocorrelation(lag + 2) < 0.0
        ):
            break
        lag += 1
    return float(np.sqrt(total / within)), m * n / (1.0 + 2.0 * accumulated)


def bayesian_reliability(
    data: pd.DataFrame | np.ndarray,
    *,
    coefficients: Sequence[BayesianCoefficient] = ("alpha", "lambda2", "omega"),
    n_draws: int = 1000,
    n_chains: int = 4,
    n_burn_in: int = 200,
    thin: int = 1,
    credible_level: float = 0.95,
    interval: CredibleInterval = "hpd",
    missing: Literal["listwise"] = "listwise",
    prior: BayesianReliabilityPrior | None = None,
    rng: np.random.Generator | int | None = None,
) -> BayesianReliabilityResult:
    r"""Bayesian estimation of single-test reliability coefficients (Pfadt et al., 2022).

    Posterior draws, posterior means and credible intervals of coefficient alpha, Guttman's
    :math:`\lambda_2` and :math:`\lambda_6`, and McDonald's omega of a one-factor model. The
    item scores are taken to be multivariate normal.

    **Alpha,** :math:`\lambda_2` **and** :math:`\lambda_6` are functions of the item
    covariance matrix :math:`\Sigma`. With the normal-inverse-Wishart prior
    :math:`(\boldsymbol\mu,\Sigma)\sim NW^{-1}(\boldsymbol\mu_0,\kappa_0,\Psi,\nu_0)`, :math:`n`
    respondents, item means :math:`\bar{\mathbf x}` and
    :math:`S=\sum_i(\mathbf x_i-\bar{\mathbf x})(\mathbf x_i-\bar{\mathbf x})^\top`,

    .. math::
        \Sigma\mid X\sim W^{-1}(\Psi_n,\nu_n),\qquad
        \Psi_n=\Psi+S+\frac{\kappa_0n}{\kappa_0+n}
        (\bar{\mathbf x}-\boldsymbol\mu_0)(\bar{\mathbf x}-\boldsymbol\mu_0)^\top,\qquad
        \nu_n=\nu_0+n

    (Pfadt et al., 2022, eq. 9; Padilla & Zhang, 2011). Every draw of :math:`\Sigma` gives one
    draw of each coefficient by the formulas of :func:`guttman_lambda` (alpha is
    :math:`\lambda_3`). These draws are independent.

    **Omega** comes from the one-factor model :math:`x_{ij}=\lambda_jf_i+\varepsilon_{ij}` for
    the scores centred at the item means, :math:`f_i\sim N(0,\phi)`,
    :math:`\varepsilon_{ij}\sim N(0,\psi_j)`, with the conjugate priors of Lee (2007),
    :math:`\phi\sim W^{-1}(R_0,p_0)`, :math:`\psi_j^{-1}\sim\Gamma(\alpha_0,\beta_0)` (shape and
    rate) and :math:`\lambda_j\mid\psi_j\sim N(\lambda_0,\psi_jh_0)`. One sweep of the sampler
    draws (eqs. 10-13)

    .. math::
        f_i&\sim N\Bigl(v\sum_j\frac{\lambda_jx_{ij}}{\psi_j},\,v\Bigr),\quad
        v=\Bigl(\phi^{-1}+\sum_j\frac{\lambda_j^2}{\psi_j}\Bigr)^{-1},\qquad
        \mathbf f\leftarrow\mathbf f/\operatorname{sd}(\mathbf f),\\
        \phi&\sim W^{-1}(\mathbf f^\top\mathbf f+R_0,\,n+p_0),\\
        \psi_j^{-1}&\sim\Gamma\bigl(n/2+\alpha_0,\,\beta_j\bigr),\quad
        \beta_j=\beta_0+\tfrac12\Bigl(\mathbf x_j^\top\mathbf x_j-\frac{m_j^2}{a}
        +\frac{\lambda_0^2}{h_0}\Bigr),\\
        \lambda_j&\sim N\bigl(m_j\sqrt\phi,\,\psi_ja\bigr),\quad
        a=(h_0^{-1}+\mathbf f^\top\mathbf f)^{-1},\quad
        m_j=a\bigl(\lambda_0/h_0+\mathbf f^\top\mathbf x_j\bigr),

    and each kept sweep gives

    .. math::
        \omega=\frac{(\sum_j\lambda_j)^2}{(\sum_j\lambda_j)^2+\sum_j\psi_j}

    (eq. 6). Dividing the factor scores by their standard deviation fixes the metric of the
    factor; it is the paper's device and not a draw from a conditional distribution, so the
    chain is the published algorithm and not an exact Gibbs sampler. The chains start at draws
    from the priors.

    The point estimate is the posterior mean. The interval is the highest posterior density
    (HPD) interval, the shortest interval that holds ``credible_level`` of the draws, or the
    equal-tailed interval between the :math:`(1\mp c)/2` quantiles. Unlike a confidence
    interval it is a statement about the coefficient given these data, the normal model and
    the priors: :meth:`BayesianReliabilityResult.probability` gives, for example, the
    posterior probability that alpha exceeds 0.8. The Wald interval of
    :func:`reliability_standard_errors` assumes no distribution and Feldt's interval in
    :func:`coefficient_alpha` assumes the ANOVA model with normal scores; with a few hundred
    normal respondents the three are close.

    The priors (:class:`BayesianReliabilityPrior`) are the paper's by default and are weak, but
    not without influence in small samples: there the posterior means lie below the sample
    estimates. They are on the scale of the item scores, so omega changes slightly when the
    items are multiplied by a constant. This omega is for the sum of the items as scored;
    :func:`coefficient_omega` fits the correlation matrix and is for the standardized items.
    Bayesrel: ``strel()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing. At least two items (three
        for omega).
    coefficients : sequence of {"alpha", "lambda2", "lambda6", "omega"}
        The coefficients to estimate. Default: alpha, :math:`\lambda_2` and omega.
    n_draws : int, default 1000
        Posterior draws kept per chain.
    n_chains : int, default 4
        Number of chains. The draws of the covariance matrix are independent and are only
        arranged in chains.
    n_burn_in : int, default 200
        Sweeps of the sampler for omega discarded at the start of each chain.
    thin : int, default 1
        Every ``thin``-th sweep of the sampler for omega is kept.
    credible_level : float, default 0.95
        Level of the credible intervals, in (0, 1).
    interval : {"hpd", "equal_tailed"}, default "hpd"
        Kind of credible interval.
    missing : {"listwise"}, default "listwise"
        Only complete rows are used: the posterior distribution and the sampler are for
        complete data.
    prior : BayesianReliabilityPrior, optional
        Prior distributions. Default: those of Pfadt et al. (2022).
    rng : numpy.random.Generator or int, optional
        Random number generator, or an integer seed. The same seed gives the same draws.

    Returns
    -------
    BayesianReliabilityResult

    Raises
    ------
    SpecificationError
        Fewer than two items (three for omega), an item without variance, too few complete
        rows, an unknown or repeated coefficient, a count or level outside its range,
        ``missing`` other than ``"listwise"``, an invalid prior, or a posterior scale matrix
        that is not positive definite (with the default prior: no more complete rows than
        items, or linearly dependent items).

    Warns
    -----
    ConvergenceWarning
        If split-:math:`\hat R` of a coefficient is above 1.1: run more draws or a longer
        burn-in.

    References
    ----------
    Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B.
    (2013). *Bayesian data analysis* (3rd ed.). Chapman and Hall/CRC.

    Lee, S.-Y. (2007). *Structural equation modeling: A Bayesian approach*. Wiley.

    Padilla, M. A., & Zhang, G. (2011). Estimating internal consistency using Bayesian
    methods. *Journal of Modern Applied Statistical Methods, 10*(1), 277–286.

    Pfadt, J. M., van den Bergh, D., Sijtsma, K., Moshagen, M., & Wagenmakers, E.-J. (2022).
    Bayesian estimation of single-test reliability coefficients. *Multivariate Behavioral
    Research, 57*(4), 620–641. https://doi.org/10.1080/00273171.2021.1891855
    """
    what = "bayesian_reliability"
    if missing != "listwise":
        raise SpecificationError(
            f'{what}() uses complete rows only (missing="listwise"), got {missing!r}: the '
            "posterior distribution and the sampler are for complete data."
        )
    if isinstance(coefficients, str):
        raise SpecificationError("coefficients must be a sequence of names, not a string.")
    chosen = [str(name) for name in coefficients]
    unknown = [name for name in chosen if name not in _BAYES_COEFFICIENTS]
    if unknown or not chosen or len(set(chosen)) != len(chosen):
        raise SpecificationError(
            f"coefficients must be distinct names from {_BAYES_COEFFICIENTS}, got {chosen}."
        )
    for label, count, least in (
        ("n_draws", n_draws, 2),
        ("n_chains", n_chains, 1),
        ("n_burn_in", n_burn_in, 0),
        ("thin", thin, 1),
    ):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < least:
            raise SpecificationError(f"{label} must be an integer of at least {least}.")
    if not (0.0 < credible_level < 1.0):
        raise SpecificationError(f"credible_level must be in (0, 1), got {credible_level!r}.")
    if interval not in _CREDIBLE_INTERVALS:
        raise SpecificationError(
            f"interval must be one of {_CREDIBLE_INTERVALS}, got {interval!r}."
        )
    names, raw = _coerce_scores(data, what=what, min_items=3 if "omega" in chosen else 2)
    values = _apply_missing_rule(raw, "listwise")
    _check_items(names, values)
    n, k = values.shape
    resolved = _resolve_prior(prior, k)
    assert resolved.covariance_df is not None
    posterior_scale = _posterior_scale(values, resolved)
    posterior_df = resolved.covariance_df + n
    covariance_rng, factor_rng = as_generator(rng).spawn(2)

    size = n_chains * n_draws
    columns: dict[str, np.ndarray] = {}
    wanted = [name for name in chosen if name != "omega"]
    if wanted:
        eigenvalues = np.linalg.eigvalsh(posterior_scale)
        if not eigenvalues[0] > _SCALE_CONDITION * eigenvalues[-1]:
            raise SpecificationError(
                "The posterior scale matrix of the covariance matrix is not positive definite: "
                f"{what}() needs more complete rows ({n}) than items ({k}) and no linearly "
                "dependent items, or a proper prior.covariance_scale."
            )
        scale_root = np.linalg.cholesky(posterior_scale)
        blocks: dict[str, list[np.ndarray]] = {name: [] for name in wanted}
        for start in range(0, size, _DRAW_CHUNK):
            sigma, precision_diagonal = _inverse_wishart_draws(
                scale_root, posterior_df, min(_DRAW_CHUNK, size - start), covariance_rng
            )
            for name, block in _covariance_coefficients(sigma, precision_diagonal, wanted).items():
                blocks[name].append(block)
        for name in wanted:
            columns[name] = np.concatenate(blocks[name]).reshape(n_chains, n_draws)
    if "omega" in chosen:
        columns["omega"] = _omega_draws(
            values - values.mean(axis=0), resolved, n_chains, n_draws, n_burn_in, thin, factor_rng
        )

    tail = (1.0 - credible_level) / 2.0
    summary, checks = [], []
    for name in chosen:
        flat = np.sort(columns[name].ravel())
        if interval == "hpd":
            lower, upper = _hpd_interval(flat, credible_level)
        else:
            lower, upper = (float(q) for q in np.quantile(flat, [tail, 1.0 - tail]))
        sd = float(np.std(flat, ddof=1))
        rhat, ess = _rhat_and_ess(columns[name])
        summary.append((float(flat.mean()), float(np.median(flat)), sd, lower, upper))
        checks.append((rhat, ess, sd / float(np.sqrt(ess)) if ess > 0.0 else float("nan")))
    index = pd.Index(chosen, name="coefficient")
    table = pd.DataFrame(summary, index=index, columns=["mean", "median", "sd", "lower", "upper"])
    diagnostics = pd.DataFrame(checks, index=index, columns=["rhat", "ess", "mcse"])
    not_converged = [name for name, rhat in diagnostics["rhat"].items() if rhat > _RHAT_LIMIT]
    if not_converged:
        warnings.warn(
            f"Split R-hat is above {_RHAT_LIMIT} for {not_converged}: the chains have not "
            "converged to the same distribution; use more draws or a longer burn-in.",
            ConvergenceWarning,
            stacklevel=2,
        )
    draws = pd.DataFrame(
        {name: columns[name].ravel() for name in chosen},
        index=pd.MultiIndex.from_product(
            [range(n_chains), range(n_draws)], names=["chain", "draw"]
        ),
    )
    return BayesianReliabilityResult(
        table=table,
        diagnostics=diagnostics,
        draws=draws,
        prior=replace(resolved),
        posterior_scale=pd.DataFrame(posterior_scale, index=names, columns=names),
        posterior_df=float(posterior_df),
        credible_level=float(credible_level),
        interval=interval,
        n_chains=int(n_chains),
        n_draws=int(n_draws),
        n_burn_in=int(n_burn_in),
        thin=int(thin),
        n_items=k,
        n_obs=int(n),
    )


# --------------------------------------------------------------------------------------------
# ten Berge and Zegers' series and the greatest lower bound
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TenBergeMuResult(ResultMixin):
    r"""Result of :func:`ten_berge_mu`.

    Attributes
    ----------
    mu : pandas.Series
        :math:`\mu_0,\dots,\mu_r`, indexed ``mu0`` ... ``mu<r>``. ``mu0`` is coefficient alpha
        and ``mu1`` is Guttman's :math:`\lambda_2`.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used.
    """

    mu: pd.Series
    n_items: int
    n_obs: int


def ten_berge_mu(
    data: pd.DataFrame | np.ndarray,
    *,
    max_order: int = 3,
    missing: MissingRule = "pairwise",
) -> TenBergeMuResult:
    r"""Series of lower bounds to reliability of ten Berge and Zegers (1978).

    With :math:`k` items, item covariance matrix :math:`C`,
    :math:`\sigma_X^2=\mathbf 1^\top C\mathbf 1` and
    :math:`p_h=\sum_{i\ne j}c_{ij}^{2^h}`,

    .. math::
        \mu_r=\frac{1}{\sigma_X^2}\Bigl(p_0+\bigl(p_1+\bigl(p_2+\dots+\bigl(p_{r-1}+
        \bigl(\tfrac{k}{k-1}p_r\bigr)^{1/2}\bigr)^{1/2}\dots\bigr)^{1/2}\bigr)^{1/2}\Bigr),
        \qquad r=0,1,2,\dots

    :math:`\mu_0` is coefficient alpha (Guttman's :math:`\lambda_3`), :math:`\mu_1` is
    Guttman's :math:`\lambda_2`, and :math:`\mu_0\le\mu_1\le\mu_2\le\dots`; each is a lower
    bound to the reliability of the total score in the population, and none exceeds the
    greatest lower bound (:func:`greatest_lower_bound`). The series gains little after
    :math:`\mu_2`. psych: ``tenberge()`` (:math:`\mu_0` to :math:`\mu_3`).

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing.
    max_order : int, default 3
        The largest :math:`r`; the result holds :math:`\mu_0,\dots,\mu_r`.
    missing : {"pairwise", "listwise"}, default "pairwise"
        ``"pairwise"`` uses the pairwise-complete covariance matrix; ``"listwise"`` drops
        incomplete rows first.

    Returns
    -------
    TenBergeMuResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an item without variance, a total score without variance, too few
        respondents, or a negative ``max_order``.

    References
    ----------
    ten Berge, J. M. F., & Zegers, F. E. (1978). A series of lower bounds to the reliability of
    a test. *Psychometrika, 43*(4), 575–579.
    """
    if isinstance(max_order, bool) or int(max_order) != max_order or max_order < 0:
        raise SpecificationError(f"max_order must be a non-negative integer, got {max_order!r}.")
    names, cov, n_obs = _covariance(data, missing, "ten_berge_mu")
    k = len(names)
    total = float(cov.sum())
    off = cov[~np.eye(k, dtype=bool)]
    p0 = float(off.sum())
    largest = float(np.max(np.abs(off)))
    values = [k / (k - 1) * p0 / total]
    if largest > 0.0:
        # q_h = sum (c_ij / max|c|)^(2^h), by repeated squaring: no power leaves [0, 1]
        scaled = off / largest
        sums = []
        for _ in range(int(max_order)):
            scaled = scaled * scaled
            sums.append(float(scaled.sum()))
        for order in range(1, int(max_order) + 1):
            nested = float(np.sqrt(k / (k - 1) * sums[order - 1]))
            for h in range(order - 1, 0, -1):
                nested = float(np.sqrt(sums[h - 1] + nested))
            values.append((p0 + largest * nested) / total)
    else:
        values.extend([p0 / total] * int(max_order))
    labels = [f"mu{order}" for order in range(int(max_order) + 1)]
    return TenBergeMuResult(
        mu=pd.Series(values, index=labels, name="value"), n_items=k, n_obs=n_obs
    )


@dataclass(frozen=True)
class GreatestLowerBoundResult(ResultMixin):
    r"""Result of :func:`greatest_lower_bound`.

    Attributes
    ----------
    glb : float
        The greatest lower bound, :math:`1-\sum_ju_j/\sigma_X^2` for the ``unique_variances``
        found. The exact value lies in ``[glb - gap, glb]``.
    unique_variances : pandas.Series
        The solution :math:`\mathbf u` of the programme, one value per item: the largest error
        variances compatible with the covariance matrix. :math:`c_{jj}-u_j` is the smallest
        true variance of item :math:`j` in that solution.
    gap : float
        Duality gap divided by :math:`\sigma_X^2`: a proven bound on how far ``glb`` is above
        the exact value.
    min_eigenvalue : float
        Smallest eigenvalue of :math:`C-\operatorname{diag}(\mathbf u)`, which is positive
        semidefinite (0 or above, up to rounding).
    converged : bool
        Whether ``gap`` reached ``tol``.
    n_iter : int
        Newton steps taken.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used.
    """

    glb: float
    unique_variances: pd.Series
    gap: float
    min_eigenvalue: float
    converged: bool
    n_iter: int
    n_items: int
    n_obs: int


def _dual_value(
    matrix: np.ndarray, weights: np.ndarray, inverse_root: np.ndarray, step: np.ndarray, mu: float
) -> float:
    r"""Value of the dual programme at a feasible point built from a Newton step.

    :math:`Z=\mu M^{-1}(M+\operatorname{diag}\Delta)M^{-1}` as a Gram matrix (positive
    semidefinite whatever the rounding), its diagonal raised to ``weights`` where it is below.
    Infinity when :math:`M+\operatorname{diag}\Delta` is not positive definite.
    """
    inner = np.eye(matrix.shape[0]) + (inverse_root * step) @ inverse_root.T
    try:
        factor = np.linalg.cholesky(inner)
    except np.linalg.LinAlgError:
        return float("inf")
    half = factor.T @ inverse_root
    dual = mu * (half.T @ half)
    lift = np.maximum(weights - np.diag(dual), 0.0)
    return float(np.sum(matrix * dual) + np.diag(matrix) @ lift)


def _max_diagonal_reduction(
    matrix: np.ndarray, weights: np.ndarray, tol: float, max_iter: int
) -> tuple[np.ndarray, float, bool, int]:
    r"""Solve the scaled programme of the greatest lower bound (DESIGN.md §12).

    Maximize :math:`\mathbf a^\top\mathbf w` over
    :math:`R-\operatorname{diag}(\mathbf w)\succeq0`, :math:`\mathbf w\ge0` for a positive
    definite :math:`R` (``matrix``) and positive :math:`\mathbf a` (``weights``) by a primal
    barrier method with Newton steps. Returns a strictly feasible :math:`\mathbf w`,
    the gap between the value of a feasible dual point and :math:`\mathbf a^\top\mathbf w`
    (so the maximum is at most that far above), whether the gap reached ``tol`` and the
    number of Newton steps.
    """
    size = matrix.shape[0]
    identity = np.eye(size)
    w = np.full(size, 0.5 * float(np.linalg.eigvalsh(matrix)[0]))
    mu = float(weights.max())
    root = np.linalg.cholesky(matrix - np.diag(w))

    def barrier(point: np.ndarray, chol: np.ndarray, parameter: float) -> float:
        logs = 2.0 * float(np.log(np.diag(chol)).sum()) + float(np.log(point).sum())
        return float(weights @ point) + parameter * logs

    gap = float("inf")
    n_iter = 0
    while True:
        inverse_root = solve_triangular(root, identity, lower=True)
        inverse = inverse_root.T @ inverse_root
        gradient = weights - mu * np.diag(inverse) + mu / w
        hessian = mu * (inverse * inverse) + np.diag(mu / w**2)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return w, gap, False, n_iter
        decrement = float(gradient @ step) / mu
        if not np.isfinite(decrement) or decrement < 0.0:
            return w, gap, False, n_iter
        if decrement < 1.0:
            dual = _dual_value(matrix, weights, inverse_root, step, mu)
            gap = min(gap, dual - float(weights @ w))
            if gap <= tol:
                return w, max(gap, 0.0), True, n_iter
        if decrement < _GLB_CENTRED:
            mu *= _GLB_SHRINK
            continue
        if n_iter >= max_iter:
            return w, gap, False, n_iter
        n_iter += 1
        current = barrier(w, root, mu)
        damped = 1.0 / (1.0 + float(np.sqrt(decrement)))
        shrinking = step < 0.0
        length = 1.0
        if shrinking.any():
            length = min(1.0, 0.99 * float(np.min(-w[shrinking] / step[shrinking])))
        while True:
            last = length <= damped
            if last:
                length = damped
            candidate = w + length * step
            candidate_root = None
            if np.all(candidate > 0.0):
                with suppress(np.linalg.LinAlgError):
                    candidate_root = np.linalg.cholesky(matrix - np.diag(candidate))
            if candidate_root is not None and (
                last
                or barrier(candidate, candidate_root, mu)
                >= current + _GLB_ARMIJO * length * float(gradient @ step)
            ):
                break
            if last:
                return w, gap, False, n_iter
            length *= 0.5
        w, root = candidate, candidate_root


def _glb_from_covariance(
    cov: np.ndarray, *, tol: float = 1e-10, max_iter: int = 500
) -> tuple[np.ndarray, float, bool, int, bool]:
    r"""Find the unique variances of the greatest lower bound for a covariance matrix.

    The largest :math:`\sum_ju_j` with :math:`C-\operatorname{diag}(\mathbf u)\succeq0`,
    :math:`\mathbf u\ge0`. Returns :math:`\mathbf u`, the duality gap in the units of
    :math:`C`, whether it reached ``tol`` times :math:`\mathbf 1^\top C\mathbf 1`, the
    number of Newton steps and whether :math:`C` was singular. Raises
    :class:`SpecificationError` when :math:`C` has a negative eigenvalue.
    """
    variances = np.diag(cov).astype(np.float64)
    scale = np.sqrt(variances)
    matrix = cov / np.outer(scale, scale)
    matrix = (matrix + matrix.T) / 2.0
    kept = np.arange(cov.shape[0])
    singular = False
    while kept.size:
        eigenvalues, vectors = np.linalg.eigh(matrix)
        largest = float(eigenvalues[-1])
        if eigenvalues[0] < -_GLB_INDEFINITE * largest and not singular:
            raise SpecificationError(
                "The item covariance matrix is not positive semidefinite (smallest eigenvalue "
                f"of the correlation matrix: {eigenvalues[0]:.3g}), so the greatest lower bound "
                'is not defined; use missing="listwise".'
            )
        null = eigenvalues <= _GLB_SINGULAR * largest
        if not null.any():
            break
        # C x = 0 forces u_j = 0 wherever x_j != 0; the other items keep a constraint of the
        # same form on the Schur complement (DESIGN.md §12).
        singular = True
        projector = np.sum(vectors[:, null] ** 2, axis=1)
        support = projector > _GLB_SUPPORT
        if not support.any():
            support = projector == projector.max()
        cross = matrix[np.ix_(~support, support)]
        matrix = (
            matrix[np.ix_(~support, ~support)]
            - cross
            @ np.linalg.pinv(matrix[np.ix_(support, support)], rcond=_GLB_SINGULAR, hermitian=True)
            @ cross.T
        )
        matrix = (matrix + matrix.T) / 2.0
        kept = kept[~support]
    unique = np.zeros(cov.shape[0])
    total = float(cov.sum())
    if not kept.size:
        return unique, 0.0, True, 0, singular
    w, gap, converged, n_iter = _max_diagonal_reduction(
        matrix, variances[kept], tol * total, max_iter
    )
    unique[kept] = variances[kept] * w
    return unique, gap, converged, n_iter, singular


def greatest_lower_bound(
    data: pd.DataFrame | np.ndarray,
    *,
    missing: MissingRule = "listwise",
    tol: float = 1e-10,
    max_iter: int = 500,
) -> GreatestLowerBoundResult:
    r"""Greatest lower bound (glb) to the reliability of the total score.

    The reliability is :math:`1-\sum_j\theta_j/\sigma_X^2` for the unknown error variances
    :math:`\theta_j`. Classical test theory restricts them only by
    :math:`C-\operatorname{diag}(\boldsymbol\theta)\succeq0` (the covariance matrix of the
    true scores, the errors being uncorrelated) and :math:`\theta_j\ge0`, so the smallest
    reliability compatible with the item covariance matrix :math:`C` is

    .. math::
        \mathrm{glb}=1-\frac{1}{\sigma_X^2}\max_{\mathbf u}\Bigl\{\sum_ju_j:\
        C-\operatorname{diag}(\mathbf u)\succeq0,\ \mathbf u\ge\mathbf 0\Bigr\},
        \qquad\sigma_X^2=\mathbf 1^\top C\mathbf 1

    (Jackson & Agunwamba, 1977; Woodhouse & Jackson, 1977; Bentler & Woodward, 1980;
    ten Berge, Snijders & Zegers, 1981): constrained minimum-trace factor analysis. No lower
    bound that uses only :math:`C` (Guttman's :math:`\lambda_1` to :math:`\lambda_6`, alpha,
    ten Berge and Zegers' :math:`\mu_r`) is larger.

    The semidefinite programme is solved by a barrier method: Newton steps on
    :math:`\sum_ju_j+\mu\log\det(C-\operatorname{diag}\mathbf u)+\mu\sum_j\log u_j` for
    decreasing :math:`\mu`, on the items scaled to unit variance. Every iterate is feasible,
    and with it comes a feasible point :math:`Z` of the dual programme
    (:math:`\min\langle C,Z\rangle`, :math:`Z\succeq0`, :math:`z_{jj}\ge1`), so
    ``gap`` :math:`=(\langle C,Z\rangle-\sum_ju_j)/\sigma_X^2` is a proven bound: the exact glb
    is between ``glb - gap`` and ``glb``. The iteration stops when the gap is at most
    ``tol``.

    **Sampling bias.** The glb of a sample overestimates the glb of the population, because
    the maximization capitalizes on chance; the bias grows with the number of items and
    shrinks slowly with the number of respondents (Shapiro & ten Berge, 2000; ten Berge &
    Sočan, 2004). With many items and a few hundred respondents the value can be far too
    high, and with no more respondents than items it is 1. No bias correction is applied.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores; NaN is missing.
    missing : {"listwise", "pairwise"}, default "listwise"
        ``"listwise"`` drops incomplete rows first. ``"pairwise"`` uses the pairwise-complete
        covariance matrix, which must be positive semidefinite.
    tol : float, default 1e-10
        Largest ``gap`` at which the iteration stops.
    max_iter : int, default 500
        Largest number of Newton steps.

    Returns
    -------
    GreatestLowerBoundResult

    Raises
    ------
    SpecificationError
        Fewer than two items, an item without variance, a total score without variance, too few
        respondents, a pairwise-complete covariance matrix with a negative eigenvalue, or
        ``tol`` or ``max_iter`` not positive.

    Warns
    -----
    ConvergenceWarning
        If the gap did not reach ``tol``; the result still holds a feasible solution and
        its gap.
    NotPositiveDefiniteWarning
        If the covariance matrix is singular (linearly dependent items, or no more respondents
        than items). The unique variances of the items in a linear dependency are 0.

    References
    ----------
    Bentler, P. M., & Woodward, J. A. (1980). Inequalities among lower bounds to reliability:
    With applications to test construction and factor analysis. *Psychometrika, 45*(2),
    249–267.

    Jackson, P. H., & Agunwamba, C. C. (1977). Lower bounds for the reliability of the total
    score on a test composed of non-homogeneous items: I. Algebraic lower bounds.
    *Psychometrika, 42*(4), 567–578.

    Shapiro, A., & ten Berge, J. M. F. (2000). The asymptotic bias of minimum trace factor
    analysis, with applications to the greatest lower bound to reliability. *Psychometrika,
    65*(3), 413–425.

    ten Berge, J. M. F., Snijders, T. A. B., & Zegers, F. E. (1981). Computational aspects of
    the greatest lower bound to the reliability and constrained minimum trace factor analysis.
    *Psychometrika, 46*(2), 201–213.

    ten Berge, J. M. F., & Sočan, G. (2004). The greatest lower bound to the reliability of a
    test and the hypothesis of unidimensionality. *Psychometrika, 69*(4), 613–625.

    Woodhouse, B., & Jackson, P. H. (1977). Lower bounds for the reliability of the total score
    on a test composed of non-homogeneous items: II. A search procedure to locate the greatest
    lower bound. *Psychometrika, 42*(4), 579–591.
    """
    if not tol > 0.0:
        raise SpecificationError(f"tol must be positive, got {tol}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be at least 1, got {max_iter}.")
    names, cov, n_obs = _covariance(data, missing, "greatest_lower_bound")
    unique, gap, converged, n_iter, singular = _glb_from_covariance(cov, tol=tol, max_iter=max_iter)
    total = float(cov.sum())
    if singular:
        warnings.warn(
            "The item covariance matrix is singular; the unique variances of the items in a "
            "linear dependency are 0.",
            NotPositiveDefiniteWarning,
            stacklevel=2,
        )
    if not converged:
        warnings.warn(
            f"The greatest lower bound did not converge: the gap is {gap / total:.3g} after "
            f"{n_iter} Newton steps (tol {tol:.3g}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    return GreatestLowerBoundResult(
        glb=1.0 - float(unique.sum()) / total,
        unique_variances=pd.Series(unique, index=names, name="unique_variance"),
        gap=gap / total,
        min_eigenvalue=float(np.linalg.eigvalsh(cov - np.diag(unique))[0]),
        converged=converged,
        n_iter=n_iter,
        n_items=len(names),
        n_obs=n_obs,
    )


# --------------------------------------------------------------------------------------------
# Hierarchical omega and omega total from a Schmid-Leiman solution
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HierarchicalOmegaResult(ResultMixin):
    r"""Result of :func:`hierarchical_omega`.

    Attributes
    ----------
    omega_hierarchical : float
        :math:`\omega_h`, the share of the variance of the total score due to the general
        factor.
    omega_total : float
        :math:`\omega_t`, the share due to all common factors.
    explained_common_variance : float
        ECV, the general factor's share of the common variance of the items.
    table : pandas.DataFrame
        The Schmid–Leiman solution, one row per item as scored: ``general``, one column per
        group factor (``F1``, ``F2``, ...), ``communality``, ``uniqueness`` and
        ``general_share`` (see :class:`~flexpyctt.SchmidLeimanResult`).
    group : pandas.DataFrame
        One row per group factor, for the items whose largest absolute group loading is on it:
        ``n_items``, ``omega_total``, ``omega_general`` and ``omega_group`` of the total of
        those items (NaN for a factor without items).
    loadings : pandas.DataFrame
        The oblique first-order pattern loadings.
    factor_correlations : pandas.DataFrame
        The correlations of the first-order factors.
    second_order_loadings : pandas.Series
        The loadings of the first-order factors on the general factor.
    correlation : pandas.DataFrame
        The correlation matrix analysed, items as scored (smoothed if it was not positive
        definite).
    reversed_items : tuple of str
        Items with a negative general loading, reversed before computing the coefficients
        (empty if none).
    method : str
        The estimator of the first-order solution, ``"uls"`` or ``"ml"``.
    rotation : str
        The rotation.
    converged : bool
        Whether the factor analysis, the rotation and the second-order factor analysis all
        converged.
    heywood : bool
        Whether a uniqueness of the first-order solution or a second-order loading is at its
        bound.
    n_factors : int
        Number of group factors.
    n_items : int
        Number of items.
    n_obs : int
        Number of respondents used.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "omega_hierarchical",
        "omega_total",
        "explained_common_variance",
        "reversed_items",
        "method",
        "rotation",
        "converged",
        "heywood",
        "n_factors",
        "n_items",
        "n_obs",
        "group",
        "second_order_loadings",
        "factor_correlations",
        "table",
    )

    omega_hierarchical: float
    omega_total: float
    explained_common_variance: float
    table: pd.DataFrame
    group: pd.DataFrame
    loadings: pd.DataFrame
    factor_correlations: pd.DataFrame
    second_order_loadings: pd.Series
    correlation: pd.DataFrame
    reversed_items: tuple[str, ...]
    method: str
    rotation: str
    converged: bool
    heywood: bool
    n_factors: int
    n_items: int
    n_obs: int


def _omega_from_schmid_leiman(
    general: np.ndarray, group: np.ndarray, uniqueness: np.ndarray, corr: np.ndarray
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    r"""Return :math:`\omega_h`, :math:`\omega_t`, ECV, the group table and the signs.

    ``general`` and ``group`` are the Schmid–Leiman loadings, ``uniqueness`` the first-order
    :math:`u_j^2` and ``corr`` the correlation matrix. The group table has one row per group
    factor: the number of its items, ``omega_total``, ``omega_general`` and ``omega_group``.
    """
    signs = np.where(general < 0.0, -1.0, 1.0)
    keyed_corr = corr * signs[:, None] * signs[None, :]
    total_variance = float(keyed_corr.sum())
    omega_h = float((signs @ general) ** 2 / total_variance)
    omega_t = float(1.0 - uniqueness.sum() / total_variance)
    common = float(np.sum(general**2) + np.sum(group**2))
    ecv = float(np.sum(general**2) / common) if common > 0 else float("nan")
    k = group.shape[1]
    cluster = np.argmax(np.abs(group), axis=1)
    rows = np.full((k, 4), np.nan)
    for r in range(k):
        members = np.flatnonzero(cluster == r)
        rows[r, 0] = members.size
        if members.size == 0:
            continue
        variance = float(keyed_corr[np.ix_(members, members)].sum())
        rows[r, 2] = (signs[members] @ general[members]) ** 2 / variance
        rows[r, 3] = (signs[members] @ group[members, r]) ** 2 / variance
        rows[r, 1] = rows[r, 2] + rows[r, 3]
    return omega_h, omega_t, ecv, rows, signs


def _hierarchical_omega(
    names: list[str],
    corr: np.ndarray,
    *,
    n_obs: int,
    n_factors: int,
    method: str,
    rotation: str,
    normalize: bool,
    n_starts: int,
    rng: np.random.Generator | int | None,
    stacklevel: int,
) -> HierarchicalOmegaResult:
    """Compute :func:`hierarchical_omega` from a positive definite correlation matrix."""
    p = corr.shape[0]
    if method not in _EFA_METHODS:
        raise SpecificationError(f"Unknown method={method!r}; use 'uls' or 'ml'.")
    if rotation not in _OBLIQUE_ROTATIONS:
        raise SpecificationError(
            f"Unknown rotation={rotation!r}; use an oblique rotation, 'oblimin', 'geomin' or "
            "'promax' (an orthogonal rotation leaves no general factor)."
        )
    if (
        isinstance(n_factors, bool)
        or not isinstance(n_factors, (int, np.integer))
        or n_factors < 1
        or _efa.factor_df(p, int(n_factors)) < 0
        or n_factors >= p
    ):
        raise SpecificationError(
            f"n_factors must be a positive integer with non-negative degrees of freedom for {p} "
            f"items, got {n_factors!r}."
        )
    k = int(n_factors)
    solution = _efa.fit_factors(corr, k, method)
    first_converged = solution.converged or _efa.is_stationary(solution, corr, method)
    if not first_converged:
        warnings.warn(
            f"The {k}-factor solution did not converge.", ConvergenceWarning, stacklevel=stacklevel
        )
    first_heywood = bool(np.any(solution.uniquenesses <= _efa.UNIQUENESS_FLOOR * (1 + 1e-9)))
    if first_heywood:
        warnings.warn(
            f"The {k}-factor solution has a uniqueness at its lower bound (Heywood case).",
            HeywoodWarning,
            stacklevel=stacklevel,
        )
    rotated = _rotate(
        names,
        solution.loadings,
        method=rotation,
        normalize=normalize,
        n_starts=n_starts,
        rng=rng,
        stacklevel=stacklevel + 1,
    )
    factors = list(rotated.loadings.columns)
    pattern = rotated.loadings.to_numpy()
    phi = rotated.factor_correlations.to_numpy()
    transformed = _schmid_leiman(names, factors, pattern, phi, stacklevel=stacklevel + 1)
    general = transformed.table["general"].to_numpy()
    group_loadings = transformed.table[factors].to_numpy()
    uniqueness = transformed.table["uniqueness"].to_numpy()
    omega_h, omega_t, ecv, rows, signs = _omega_from_schmid_leiman(
        general, group_loadings, uniqueness, corr
    )
    reversed_items = tuple(names[j] for j in np.flatnonzero(signs < 0.0))
    if reversed_items:
        warnings.warn(
            f"Item(s) {list(reversed_items[:5])}{' ...' if len(reversed_items) > 5 else ''} "
            "load negatively on the general factor and were reversed before computing the "
            "omega coefficients (as psych's omega() with flip = TRUE).",
            FlexpycttWarning,
            stacklevel=stacklevel,
        )
    group = pd.DataFrame(
        rows, index=factors, columns=["n_items", "omega_total", "omega_general", "omega_group"]
    ).astype({"n_items": int})
    return HierarchicalOmegaResult(
        omega_hierarchical=omega_h,
        omega_total=omega_t,
        explained_common_variance=ecv,
        table=transformed.table,
        group=group,
        loadings=rotated.loadings,
        factor_correlations=rotated.factor_correlations,
        second_order_loadings=transformed.second_order_loadings,
        correlation=pd.DataFrame(corr, index=names, columns=names),
        reversed_items=reversed_items,
        method=method,
        rotation=rotation,
        converged=bool(first_converged and rotated.converged and transformed.converged),
        heywood=bool(first_heywood or transformed.heywood),
        n_factors=k,
        n_items=p,
        n_obs=n_obs,
    )


def hierarchical_omega(
    data: pd.DataFrame | np.ndarray,
    *,
    n_factors: int = 3,
    rotation: ObliqueRotation = "oblimin",
    method: EFAMethod = "uls",
    correlation: OmegaCorrelation = "pearson",
    missing: MissingRule = "pairwise",
    normalize: bool = False,
    n_starts: int = 1,
    rng: np.random.Generator | int | None = None,
) -> HierarchicalOmegaResult:
    r"""Hierarchical omega and omega total from a Schmid–Leiman solution.

    ``n_factors`` factors are fitted to the item correlation matrix :math:`R`
    (:func:`~flexpyctt.efa`) and rotated obliquely to the pattern :math:`F` with factor
    correlations :math:`\Phi` (:func:`~flexpyctt.factor_rotation`); one general factor is
    fitted to :math:`\Phi` and the Schmid–Leiman transformation
    (:func:`~flexpyctt.schmid_leiman`; Schmid & Leiman, 1957) gives the loadings
    :math:`g_j` on the general factor and :math:`f^*_{jr}` on the group factors. Then

    .. math::
        \omega_h=\frac{(\sum_js_jg_j)^2}{\mathbf s^\top R\,\mathbf s},\qquad
        \omega_t=1-\frac{\sum_ju_j^2}{\mathbf s^\top R\,\mathbf s},\qquad
        \mathrm{ECV}=\frac{\sum_jg_j^2}{\sum_jg_j^2+\sum_{j,r}f^{*2}_{jr}},

    with :math:`u_j^2=1-(F\Phi F^\top)_{jj}` and :math:`s_j=\operatorname{sign}(g_j)`
    (McDonald, 1999; Zinbarg, Revelle, Yovel & Li, 2005; Revelle & Zinbarg, 2009).
    :math:`\omega_h` is the share of the variance of the total of the standardized items that
    is due to the general factor, :math:`\omega_t` the share due to all common factors
    (:math:`\omega_h\le\omega_t\le1` when the factor model reproduces :math:`R`). For each
    group factor, with :math:`I_r` the items whose largest absolute group loading is on it and
    :math:`V_r` the variance of their total,
    ``omega_general`` is :math:`(\sum_{I_r}s_jg_j)^2/V_r`, ``omega_group`` is
    :math:`(\sum_{I_r}s_jf^*_{jr})^2/V_r` and ``omega_total`` their sum.

    This is psych's ``omega(nfactors = , fm = "minres", rotate = "oblimin")``: its
    ``omega_h``, ``omega.tot``, ``ECV``, ``schmid$sl`` and ``omega.group``, with its defaults
    ``flip = TRUE``, ``option = "equal"`` and ``covar = FALSE``, and with ``n.rotations = 1``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of item scores; NaN is missing.
    n_factors : int, default 3
        Number of group factors. Three or more identify the general factor. With two it is
        not identified and the two second-order loadings are set equal. With one, the factor
        is the general factor, ``omega_total`` is :func:`~flexpyctt.coefficient_omega` and
        ``omega_hierarchical`` is :math:`(\sum_j|\lambda_j|)^2/\mathbf s^\top R\mathbf s`.
    rotation : {"oblimin", "geomin", "promax"}, default "oblimin"
        The oblique rotation, with the defaults of :func:`~flexpyctt.factor_rotation`
        (``"oblimin"`` is quartimin).
    method : {"uls", "ml"}, default "uls"
        Estimator of the first-order solution.
    correlation : {"pearson", "polychoric"}, default "pearson"
        ``"pearson"``: Pearson correlations; ``"polychoric"``: :func:`~flexpyctt.polychoric`
        (tetrachoric for 0 / 1 items) with its defaults.
    missing : {"pairwise", "listwise"}, default "pairwise"
        ``"pairwise"`` uses every available pair of responses; ``"listwise"`` drops
        respondents with a missing response first.
    normalize : bool, default False
        Kaiser normalization in the rotation.
    n_starts : int, default 1
        Number of starts of the rotation: the unrotated solution, then random ones.
    rng : numpy.random.Generator or int, optional
        Generator or seed for the random starts.

    Returns
    -------
    HierarchicalOmegaResult

    Raises
    ------
    SpecificationError
        If the data are not numeric, an item is constant, a correlation is undefined, or an
        option is invalid (an orthogonal rotation, or more factors than the items allow).

    Warns
    -----
    FlexpycttWarning
        If some items load negatively on the general factor and were reversed, or with two
        group factors (the general factor is not identified).
    NotPositiveDefiniteWarning
        If the correlation matrix was smoothed before the factor analysis.
    HeywoodWarning
        If a uniqueness of the first-order solution or a second-order loading is at its bound.
    ConvergenceWarning
        If the factor analysis, the rotation or the second-order factor analysis did not
        converge.

    Notes
    -----
    The coefficients depend on the number of factors, the estimator and the rotation, and a
    rotation may have several local minima (``n_starts``). :math:`\omega_h` is not a lower
    bound to reliability; :math:`\omega_t` is an estimate of the reliability of the total when
    the factor model holds. Coefficient alpha lies between them when the items have group
    factors (Zinbarg et al., 2005).

    References
    ----------
    McDonald, R. P. (1999). *Test theory: A unified treatment*. Lawrence Erlbaum.

    Revelle, W., & Zinbarg, R. E. (2009). Coefficients alpha, beta, omega, and the glb:
    Comments on Sijtsma. *Psychometrika, 74*, 145-154.

    Schmid, J., & Leiman, J. M. (1957). The development of hierarchical factor solutions.
    *Psychometrika, 22*, 53-61.

    Zinbarg, R. E., Revelle, W., Yovel, I., & Li, W. (2005). Cronbach's alpha, Revelle's
    beta, and McDonald's omega_h: Their relations with each other and two alternative
    conceptualizations of reliability. *Psychometrika, 70*, 123-133.
    """
    if correlation not in _OMEGA_CORRELATIONS:
        raise SpecificationError(
            f"Unknown correlation={correlation!r}; use 'pearson' or 'polychoric'."
        )
    names, values = _coerce_scores(data, what="hierarchical_omega", min_items=3)
    values = _apply_missing_rule(values, missing)
    _check_items(names, values)
    if correlation == "polychoric":
        corr = polychoric(pd.DataFrame(values, columns=names)).correlation.to_numpy(
            dtype=np.float64
        )
    else:
        corr, smoothed = smooth_correlation(_pearson(values))
        if smoothed:
            warnings.warn(
                "The pairwise Pearson correlation matrix was not positive definite and was "
                "smoothed.",
                NotPositiveDefiniteWarning,
                stacklevel=2,
            )
    return _hierarchical_omega(
        names,
        corr,
        n_obs=int(values.shape[0]),
        n_factors=n_factors,
        method=method,
        rotation=rotation,
        normalize=normalize,
        n_starts=n_starts,
        rng=rng,
        stacklevel=3,
    )
