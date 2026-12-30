"""Lower bounds to reliability from the item covariance matrix (DESIGN.md §12).

Split-half reliability for a given split (:func:`split_half`), Guttman's six lower bounds
(:func:`guttman_lambda`), with the best, worst and average split-half coefficient, and Revelle's
beta (:func:`revelle_beta`), the worst split-half coefficient over splits of any sizes on the
item correlation matrix. Coefficients alpha and omega are in :mod:`flexpyctt.item_analysis`.
NumPy / pandas only.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Literal

import numpy as np
import pandas as pd

from flexpyctt.errors import NotPositiveDefiniteWarning, SpecificationError
from flexpyctt.item_analysis import (
    MissingRule,
    _apply_missing_rule,
    _check_items,
    _coerce_scores,
    _pairwise_covariance,
)

__all__ = [
    "GuttmanResult",
    "RevelleBetaResult",
    "SplitHalfResult",
    "guttman_lambda",
    "revelle_beta",
    "split_half",
]

RevelleMethod = Literal["auto", "exhaustive", "hcsvd"]

_REVELLE_METHODS = ("auto", "exhaustive", "hcsvd")
_ENUMERATION_CHUNK = 1 << 15
_SPARSE_MAX_ITER = 500
_SPARSE_TOL = 1e-8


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


# --------------------------------------------------------------------------------------------
# Split-half reliability
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitHalfResult:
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
class GuttmanResult:
    """Result of :func:`guttman_lambda`.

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
        generator = np.random.default_rng(rng)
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
        Random generator or seed, used only when the splits are sampled.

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
    lambda5 = lambda1 + 2.0 * float(np.sqrt(np.max(np.sum(off**2, axis=0)))) / total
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
    )


# --------------------------------------------------------------------------------------------
# Revelle's beta
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RevelleBetaResult:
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
