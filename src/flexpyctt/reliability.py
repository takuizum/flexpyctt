"""Lower bounds to reliability from the item covariance matrix (DESIGN.md §12).

Split-half reliability for a given split (:func:`split_half`) and Guttman's six lower bounds
(:func:`guttman_lambda`), with the best, worst and average split-half coefficient. Coefficients
alpha and omega are in :mod:`flexpyctt.item_analysis`. NumPy / pandas only.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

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

__all__ = ["GuttmanResult", "SplitHalfResult", "guttman_lambda", "split_half"]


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
