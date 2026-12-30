"""Conditional standard errors of measurement from observed scores.

:func:`conditional_sem` estimates the standard error of measurement at each total score with
classical methods: Lord's binomial error model, Keats' correction of it, the within-score-group
analysis of variance, the Feldt–Qualls part-test estimate, Mollenkopf's polynomial
smoothing and Thorndike's half-test difference. NumPy / SciPy / pandas only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from flexpyctt.errors import SpecificationError
from flexpyctt.item_analysis import _alpha, _coerce_scores

__all__ = ["CSEMResult", "conditional_sem"]

CSEMMethod = Literal["lord", "keats", "anova", "feldt_qualls", "mollenkopf", "thorndike"]
PartsLike = Sequence[Sequence[str | int]]

_METHODS = ("lord", "keats", "anova", "feldt_qualls", "mollenkopf", "thorndike")
_PART_METHODS = ("feldt_qualls", "mollenkopf", "thorndike")


@dataclass(frozen=True)
class CSEMResult:
    r"""Result of :func:`conditional_sem`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per total score (index ``score``): ``n``, the respondents with that score, and
        ``csem``, the conditional standard error of measurement. ``"lord"`` and ``"keats"`` list
        every score from 0 to the number of items; the other methods list the observed scores.
        ``csem`` is NaN where it is not estimable (``"anova"`` and ``"thorndike"`` with a single
        respondent). With ``confidence_level``, also ``lower`` and ``upper``.
    method : str
        The method used.
    sem : float
        Root of the mean conditional error variance over the respondents whose score has an
        estimate, :math:`\sqrt{\sum_x n_x\,\mathrm{CSEM}(x)^2/\sum_x n_x}`.
    n_items : int
        Number of items.
    n_obs : int
        Respondents used (complete rows).
    reliability : float or None
        ``"keats"``: the reliability :math:`\rho_{XX'}` used (KR-20 unless given).
    kr21 : float or None
        ``"keats"``: KR-21.
    coefficients : numpy.ndarray or None
        ``"mollenkopf"``: polynomial coefficients of the error variance in the total score,
        constant first.
    confidence_level : float or None
        Level of the ``lower`` / ``upper`` band, if requested.
    """

    table: pd.DataFrame
    method: str
    sem: float
    n_items: int
    n_obs: int
    reliability: float | None = None
    kr21: float | None = None
    coefficients: np.ndarray | None = None
    confidence_level: float | None = None


def _resolve_parts(parts: PartsLike | None, names: list[str]) -> list[list[int]]:
    """Return the item positions of each part; the parts must split the items evenly."""
    n_items = len(names)
    if parts is None:
        return [[j] for j in range(n_items)]
    if isinstance(parts, (str, bytes)) or not isinstance(parts, Sequence):
        raise SpecificationError("parts must be a sequence of sequences of item names or indices.")
    position = {name: j for j, name in enumerate(names)}
    resolved: list[list[int]] = []
    for part in parts:
        if isinstance(part, (str, bytes)) or not isinstance(part, Sequence):
            raise SpecificationError(
                "parts must be a sequence of sequences of item names or indices."
            )
        members: list[int] = []
        for item in part:
            if isinstance(item, str):
                if item not in position:
                    raise SpecificationError(f"parts names an unknown item {item!r}.")
                members.append(position[item])
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                if not 0 <= int(item) < n_items:
                    raise SpecificationError(
                        f"parts has item index {int(item)} outside 0..{n_items - 1}."
                    )
                members.append(int(item))
            else:
                raise SpecificationError(
                    f"parts must hold item names or integer positions, got {item!r}."
                )
        resolved.append(members)
    if len(resolved) < 2:
        raise SpecificationError(f"parts needs at least two parts, got {len(resolved)}.")
    flat = sorted(j for members in resolved for j in members)
    if flat != list(range(n_items)):
        raise SpecificationError("parts must assign every item to exactly one part.")
    if len({len(members) for members in resolved}) != 1:
        raise SpecificationError(
            "parts must have the same number of items each: the part-test estimate assumes "
            f"parts of equal length, got lengths {[len(members) for members in resolved]}."
        )
    return resolved


def _person_error_variance(values: np.ndarray, parts: list[list[int]]) -> np.ndarray:
    """Feldt–Qualls estimate of each respondent's error variance of the total score."""
    part_scores = np.column_stack([values[:, members].sum(axis=1) for members in parts])
    k = part_scores.shape[1]
    centred = part_scores - part_scores.mean(axis=0)
    residual = centred - centred.mean(axis=1, keepdims=True)
    out: np.ndarray = k / (k - 1) * (residual**2).sum(axis=1)
    return out


def _group_mean(values: np.ndarray, inverse: np.ndarray, counts: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.bincount(inverse, weights=values, minlength=counts.size) / counts
    return out


def conditional_sem(
    data: pd.DataFrame | np.ndarray,
    *,
    method: CSEMMethod = "lord",
    parts: PartsLike | None = None,
    degree: int = 2,
    reliability: float | None = None,
    confidence_level: float | None = None,
) -> CSEMResult:
    r"""Conditional standard error of measurement (CSEM) at each total score.

    Let :math:`X_p=\sum_j x_{pj}` be the total score of respondent :math:`p` on :math:`J` items.

    ``"lord"`` (Lord, 1955; 0 / 1 items). Under the binomial error model the error variance of a
    number-correct score :math:`x` is

    .. math::
        \hat\sigma^2_{E\mid x}=\frac{x\,(J-x)}{J-1}.

    ``"keats"`` (Keats, 1957; 0 / 1 items). Lord's variance averages to
    :math:`\sigma_X^2(1-\mathrm{KR21})`; Keats rescales it to average to
    :math:`\sigma_X^2(1-\rho_{XX'})`:

    .. math::
        \hat\sigma^2_{E\mid x}=\frac{x\,(J-x)}{J-1}\cdot\frac{1-\rho_{XX'}}{1-\mathrm{KR21}},
        \qquad
        \mathrm{KR21}=\frac{J}{J-1}\Bigl(1-\frac{\bar X(J-\bar X)}{J\,\sigma_X^2}\Bigr),

    with :math:`\sigma_X^2` the variance of the total score with divisor :math:`N`, for which
    the average is exact. :math:`\rho_{XX'}` is KR-20 unless ``reliability`` is given.

    ``"anova"`` (Feldt, Steffen & Gupta, 1985). Among the :math:`n_x` respondents with total
    :math:`x`, the respondents-by-items analysis of variance has no between-respondent sum of
    squares, and :math:`J` times its residual mean square is

    .. math::
        \hat\sigma^2_{E\mid x}=\frac{J}{J-1}\sum_{j=1}^{J}s^2_{j\mid x},

    with :math:`s^2_{j\mid x}` the variance of item :math:`j` in that group (divisor
    :math:`n_x-1`).

    ``"feldt_qualls"`` (Feldt & Qualls, 1996). With the test split into :math:`k` parts of equal
    length and part scores :math:`X_{pi}`, each respondent has the estimate

    .. math::
        \hat\sigma^2_{E\mid p}=\frac{k}{k-1}\sum_{i=1}^{k}
        \bigl[(X_{pi}-\bar X_{\cdot i})-(\bar X_{p\cdot}-\bar X_{\cdot\cdot})\bigr]^2,

    and :math:`\hat\sigma^2_{E\mid x}` is its mean over the respondents with total :math:`x`.
    With two parts each estimate is the squared half-test difference, centred at its overall
    mean.

    ``"thorndike"`` (Thorndike, 1951). With two half tests and :math:`D_p=X_{p1}-X_{p2}`,

    .. math::
        \hat\sigma^2_{E\mid x}=\frac{1}{n_x-1}\sum_{p:\,X_p=x}(D_p-\bar D_x)^2,

    the variance of the half-test difference among the respondents with total :math:`x`,
    centred at their own mean :math:`\bar D_x`.

    ``"mollenkopf"`` (Mollenkopf, 1949; Feldt & Qualls, 1996). The same
    :math:`\hat\sigma^2_{E\mid p}` are regressed on a polynomial of degree ``degree`` in
    :math:`X_p` by least squares, and :math:`\hat\sigma^2_{E\mid x}` is the fitted value,
    set to 0 where it is negative.

    In every case :math:`\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}`. With
    ``confidence_level`` :math:`1-\gamma`, the table also has the normal-theory band

    .. math::
        x\pm z_{1-\gamma/2}\,\mathrm{CSEM}(x).

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of item scores; NaN is missing. At least two items. ``"lord"`` and
        ``"keats"`` need 0 / 1 items; the other methods also take ordered category scores.
    method : {"lord", "keats", "anova", "feldt_qualls", "mollenkopf"}, default "lord"
        The estimator, see above.
    parts : sequence of sequences of str or int, optional
        ``"feldt_qualls"`` and ``"mollenkopf"``: the items (column names or 0-based positions)
        of each part. Every item belongs to exactly one part and the parts have equal length.
        Default: each item is its own part. ``"thorndike"`` needs exactly two parts, and has no
        default.
    degree : int, default 2
        ``"mollenkopf"``: degree of the polynomial, at least 1 and below the number of distinct
        observed total scores.
    reliability : float, optional
        ``"keats"``: :math:`\rho_{XX'}`, in [0, 1). Default: KR-20 of ``data``.
    confidence_level : float, optional
        Level, in (0, 1), of the band added to the table as ``lower`` and ``upper``.

    Returns
    -------
    CSEMResult

    Raises
    ------
    SpecificationError
        If an option is out of range or does not apply to ``method``, the data are not numeric,
        the items are not 0 / 1 where the method needs it, or the total score does not vary.

    Notes
    -----
    A total score needs every item, so rows with a missing score are dropped; ``n_obs`` counts
    the rows used.

    These are csemTools' ``csemBinom`` (``"Lord"``, ``"LordKeats"``), ``csemFSG``,
    ``csemFeldtQualls``, ``csemMF`` and ``csemThorndike``. csemTools also cuts its band off at
    the lowest and highest observed score; the band here is not cut off. csemTools omits
    scores with a single respondent; ``"feldt_qualls"`` reports them, as one respondent's
    :math:`\hat\sigma^2_{E\mid p}` is already an estimate.

    References
    ----------
    Feldt, L. S., & Qualls, A. L. (1996). Estimation of measurement error variance at specific
    score levels. *Journal of Educational Measurement, 33*(2), 141–156.

    Feldt, L. S., Steffen, M., & Gupta, N. C. (1985). A comparison of five methods for
    estimating the standard error of measurement at specific score levels. *Applied
    Psychological Measurement, 9*(4), 351–361.

    Keats, J. A. (1957). Estimation of error variances of test scores. *Psychometrika, 22*(1),
    29–41.

    Lord, F. M. (1955). Estimating test reliability. *Educational and Psychological
    Measurement, 15*(4), 325–336.

    Mollenkopf, W. G. (1949). Variation of the standard error of measurement. *Psychometrika,
    14*(3), 189–229.

    Thorndike, R. L. (1951). Reliability. In E. F. Lindquist (Ed.), *Educational measurement*
    (pp. 560–620). American Council on Education.
    """
    if method not in _METHODS:
        raise SpecificationError(f"method must be one of {_METHODS}, got {method!r}.")
    if parts is not None and method not in _PART_METHODS:
        raise SpecificationError(f"parts applies only to method in {_PART_METHODS}.")
    if method == "thorndike" and parts is None:
        raise SpecificationError('method="thorndike" needs parts= with the two half tests.')
    if confidence_level is not None and not 0.0 < confidence_level < 1.0:
        raise SpecificationError(f"confidence_level must be in (0, 1), got {confidence_level!r}.")
    if reliability is not None and method != "keats":
        raise SpecificationError('reliability applies only to method="keats".')
    names, raw = _coerce_scores(data, what="conditional_sem", min_items=2)
    values = raw[~np.isnan(raw).any(axis=1)]
    n_obs, n_items = int(values.shape[0]), len(names)
    if n_obs < 2:
        raise SpecificationError(
            f"Fewer than two complete respondents ({n_obs} of {raw.shape[0]})."
        )
    total = values.sum(axis=1)
    if np.ptp(total) == 0.0:
        raise SpecificationError("The total score does not vary across respondents.")

    rho: float | None = None
    kr21: float | None = None
    coefficients: np.ndarray | None = None

    if method in ("lord", "keats"):
        if not np.isin(values, (0.0, 1.0)).all():
            raise SpecificationError(f"method={method!r} needs items scored 0 / 1.")
        scores = np.arange(n_items + 1, dtype=np.float64)
        counts = np.bincount(total.astype(np.int64), minlength=n_items + 1)
        variance = scores * (n_items - scores) / (n_items - 1)
        if method == "keats":
            if reliability is None:
                rho = _alpha(np.cov(values, rowvar=False))
                if rho < 0.0:
                    raise SpecificationError(
                        f"KR-20 is negative ({rho:.4g}); pass reliability= to use another estimate."
                    )
            else:
                rho = float(reliability)
                if not 0.0 <= rho < 1.0:
                    raise SpecificationError(f"reliability must be in [0, 1), got {reliability!r}.")
            mean = float(total.mean())
            kr21 = (
                n_items / (n_items - 1) * (1.0 - mean * (n_items - mean) / (n_items * total.var()))
            )
            variance = variance * (1.0 - rho) / (1.0 - kr21)
    else:
        scores, inverse, counts = np.unique(total, return_inverse=True, return_counts=True)
        if method == "anova":
            sq = _group_mean(((values**2).sum(axis=1)), inverse, counts)
            item_means = np.column_stack(
                [_group_mean(values[:, j], inverse, counts) for j in range(n_items)]
            )
            within = (sq - (item_means**2).sum(axis=1)) * counts
            with np.errstate(invalid="ignore", divide="ignore"):
                variance = np.where(
                    counts > 1, n_items / (n_items - 1) * within / (counts - 1), np.nan
                )
            variance = np.where(variance < 0.0, 0.0, variance)  # rounding at exact zeros
        elif method == "thorndike":
            halves = _resolve_parts(parts, names)
            if len(halves) != 2:
                raise SpecificationError(
                    f'method="thorndike" needs exactly two parts, got {len(halves)}.'
                )
            difference = values[:, halves[0]].sum(axis=1) - values[:, halves[1]].sum(axis=1)
            centred = difference - _group_mean(difference, inverse, counts)[inverse]
            within = _group_mean(centred**2, inverse, counts) * counts
            with np.errstate(invalid="ignore", divide="ignore"):
                variance = np.where(counts > 1, within / (counts - 1), np.nan)
        else:
            person = _person_error_variance(values, _resolve_parts(parts, names))
            if method == "feldt_qualls":
                variance = _group_mean(person, inverse, counts)
            else:
                if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
                    raise SpecificationError(f"degree must be an integer, got {degree!r}.")
                if not 1 <= degree < scores.size:
                    raise SpecificationError(
                        f"degree must be at least 1 and below the number of distinct total "
                        f"scores ({scores.size}), got {degree}."
                    )
                # Centre and scale the score so the Vandermonde matrix is well conditioned.
                centre, scale = float(total.mean()), float(total.std())
                fit = np.polynomial.Polynomial.fit(
                    total, person, int(degree), domain=[centre - scale, centre + scale]
                )
                coefficients = np.asarray(fit.convert().coef, dtype=np.float64)
                variance = np.maximum(fit(scores), 0.0)

    estimable = (counts > 0) & ~np.isnan(variance)
    sem = float(np.sqrt((counts[estimable] * variance[estimable]).sum() / counts[estimable].sum()))
    index = pd.Index(
        scores.astype(np.int64) if np.all(scores == np.round(scores)) else scores, name="score"
    )
    csem = np.sqrt(variance)
    table = pd.DataFrame({"n": counts.astype(np.int64), "csem": csem}, index=index)
    if confidence_level is not None:
        half_width = float(norm.ppf(0.5 + confidence_level / 2.0)) * csem
        table["lower"] = scores - half_width
        table["upper"] = scores + half_width
    return CSEMResult(
        table=table,
        method=method,
        sem=sem,
        n_items=n_items,
        n_obs=n_obs,
        reliability=rho,
        kr21=kr21,
        coefficients=coefficients,
        confidence_level=None if confidence_level is None else float(confidence_level),
    )
