"""Conditional standard errors of measurement from observed scores.

:func:`conditional_sem` estimates the standard error of measurement at each total score with
classical methods: Lord's binomial error model, Keats' correction of it, Lord's compound
binomial (strong true score) model, the within-score-group analysis of variance, the
Feldt–Qualls part-test estimate, Mollenkopf's polynomial smoothing, Thorndike's half-test
difference and a bootstrap over items; with a raw-to-scale conversion it also gives the
standard error of the scale scores. NumPy / SciPy / pandas only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from flexpyctt._result import ResultMixin
from flexpyctt._validation import as_generator
from flexpyctt.errors import SpecificationError
from flexpyctt.item_analysis import _alpha, _coerce_scores

__all__ = ["CSEMResult", "conditional_sem"]

CSEMMethod = Literal[
    "lord",
    "keats",
    "compound_binomial",
    "anova",
    "feldt_qualls",
    "mollenkopf",
    "thorndike",
    "bootstrap",
]
"""Estimators of :func:`conditional_sem` (``method``)."""
ScaleMethod = Literal["binomial", "slope"]
"""Procedures for the CSEM of scale scores (``scale_method``)."""
PartsLike = Sequence[Sequence[str | int]]
"""What ``parts`` and ``strata`` accept: sets of items, by name or position."""
ScaleLike = Mapping[int, float] | pd.Series | Sequence[float] | np.ndarray
"""What ``scale`` accepts: the scale score of each raw score."""

_METHODS = (
    "lord",
    "keats",
    "compound_binomial",
    "anova",
    "feldt_qualls",
    "mollenkopf",
    "thorndike",
    "bootstrap",
)
_BINARY_METHODS = ("lord", "keats", "compound_binomial")
_PART_METHODS = ("feldt_qualls", "mollenkopf", "thorndike")
_SCALE_METHODS = ("binomial", "slope")
# Cells (respondents x replications) of bootstrap totals held at once.
_BOOTSTRAP_BLOCK = 4_000_000


@dataclass(frozen=True)
class CSEMResult(ResultMixin):
    r"""Result of :func:`conditional_sem`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per total score (index ``score``): ``n``, the respondents with that score, and
        ``csem``, the conditional standard error of measurement. ``"lord"`` and ``"keats"`` list
        every score from 0 to the number of items; the other methods list the observed scores.
        ``csem`` is NaN where it is not estimable (``"anova"`` and ``"thorndike"`` with a single
        respondent). With ``confidence_level``, also ``lower`` and ``upper``. With ``scale``,
        also ``scale``, the scale score of the raw score, and ``scale_csem``, the conditional
        standard error of measurement of the scale score.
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
    lord_k : float or None
        ``"compound_binomial"``: Lord's :math:`k`.
    n_replications : int or None
        ``"bootstrap"``: number of replications.
    scale_method : str or None
        With ``scale``: ``"binomial"`` or ``"slope"``.
    scale_sem : float or None
        With ``scale``: root of the mean conditional error variance of the scale scores over
        the respondents whose score has an estimate.
    scale_reliability : float or None
        With ``scale``: :math:`1-\mathrm{scale\_sem}^2/\sigma_S^2`, with :math:`\sigma_S^2` the
        variance (divisor :math:`N`) of the respondents' scale scores; NaN if they do not vary.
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
    lord_k: float | None = None
    n_replications: int | None = None
    scale_method: str | None = None
    scale_sem: float | None = None
    scale_reliability: float | None = None


def _resolve_item_sets(sets: PartsLike, names: list[str], what: str) -> list[list[int]]:
    """Return the item positions of each set; every item belongs to exactly one set."""
    n_items = len(names)
    if isinstance(sets, (str, bytes)) or not isinstance(sets, Sequence):
        raise SpecificationError(
            f"{what} must be a sequence of sequences of item names or indices."
        )
    position = {name: j for j, name in enumerate(names)}
    resolved: list[list[int]] = []
    for part in sets:
        if isinstance(part, (str, bytes)) or not isinstance(part, Sequence):
            raise SpecificationError(
                f"{what} must be a sequence of sequences of item names or indices."
            )
        members: list[int] = []
        for item in part:
            if isinstance(item, str):
                if item not in position:
                    raise SpecificationError(f"{what} names an unknown item {item!r}.")
                members.append(position[item])
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                if not 0 <= int(item) < n_items:
                    raise SpecificationError(
                        f"{what} has item index {int(item)} outside 0..{n_items - 1}."
                    )
                members.append(int(item))
            else:
                raise SpecificationError(
                    f"{what} must hold item names or integer positions, got {item!r}."
                )
        resolved.append(members)
    flat = sorted(j for members in resolved for j in members)
    if flat != list(range(n_items)):
        raise SpecificationError(f"{what} must assign every item to exactly one set.")
    return resolved


def _resolve_parts(parts: PartsLike | None, names: list[str]) -> list[list[int]]:
    """Return the item positions of each part; the parts must split the items evenly."""
    if parts is None:
        return [[j] for j in range(len(names))]
    resolved = _resolve_item_sets(parts, names, "parts")
    if len(resolved) < 2:
        raise SpecificationError(f"parts needs at least two parts, got {len(resolved)}.")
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


def _resolve_strata(strata: PartsLike | None, names: list[str]) -> list[list[int]]:
    """Return the item positions of each stratum of the bootstrap (all items without strata)."""
    if strata is None:
        return [list(range(len(names)))]
    resolved = _resolve_item_sets(strata, names, "strata")
    if min(len(members) for members in resolved) < 2:
        raise SpecificationError(
            "strata must have at least two items each, got lengths "
            f"{[len(members) for members in resolved]}."
        )
    return resolved


def _bootstrap_error_variance(
    values: np.ndarray, strata: list[list[int]], n_replications: int, generator: np.random.Generator
) -> np.ndarray:
    """Each respondent's bootstrap error variance of the total, resampling items in strata."""
    n_obs = values.shape[0]
    out = np.zeros(n_obs)
    block = max(1, _BOOTSTRAP_BLOCK // n_replications)
    for members in strata:
        size = len(members)
        # counts[b, j]: how often item j of the stratum is drawn in replication b.
        counts = generator.multinomial(size, np.full(size, 1.0 / size), size=n_replications)
        weights = counts.T.astype(np.float64)
        sub = values[:, members]
        for start in range(0, n_obs, block):
            totals = sub[start : start + block] @ weights
            out[start : start + block] += size / (size - 1) * totals.var(axis=1, ddof=1)
    return out


def _resolve_scale(scale: ScaleLike, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the raw scores (consecutive integers) and scale scores of the conversion."""
    if isinstance(scale, (str, bytes)):
        raise SpecificationError("scale must map raw scores to scale scores.")
    try:
        if isinstance(scale, pd.Series):
            raw = np.asarray(scale.index, dtype=np.float64)
            converted = scale.to_numpy(dtype=np.float64)
        elif isinstance(scale, Mapping):
            raw = np.asarray(list(scale.keys()), dtype=np.float64)
            converted = np.asarray(list(scale.values()), dtype=np.float64)
        else:
            converted = np.asarray(scale, dtype=np.float64)
            raw = np.arange(converted.size, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SpecificationError(f"scale must hold numeric raw and scale scores: {exc}") from exc
    if converted.ndim != 1 or converted.size < 2:
        raise SpecificationError("scale must be one-dimensional with at least two raw scores.")
    if not np.isfinite(converted).all() or not np.isfinite(raw).all():
        raise SpecificationError("scale must not hold missing or infinite values.")
    order = np.argsort(raw, kind="stable")
    raw, converted = raw[order], converted[order]
    if np.any(raw != np.round(raw)) or np.any(np.diff(raw) != 1.0):
        raise SpecificationError("The raw scores of scale must be consecutive integers.")
    if np.any(scores != np.round(scores)):
        raise SpecificationError("scale needs integer total scores.")
    if scores.min() < raw[0] or scores.max() > raw[-1]:
        raise SpecificationError(
            f"scale covers the raw scores {int(raw[0])}..{int(raw[-1])}, but the table has "
            f"{int(scores.min())}..{int(scores.max())}."
        )
    return raw, converted


def conditional_sem(
    data: pd.DataFrame | np.ndarray,
    *,
    method: CSEMMethod = "lord",
    parts: PartsLike | None = None,
    degree: int = 2,
    reliability: float | None = None,
    confidence_level: float | None = None,
    strata: PartsLike | None = None,
    n_replications: int = 1000,
    rng: np.random.Generator | int | None = None,
    scale: ScaleLike | None = None,
    scale_method: ScaleMethod | None = None,
    half_width: int | None = None,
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

    ``"compound_binomial"`` (Lord, 1965; Feldt, Steffen & Gupta, 1985; 0 / 1 items). Lord's
    strong true score model lets the items differ in difficulty: given the true proportion
    correct :math:`\zeta`, the score follows the two-term approximation of the compound binomial
    distribution, whose variance is :math:`(J-2k)\,\zeta(1-\zeta)`. With Lord's estimate of the
    binomial part,

    .. math::
        \hat\sigma^2_{E\mid x}=\frac{x\,(J-x)}{J-1}\Bigl(1-\frac{2k}{J}\Bigr),
        \qquad
        k=\frac{J^2(J-1)\,s_p^2}{2\,\bigl[\bar X(J-\bar X)-\sigma_X^2-J\,s_p^2\bigr]},

    with :math:`s_p^2` the variance of the item proportions correct (divisor :math:`J`) and
    :math:`\sigma_X^2` the variance of the total (divisor :math:`N`). This :math:`k` is the
    value for which the mean error variance of the model is :math:`\sigma_X^2(1-\mathrm{KR20})`.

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

    ``"bootstrap"`` (Colton, Gao & Kolen, 1997; Brennan, 1998). In each of :math:`B` =
    ``n_replications`` replications the items are drawn with replacement, :math:`J_h` of the
    :math:`J_h` items of each stratum :math:`h` (all items are one stratum without ``strata``),
    the same draw for every respondent, and the subtotals :math:`X^*_{phb}` on the drawn items
    are computed:

    .. math::
        \hat\sigma^2_{E\mid p}=\sum_h\frac{J_h}{J_h-1}\cdot\frac{1}{B-1}
        \sum_{b=1}^{B}\bigl(X^*_{phb}-\bar X^*_{ph\cdot}\bigr)^2,

    and :math:`\hat\sigma^2_{E\mid x}` is its mean over the respondents with total :math:`x`.
    The factor :math:`J_h/(J_h-1)` removes the bias of the bootstrap variance: as
    :math:`B\to\infty` the estimate tends to :math:`\sum_hJ_h\,s^2_{ph}`, with
    :math:`s^2_{ph}` the variance (divisor :math:`J_h-1`) of the respondent's item scores in
    the stratum, which is Lord's :math:`x(J-x)/(J-1)` for 0 / 1 items without strata.

    In every case :math:`\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}`. With
    ``confidence_level`` :math:`1-\gamma`, the table also has the normal-theory band

    .. math::
        x\pm z_{1-\gamma/2}\,\mathrm{CSEM}(x).

    **Scale scores.** With ``scale``, a conversion :math:`s(x)` of raw scores to scale scores,
    the table also has the conditional standard error of measurement of the scale score.
    ``"binomial"`` (Brennan & Lee, 1999; with ``method="lord"``) maps the binomial distribution
    of the raw score at the observed proportion correct through the conversion:

    .. math::
        \hat\sigma^2_{E(S)\mid x}=\frac{J}{J-1}\Bigl[\sum_{i=0}^{J}s(i)^2\,b(i;J,x/J)
        -\Bigl(\sum_{i=0}^{J}s(i)\,b(i;J,x/J)\Bigr)^2\Bigr],

    with :math:`b(i;J,\pi)` the binomial probability; for a linear conversion it is Lord's
    value times the squared slope. ``"slope"`` (Feldt & Qualls, 1998, the approximation
    method; any ``method``) multiplies the raw-score CSEM by the slope of the conversion over
    :math:`x\pm C`, with :math:`C` = ``half_width``, cut off at the ends
    :math:`[x_{\min},x_{\max}]` of the conversion:

    .. math::
        \mathrm{CSEM}_S(x)=\Bigl|\frac{s(u)-s(l)}{u-l}\Bigr|\,\mathrm{CSEM}(x),\qquad
        u=\min(x+C,\,x_{\max}),\quad l=\max(x-C,\,x_{\min}).

    The scale-score reliability is :math:`1-\overline{\sigma^2_{E(S)}}/\sigma_S^2`, with the mean
    of the conditional error variances over the respondents and :math:`\sigma_S^2` the
    variance of their scale scores (Brennan & Lee, 1999).

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of item scores; NaN is missing. At least two items. ``"lord"``,
        ``"keats"`` and ``"compound_binomial"`` need 0 / 1 items; the other methods also take
        ordered category scores.
    method : {"lord", "keats", "compound_binomial", "anova", "feldt_qualls", "mollenkopf", \
"thorndike", "bootstrap"}, default "lord"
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
    strata : sequence of sequences of str or int, optional
        ``"bootstrap"``: the items (column names or 0-based positions) of each stratum, within
        which the items are resampled. Every item belongs to exactly one stratum; each stratum
        has at least two items; the strata may differ in length. Default: one stratum.
    n_replications : int, default 1000
        ``"bootstrap"``: number of replications, at least 2.
    rng : numpy.random.Generator or int, optional
        ``"bootstrap"``: random number generator, or an integer seed. The same seed gives the
        same result.
    scale : mapping, pandas.Series or sequence of float, optional
        Raw-to-scale conversion: a mapping or Series from raw score to scale score, or a
        sequence read as the scale scores of the raw scores 0, 1, .... The raw scores must be
        consecutive integers and include every score of the table.
    scale_method : {"binomial", "slope"}, optional
        How the scale-score CSEM is computed, see above. Default: ``"binomial"`` with
        ``method="lord"``, to which it is restricted, and ``"slope"`` otherwise.
    half_width : int, optional
        ``"slope"``: :math:`C`, a positive integer. Default: 1.5 times the mean of the
        raw-score CSEMs of the table, rounded, at least 1.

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

    ``"bootstrap"`` is csemTools' ``csemBoots`` times :math:`\sqrt{J/(J-1)}`: csemTools does
    not remove the bias. ``scale_method="slope"`` is its ``scaleCSEM(method = "approx")``.
    csemTools' ``csemStrong`` does not use Lord's :math:`k` (it has
    :math:`\sum_jp_j(1-p_j)` where :math:`k` has :math:`J\,s_p^2`, and other divisors), so
    ``"compound_binomial"`` differs from it. Lord's :math:`k` is that of betafunctions'
    ``Lords.k`` when the variance of the total has the divisor :math:`N`; ``Lords.k`` itself
    uses :math:`N-1`.

    References
    ----------
    Brennan, R. L. (1998). Raw-score conditional standard errors of measurement in
    generalizability theory. *Applied Psychological Measurement, 22*(4), 307–331.

    Brennan, R. L., & Lee, W.-C. (1999). Conditional scale-score standard errors of measurement
    under binomial and compound binomial assumptions. *Educational and Psychological
    Measurement, 59*(1), 5–24.

    Colton, D. A., Gao, X., & Kolen, M. J. (1997). *Assessing the reliability of performance
    level scores using bootstrapping* (ACT Research Report 97-3). ACT.

    Feldt, L. S., & Qualls, A. L. (1998). Approximating scale score standard error of
    measurement from the raw score standard error. *Applied Measurement in Education, 11*(2),
    159–177.

    Feldt, L. S., & Qualls, A. L. (1996). Estimation of measurement error variance at specific
    score levels. *Journal of Educational Measurement, 33*(2), 141–156.

    Feldt, L. S., Steffen, M., & Gupta, N. C. (1985). A comparison of five methods for
    estimating the standard error of measurement at specific score levels. *Applied
    Psychological Measurement, 9*(4), 351–361.

    Keats, J. A. (1957). Estimation of error variances of test scores. *Psychometrika, 22*(1),
    29–41.

    Lord, F. M. (1955). Estimating test reliability. *Educational and Psychological
    Measurement, 15*(4), 325–336.

    Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
    239–270.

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
    if strata is not None and method != "bootstrap":
        raise SpecificationError('strata applies only to method="bootstrap".')
    if method == "bootstrap" and (
        isinstance(n_replications, bool)
        or not isinstance(n_replications, (int, np.integer))
        or n_replications < 2
    ):
        raise SpecificationError(
            f"n_replications must be an integer of at least 2, got {n_replications!r}."
        )
    if scale is None and (scale_method is not None or half_width is not None):
        raise SpecificationError("scale_method and half_width apply only with scale.")
    if scale is not None:
        if scale_method is None:
            scale_method = "binomial" if method == "lord" else "slope"
        if scale_method not in _SCALE_METHODS:
            raise SpecificationError(
                f"scale_method must be one of {_SCALE_METHODS}, got {scale_method!r}."
            )
        if scale_method == "binomial" and method != "lord":
            raise SpecificationError('scale_method="binomial" applies only to method="lord".')
        if half_width is not None:
            if scale_method != "slope":
                raise SpecificationError('half_width applies only to scale_method="slope".')
            if (
                isinstance(half_width, bool)
                or not isinstance(half_width, (int, np.integer))
                or half_width < 1
            ):
                raise SpecificationError(
                    f"half_width must be a positive integer, got {half_width!r}."
                )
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
    lord_k: float | None = None

    if method in _BINARY_METHODS:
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
        elif method == "compound_binomial":
            mean = float(total.mean())
            difficulty_variance = float(values.mean(axis=0).var())
            denominator = (
                mean * (n_items - mean) - float(total.var()) - (n_items * difficulty_variance)
            )
            if denominator <= 0.0:
                raise SpecificationError(
                    "Lord's k is not defined: the variance of the total score is too large "
                    "for the compound binomial model."
                )
            lord_k = n_items**2 * (n_items - 1) * difficulty_variance / (2.0 * denominator)
            variance = variance * max(1.0 - 2.0 * lord_k / n_items, 0.0)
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
        elif method == "bootstrap":
            person = _bootstrap_error_variance(
                values, _resolve_strata(strata, names), int(n_replications), as_generator(rng)
            )
            variance = _group_mean(person, inverse, counts)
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
                centre, spread = float(total.mean()), float(total.std())
                fit = np.polynomial.Polynomial.fit(
                    total, person, int(degree), domain=[centre - spread, centre + spread]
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
        band = float(norm.ppf(0.5 + confidence_level / 2.0)) * csem
        table["lower"] = scores - band
        table["upper"] = scores + band

    scale_sem: float | None = None
    scale_reliability: float | None = None
    if scale is not None:
        raw, converted = _resolve_scale(scale, scores)
        position = (scores - raw[0]).astype(np.int64)
        if scale_method == "binomial":
            if raw[0] > 0.0 or raw[-1] < n_items:
                raise SpecificationError(
                    f'scale_method="binomial" needs the scale scores of 0..{n_items}.'
                )
            first = int(-raw[0])
            on_scale = converted[first : first + n_items + 1]
            # probability[x, i] = b(i; J, x / J)
            probability = binom.pmf(scores[None, :], n_items, (scores / n_items)[:, None])
            centred = on_scale[None, :] - (probability @ on_scale)[:, None]
            scale_variance = n_items / (n_items - 1) * (probability * centred**2).sum(axis=1)
        else:
            if half_width is None:
                width = max(int(np.round(1.5 * np.nanmean(csem))), 1)
            else:
                width = int(half_width)
            last = raw.size - 1
            upper = np.minimum(position + width, last)
            lower = np.maximum(position - width, 0)
            slope = (converted[upper] - converted[lower]) / (upper - lower)
            scale_variance = slope**2 * variance
        table["scale"] = converted[position]
        table["scale_csem"] = np.sqrt(scale_variance)
        scale_sem = float(
            np.sqrt((counts[estimable] * scale_variance[estimable]).sum() / counts[estimable].sum())
        )
        observed = converted[(total - raw[0]).astype(np.int64)]
        scale_total_variance = float(observed.var())
        scale_reliability = (
            1.0 - scale_sem**2 / scale_total_variance if scale_total_variance > 0.0 else np.nan
        )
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
        lord_k=lord_k,
        n_replications=int(n_replications) if method == "bootstrap" else None,
        scale_method=scale_method,
        scale_sem=scale_sem,
        scale_reliability=scale_reliability,
    )
