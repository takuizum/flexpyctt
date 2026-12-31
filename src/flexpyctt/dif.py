"""Differential item functioning on observed scores (DESIGN.md §8).

:func:`mantel_haenszel` (0 / 1 items, two groups), :func:`mantel` (ordered polytomous items, two
groups), :func:`generalized_mantel_haenszel` (several focal groups, or nominal categories),
:func:`logistic_dif` (0 / 1 items, uniform and non-uniform DIF; for ordered items,
:func:`ordinal_logistic_dif`) and :func:`standardization_dif`
(0 / 1 items, the standardized difference in proportions correct; for ordered items,
:func:`standardized_mean_difference`). Respondents are matched on
the total score of the anchor items, the studied item included, or on an external matching
variable; every distinct value is a stratum. With ``purify=True`` the items flagged at one step
leave the matching score of the next until the flagged set repeats (Holland & Thayer, 1988;
difR's ``purify = TRUE``). :func:`sibtest` (0 / 1 or ordered items, two groups) matches on the
anchor items without the studied item and corrects the comparison for the difference between
the groups' ability distributions. :func:`delta_plot` (0 / 1 items, two groups) uses no matching
score: it compares the items' transformed difficulties in the two groups. No IRT model is
involved and nothing here imports JAX.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from flexpyctt import _dif
from flexpyctt._result import ResultMixin
from flexpyctt.errors import ConvergenceWarning, FlexpycttWarning, SpecificationError

__all__ = [
    "DIFResult",
    "DeltaPlotResult",
    "delta_plot",
    "generalized_mantel_haenszel",
    "logistic_dif",
    "mantel",
    "mantel_haenszel",
    "ordinal_logistic_dif",
    "sibtest",
    "standardization_dif",
    "standardized_mean_difference",
]

PAdjust = Literal["holm", "BH", "none"]
"""Adjustments of the p-values over the tested items (``p_adjust``)."""
GroupLabels = pd.Series | np.ndarray | Sequence[object]
"""What ``group`` accepts: one label per respondent."""

#: Effect-size thresholds of the logistic-regression classes (on Delta R^2).
ZUMBO_THOMAS = (0.13, 0.26)
JODOIN_GIERL = (0.035, 0.07)


@dataclass(frozen=True)
class DIFResult(ResultMixin):
    """Result of an observed-score DIF analysis.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per studied item: ``item``, the statistic and effect sizes of the method,
        ``p``, ``adj_p`` and ``flagged`` (``adj_p < alpha``). :func:`standardization_dif` has no
        test: its table has no ``p`` and ``adj_p``, and ``flagged`` is the effect size beyond
        its threshold.
    anchor_items : list of str
        Items whose total forms the matching score of the final step (after purification; each
        studied item is added to it for its own test). Empty with an external ``matching``.
    n_iter : int
        Purification iterations run (0 without purification or when nothing was flagged at
        the first step).
    converged : bool
        Whether purification ended with a repeated flagged set (always ``True`` without
        purification).
    flag_history : pandas.DataFrame
        Items flagged (unadjusted ``p < alpha``; :func:`standardization_dif`: beyond the
        threshold) at each step, one row per step (``0`` is the
        test on the initial anchors), one column per studied item.
    method : str
        ``"mantel_haenszel"``, ``"mantel"``, ``"generalized_mantel_haenszel"``,
        ``"logistic"``, ``"ordinal_logistic"``, ``"standardization"``,
        ``"standardized_mean_difference"`` or ``"sibtest"``.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "method",
        "n_iter",
        "converged",
        "anchor_items",
        "flagged_items",
        "table",
    )

    table: pd.DataFrame
    anchor_items: list[str]
    n_iter: int
    converged: bool
    flag_history: pd.DataFrame
    method: str

    @property
    def flagged_items(self) -> list[str]:
        """Names of the items flagged in the final table."""
        return [str(i) for i in self.table.loc[self.table["flagged"], "item"]]


# ---------------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Prepared:
    names: list[str]
    values: np.ndarray
    member: np.ndarray
    tested: np.ndarray
    anchors: np.ndarray
    matching: np.ndarray | None
    n_groups: int


def _scores(data: pd.DataFrame | np.ndarray, what: str) -> tuple[list[str], np.ndarray]:
    if isinstance(data, pd.DataFrame):
        names = [str(c) for c in data.columns]
        try:
            values = data.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(
                f"{what} needs numeric item scores; could not convert data to float: {exc}"
            ) from exc
    else:
        try:
            values = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(
                f"{what} needs numeric item scores; could not convert data to float: {exc}"
            ) from exc
        if values.ndim != 2:
            raise SpecificationError(
                f"data must be two-dimensional (respondents x items), got shape {values.shape}."
            )
        names = [f"item{j + 1}" for j in range(values.shape[1])]
    if len(set(names)) != len(names):
        raise SpecificationError("Item (column) names must be unique.")
    return names, values


def _select(names: list[str], chosen: Sequence[str] | None, what: str) -> np.ndarray:
    if chosen is None:
        return np.arange(len(names))
    if isinstance(chosen, str):
        chosen = [chosen]
    chosen = [str(c) for c in chosen]
    unknown = [c for c in chosen if c not in names]
    if unknown:
        raise SpecificationError(f"{what} names unknown items: {unknown}.")
    if len(set(chosen)) != len(chosen):
        raise SpecificationError(f"{what} lists an item more than once.")
    if not chosen:
        raise SpecificationError(f"{what} is empty.")
    return np.array(sorted(names.index(c) for c in chosen), dtype=np.int64)


def _prepare(
    data: pd.DataFrame | np.ndarray,
    group: GroupLabels,
    focal: Sequence[object],
    *,
    items: Sequence[str] | None,
    anchor_items: Sequence[str] | None,
    matching: pd.Series | np.ndarray | Sequence[float] | None,
    purify: bool,
    max_iter: int,
    p_adjust: str,
    alpha: float,
    what: str,
) -> _Prepared:
    names, values = _scores(data, what)
    n_obs = values.shape[0]
    labels = np.asarray(group, dtype=object).ravel()
    if labels.shape[0] != n_obs:
        raise SpecificationError(f"group has {labels.shape[0]} labels for {n_obs} respondents.")
    if pd.isna(pd.Series(labels)).any():
        raise SpecificationError("group has missing labels.")
    member = np.zeros(n_obs, dtype=np.int64)
    for code, label in enumerate(focal, start=1):
        rows = labels == label
        if not rows.any():
            raise SpecificationError(f"Focal group {label!r} does not occur in group.")
        member[rows] = code
    if not (member == 0).any():
        raise SpecificationError("No reference respondents: every row belongs to a focal group.")
    if p_adjust not in ("holm", "BH", "none"):
        raise SpecificationError(f"Unknown p_adjust={p_adjust!r}; use 'holm', 'BH' or 'none'.")
    if not 0.0 < alpha < 1.0:
        raise SpecificationError(f"alpha must be in (0, 1), got {alpha}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be at least 1, got {max_iter}.")
    tested = _select(names, items, "items")
    if matching is not None:
        if purify:
            raise SpecificationError(
                "purify=True needs the total-score matching; it cannot be combined with an "
                "external matching variable."
            )
        if anchor_items is not None:
            raise SpecificationError("Give either anchor_items or matching, not both.")
        match = np.asarray(matching, dtype=np.float64).ravel()
        if match.shape[0] != n_obs:
            raise SpecificationError(f"matching has {match.shape[0]} values for {n_obs} rows.")
        if not np.isfinite(match).all():
            raise SpecificationError("matching has missing or non-finite values.")
        anchors = np.zeros(0, dtype=np.int64)
    else:
        match = None
        anchors = _select(names, anchor_items, "anchor_items")
    used = np.union1d(tested, anchors)
    if np.isnan(values[:, used]).any():
        missing = [names[j] for j in used if np.isnan(values[:, j]).any()]
        raise SpecificationError(
            f"{what} needs complete responses on the studied and matching items; missing "
            f"values in {missing}. Drop those rows first."
        )
    return _Prepared(names, values, member, tested, anchors, match, len(focal) + 1)


def _matching_score(prep: _Prepared, item: int, anchors: np.ndarray) -> np.ndarray:
    if prep.matching is not None:
        return prep.matching
    total = prep.values[:, anchors].sum(axis=1)
    if item not in anchors:
        total = total + prep.values[:, item]
    return total


def _require_binary(prep: _Prepared, what: str) -> None:
    sub = prep.values[:, prep.tested]
    if not np.isin(sub, (0.0, 1.0)).all():
        bad = [prep.names[j] for j in prep.tested if not np.isin(prep.values[:, j], (0, 1)).all()]
        raise SpecificationError(f"{what} needs 0 / 1 scores on the studied items; see {bad}.")


Statistic = Callable[[np.ndarray], dict[str, np.ndarray]]
"""A DIF statistic: from the anchor mask to named per-item arrays (private use)."""


def _run(
    prep: _Prepared,
    statistic: Statistic,
    *,
    purify: bool,
    max_iter: int,
    alpha: float,
    flag: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, int, bool, list[np.ndarray]]:
    """Run ``statistic`` on the anchors, then purify (difR's rule, unadjusted p-values).

    ``flag`` replaces the rule ``p < alpha`` for methods without a test.
    """

    def significant(stats: dict[str, np.ndarray]) -> np.ndarray:
        if flag is not None:
            return flag(stats)
        p = stats["p"]
        return np.isfinite(p) & (p < alpha)

    anchors = prep.anchors
    stats = statistic(anchors)
    flags = significant(stats)
    history = [flags]
    n_iter = 0
    converged = True
    if purify and flags.any():
        converged = False
        current = anchors
        while n_iter < max_iter:
            n_iter += 1
            current = anchors[~np.isin(anchors, prep.tested[flags])]
            stats = statistic(current)
            new = significant(stats)
            history.append(new)
            if np.array_equal(new, flags):
                converged = True
                break
            flags = new
        anchors = current
    return stats, anchors, n_iter, converged, history


def _result(
    prep: _Prepared,
    columns: Mapping[str, np.ndarray | list[str | None]],
    run: tuple[dict[str, np.ndarray], np.ndarray, int, bool, list[np.ndarray]],
    *,
    p_adjust: str,
    alpha: float,
    method: str,
) -> DIFResult:
    stats, anchors, n_iter, converged, history = run
    if not converged:
        warnings.warn(
            f"Purification did not converge in {n_iter} iterations; the table is from the last "
            "iteration.",
            ConvergenceWarning,
            stacklevel=3,
        )
    item_names = [prep.names[j] for j in prep.tested]
    table = pd.DataFrame({"item": item_names, **columns})
    if "p" in stats:
        table["p"] = stats["p"]
        table["adj_p"] = _dif.adjust_p(stats["p"], p_adjust)
        adjusted = table["adj_p"].to_numpy()
        table["flagged"] = np.isfinite(adjusted) & (adjusted < alpha)
    else:
        table["flagged"] = history[-1]
    history_frame = pd.DataFrame(np.vstack(history), columns=item_names)
    history_frame.index.name = "step"
    return DIFResult(
        table=table,
        anchor_items=[prep.names[j] for j in anchors],
        n_iter=n_iter,
        converged=converged,
        flag_history=history_frame,
        method=method,
    )


def _warn_sparse(names: list[str]) -> None:
    if names:
        warnings.warn(
            f"Sparse strata for {names}: the common odds ratio is 0, infinite or undefined.",
            FlexpycttWarning,
            stacklevel=3,
        )


# ---------------------------------------------------------------------------------------------
# Mantel–Haenszel
# ---------------------------------------------------------------------------------------------


def _ets_class(
    delta: np.ndarray, delta_se: np.ndarray, p: np.ndarray, alpha: float, rule: str
) -> list[str | None]:
    size = np.abs(delta)
    z = norm.ppf(1.0 - alpha)
    out: list[str | None] = []
    for d, se, pv in zip(size, delta_se, p, strict=True):
        if not np.isfinite(d):
            out.append(None)
            continue
        if rule == "effect_size":
            out.append("A" if d < 1.0 else ("B" if d < 1.5 else "C"))
            continue
        if d < 1.0 or not (np.isfinite(pv) and pv < alpha):
            out.append("A")
        elif d >= 1.5 and np.isfinite(se) and se > 0 and (d - 1.0) / se > z:
            out.append("C")
        else:
            out.append("B")
    return out


def mantel_haenszel(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
    continuity_correction: bool = True,
    classification: Literal["ets", "effect_size"] = "ets",
) -> DIFResult:
    r"""Mantel–Haenszel DIF for 0 / 1 items and two groups (Holland & Thayer, 1988).

    For each studied item the respondents are stratified on the matching score and

    .. math::
        \chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-\tfrac12\big)^2}
        {\sum_k\operatorname{Var}(A_k)},\qquad
        \hat\alpha_{MH}=\frac{\sum_kA_kD_k/T_k}{\sum_kB_kC_k/T_k},\qquad
        \Delta_{MH}=-2.35\ln\hat\alpha_{MH},

    with :math:`A_k, B_k` the reference respondents answering correctly / incorrectly in
    stratum :math:`k`, :math:`C_k, D_k` the focal ones and :math:`T_k` the stratum size (strata
    of one respondent are left out; Mantel & Haenszel, 1959). :math:`\hat\alpha_{MH}>1`
    (:math:`\Delta_{MH}<0`) means the item favours the reference group. The standard error of
    :math:`\ln\hat\alpha_{MH}` is Phillips & Holland's (1987); :math:`SE(\Delta_{MH})=2.35\,
    SE(\ln\hat\alpha_{MH})`. ETS classes (Zieky, 1993; Zwick, 2012): **A** if
    :math:`\lvert\Delta_{MH}\rvert<1` or :math:`\chi^2_{MH}` is not significant at ``alpha``
    (on the ``p_adjust``-adjusted p-value, so that B and C items are always ``flagged``);
    **C** if :math:`\lvert\Delta_{MH}\rvert\ge1.5` and significantly above 1 by a one-sided
    test (:math:`(\lvert\Delta_{MH}\rvert-1)/SE>z_{1-\alpha}`, 1.645 at ``alpha=0.05``);
    **B** otherwise.
    ``classification="effect_size"`` uses the thresholds only (A < 1 ≤ B < 1.5 ≤ C), the codes
    difR prints. difR: ``difMH()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items. Studied items are scored 0 / 1; anchor items may have any numeric
        scores (they only enter the total). No missing values on the items used.
    group : pandas.Series, numpy.ndarray or sequence
        Group label of each respondent.
    focal : object
        Label of the focal group; every other respondent is in the reference group.
    items : sequence of str, optional
        Items to test (default: all).
    anchor_items : sequence of str, optional
        Items whose total is the matching score (default: all). The studied item is always
        part of its own matching score.
    matching : array-like, optional
        An external matching variable (one value per respondent; each distinct value is a
        stratum) instead of the total score. Not with ``anchor_items`` or ``purify``.
    purify : bool, default False
        Iterative purification: items flagged (unadjusted ``p < alpha``) leave the anchors and
        the tests are repeated until the flagged set repeats or ``max_iter`` is reached.
    max_iter : int, default 10
        Maximum number of purification iterations.
    p_adjust : {"none", "holm", "BH"}, default "none"
        Adjustment of the final p-values over the studied items (Holm, 1979; Benjamini &
        Hochberg, 1995). Purification uses unadjusted p-values (difR's ``puriadjType =
        "simple"``).
    alpha : float, default 0.05
        Significance level for ``flagged``, purification and the ETS classes (whose significance
        condition uses the adjusted p-value, like ``flagged``).
    continuity_correction : bool, default True
        Subtract 1/2 from :math:`\lvert\sum A-\sum E(A)\rvert` (Holland & Thayer, 1988; difR).
        ``stats::mantelhaen.test`` skips the correction when the difference is below 1/2.
    classification : {"ets", "effect_size"}, default "ets"
        The full ETS rule, or thresholds on :math:`\lvert\Delta_{MH}\rvert` only.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``chi2``, ``odds_ratio``, ``log_odds_ratio``,
        ``log_odds_ratio_se``, ``delta``, ``delta_se``, ``ets_class``, ``p``, ``adj_p``,
        ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, studied items not 0 / 1, an unknown item or focal label, or
        inconsistent options.
    """
    if classification not in ("ets", "effect_size"):
        raise SpecificationError(
            f"Unknown classification={classification!r}; use 'ets' or 'effect_size'."
        )
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="mantel_haenszel()",
    )
    _require_binary(prep, "mantel_haenszel()")

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        rows = [
            _dif.mantel_haenszel_item(
                prep.values[:, j],
                prep.member,
                _matching_score(prep, j, anchors),
                continuity_correction=continuity_correction,
            )
            for j in prep.tested
        ]
        chi2 = np.array([r["chi2"] for r in rows])
        return {
            "chi2": chi2,
            "odds_ratio": np.array([r["odds_ratio"] for r in rows]),
            "var": np.array([r["var_log_odds_ratio"] for r in rows]),
            "p": _dif.chi2_sf(chi2, 1),
        }

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    odds = stats["odds_ratio"]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_odds = np.log(odds)
    log_se = np.sqrt(stats["var"])
    delta = -2.35 * log_odds
    delta_se = 2.35 * log_se
    _warn_sparse(
        [prep.names[j] for j, o in zip(prep.tested, odds, strict=True) if not (0 < o < np.inf)]
    )
    columns: dict[str, np.ndarray | list[str | None]] = {
        "chi2": stats["chi2"],
        "odds_ratio": odds,
        "log_odds_ratio": log_odds,
        "log_odds_ratio_se": log_se,
        "delta": delta,
        "delta_se": delta_se,
        "ets_class": _ets_class(
            delta, delta_se, _dif.adjust_p(stats["p"], p_adjust), alpha, classification
        ),
    }
    return _result(prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="mantel_haenszel")


# ---------------------------------------------------------------------------------------------
# Mantel (ordered polytomous items)
# ---------------------------------------------------------------------------------------------


def mantel(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
) -> DIFResult:
    r"""Mantel's (1963) test for ordered polytomous items and two groups.

    Compares, stratum by stratum, the sum of the focal group's item scores with its
    expectation under no DIF (:func:`flexpyctt._dif.mantel_item`):

    .. math::
        \chi^2_M=\frac{\big(\sum_kF_k-\sum_kE(F_k)\big)^2}{\sum_k\operatorname{Var}(F_k)},
        \qquad df=1,

    the scores being the item's numeric values. For 0 / 1 items it equals the Mantel–Haenszel
    statistic without continuity correction. The effect size is the Liu & Agresti (1996)
    cumulative common odds ratio :math:`\hat\psi` (Penfield & Algina, 2003), oriented as
    :math:`\hat\alpha_{MH}` (values above 1 favour the reference group; it reduces to
    :math:`\hat\alpha_{MH}` for 0 / 1 items), with Liu & Agresti's (1996, eq. 3) standard
    error of :math:`\ln\hat\psi`, which stays valid with many small strata (sparse matching
    scores) as well as with a few large ones. difR: ``difMantel.poly()``, ``liu_agresti_ccor()``
    (which report :math:`1/\hat\psi`; difR's own standard error is not used, see
    DESIGN.md §10, V47).

    Parameters
    ----------
    data, group, focal, items, anchor_items, matching, purify, max_iter, p_adjust, alpha
        As :func:`mantel_haenszel`; the studied items may have any ordered numeric scores.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``chi2``, ``df``, ``cumulative_odds_ratio``,
        ``log_cumulative_odds_ratio``, ``log_cumulative_odds_ratio_se``, ``p``, ``adj_p``,
        ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, non-numeric scores, an unknown item or focal label, or inconsistent
        options.
    """
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="mantel()",
    )

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        chi2, psi, se = [], [], []
        for j in prep.tested:
            score = _matching_score(prep, j, anchors)
            x = prep.values[:, j]
            chi2.append(_dif.mantel_item(x, prep.member, score))
            ratio, log_se = _dif.liu_agresti_item(x, prep.member, score)
            psi.append(ratio)
            se.append(log_se)
        chi2_arr = np.array(chi2)
        return {
            "chi2": chi2_arr,
            "psi": np.array(psi),
            "se": np.array(se),
            "p": _dif.chi2_sf(chi2_arr, 1),
        }

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_psi = np.log(stats["psi"])
    columns: dict[str, np.ndarray | list[str | None]] = {
        "chi2": stats["chi2"],
        "df": np.ones(prep.tested.size, dtype=np.int64),
        "cumulative_odds_ratio": stats["psi"],
        "log_cumulative_odds_ratio": log_psi,
        "log_cumulative_odds_ratio_se": stats["se"],
    }
    return _result(prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="mantel")


# ---------------------------------------------------------------------------------------------
# Generalized Mantel–Haenszel
# ---------------------------------------------------------------------------------------------


def generalized_mantel_haenszel(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: Sequence[object],
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
) -> DIFResult:
    r"""Generalized Mantel–Haenszel test: several focal groups and / or nominal categories.

    In each stratum the respondents form a groups x categories table (the reference group and
    each focal group; every observed score of the item is a category, unordered). The statistic
    compares the focal-group counts with their expectations given the margins
    (:func:`flexpyctt._dif.generalized_mh_item`; Somes, 1986; Penfield, 2001):

    .. math::
        Q_{GMH}=\Big(\sum_k\mathbf n_k-\mathbf m_k\Big)^\top\Big(\sum_k\mathbf V_k\Big)^{-1}
        \Big(\sum_k\mathbf n_k-\mathbf m_k\Big),\qquad df=(G-1)(C-1).

    With two groups and 0 / 1 items it is :math:`\chi^2_{MH}` without continuity correction.
    difR: ``difGMH()`` (0 / 1 items); ``stats::mantelhaen.test()`` on a groups x categories x
    strata table.

    Parameters
    ----------
    data, group, items, anchor_items, matching, purify, max_iter, p_adjust, alpha
        As :func:`mantel_haenszel`; the studied items may have any numeric scores, treated as
        unordered categories.
    focal : sequence
        Labels of the focal groups (one or more); every other respondent is in the reference
        group.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``chi2``, ``df``, ``p``, ``adj_p``, ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, an unknown item or focal label, or inconsistent options.
    """
    if isinstance(focal, (str, bytes)) or not isinstance(focal, Sequence | np.ndarray | pd.Series):
        raise SpecificationError("focal must be a sequence of focal-group labels.")
    focal_list = list(focal)
    if not focal_list or len(set(map(str, focal_list))) != len(focal_list):
        raise SpecificationError("focal must list one or more distinct labels.")
    prep = _prepare(
        data,
        group,
        focal_list,
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="generalized_mantel_haenszel()",
    )

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        out = [
            _dif.generalized_mh_item(
                prep.values[:, j], prep.member, _matching_score(prep, j, anchors), prep.n_groups
            )
            for j in prep.tested
        ]
        chi2 = np.array([o[0] for o in out])
        df = np.array([o[1] for o in out], dtype=np.int64)
        expected_df = np.array(
            [(prep.n_groups - 1) * (np.unique(prep.values[:, j]).size - 1) for j in prep.tested]
        )
        singular = (df > 0) & (df < expected_df)
        with np.errstate(invalid="ignore"):
            p = np.where(df > 0, _dif.chi2_sf(chi2, np.maximum(df, 1)), np.nan)
        return {"chi2": chi2, "df": df, "p": p, "singular": singular}

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    # Warn once, about the final step only (not at every purification step).
    short = [prep.names[j] for j, bad in zip(prep.tested, run[0]["singular"], strict=True) if bad]
    if short:
        warnings.warn(
            f"The covariance matrix is singular for {short}; a generalized inverse was used and "
            "df is its rank.",
            FlexpycttWarning,
            stacklevel=2,
        )
    columns = {"chi2": run[0]["chi2"], "df": run[0]["df"]}
    return _result(
        prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="generalized_mantel_haenszel"
    )


# ---------------------------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------------------------


def _classes(values: np.ndarray, cuts: tuple[float, float]) -> list[str | None]:
    return [
        None if not np.isfinite(v) else ("A" if v < cuts[0] else ("B" if v < cuts[1] else "C"))
        for v in values
    ]


def logistic_dif(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
    kind: Literal["uniform", "non_uniform", "both"] = "both",
    test: Literal["likelihood_ratio", "wald"] = "likelihood_ratio",
) -> DIFResult:
    r"""Logistic-regression DIF for 0 / 1 items and two groups (Swaminathan & Rogers, 1990).

    With :math:`S` the matching score and :math:`G` the focal indicator, nested models

    .. math::
        M_0:\ \operatorname{logit}P(x=1)=\beta_0+\beta_1S,\quad
        M_1:\ \dots+\beta_2G,\quad
        M_2:\ \dots+\beta_2G+\beta_3SG

    are fitted by maximum likelihood (Newton–Raphson). ``kind="both"`` compares :math:`M_0`
    with :math:`M_2` (:math:`df=2`), ``"uniform"`` :math:`M_0` with :math:`M_1` and
    ``"non_uniform"`` :math:`M_1` with :math:`M_2` (:math:`df=1`), by the likelihood-ratio
    statistic (difference of deviances) or the Wald statistic of the added coefficients in
    the larger model. The effect size is the difference of Nagelkerke's :math:`R^2` of the two
    models (Zumbo, 1999), with
    :math:`R^2_N=(1-e^{(D-D_{\text{null}})/N})/(1-e^{-D_{\text{null}}/N})`;
    classes A / B / C by the thresholds of Zumbo & Thomas (1997; 0.13, 0.26) and of Jodoin &
    Gierl (2001; 0.035, 0.07) on :math:`\Delta R^2` only (significance is in ``flagged``), as
    difR prints them. difR: ``difLogistic()``.

    Parameters
    ----------
    data, group, focal, items, anchor_items, matching, purify, max_iter, p_adjust, alpha
        As :func:`mantel_haenszel`. An external ``matching`` may be continuous.
    kind : {"both", "uniform", "non_uniform"}, default "both"
        Which DIF to test.
    test : {"likelihood_ratio", "wald"}, default "likelihood_ratio"
        The test statistic.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``chi2``, ``df``, ``delta_r2``, ``zumbo_thomas_class``,
        ``jodoin_gierl_class``, ``group_coefficient``, ``group_coefficient_se``,
        ``interaction_coefficient``, ``interaction_coefficient_se`` (coefficients of :math:`G`
        and :math:`SG` in the larger model; NaN when it has no such term), ``p``, ``adj_p``,
        ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, studied items not 0 / 1, an unknown item or focal label, or
        inconsistent options.

    Warns
    -----
    ConvergenceWarning
        A logistic regression did not converge (for example under complete separation).
    """
    if kind not in ("uniform", "non_uniform", "both"):
        raise SpecificationError(f"Unknown kind={kind!r}; use 'uniform', 'non_uniform' or 'both'.")
    if test not in ("likelihood_ratio", "wald"):
        raise SpecificationError(f"Unknown test={test!r}; use 'likelihood_ratio' or 'wald'.")
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="logistic_dif()",
    )
    _require_binary(prep, "logistic_dif()")
    n_obs = prep.values.shape[0]
    g = (prep.member == 1).astype(np.float64)
    df = 2 if kind == "both" else 1
    # Columns of the larger / smaller model: 0 intercept, 1 score, 2 group, 3 interaction.
    large = [0, 1, 2] if kind == "uniform" else [0, 1, 2, 3]
    small = [0, 1, 2] if kind == "non_uniform" else [0, 1]
    tested_terms = {"uniform": [2], "non_uniform": [3], "both": [2, 3]}[kind]

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, list[float]] = {
            k: [] for k in ("chi2", "r2", "bg", "sg", "bi", "si", "unconverged")
        }
        for j in prep.tested:
            y = prep.values[:, j]
            s = _matching_score(prep, j, anchors)
            full = np.column_stack([np.ones(n_obs), s, g, s * g])
            b1, v1, dev1, ok1 = _dif.logistic_fit(y, full[:, large])
            _, _, dev0, ok0 = _dif.logistic_fit(y, full[:, small])
            out["unconverged"].append(float(not (ok0 and ok1)))
            mean = float(y.mean())
            null_dev = (
                0.0
                if mean in (0.0, 1.0)
                else float(-2.0 * n_obs * (mean * np.log(mean) + (1 - mean) * np.log1p(-mean)))
            )

            def r2(dev: float, null_dev: float = null_dev) -> float:
                top = 1 - np.exp((dev - null_dev) / n_obs)
                return float(top / (1 - np.exp(-null_dev / n_obs)))

            if test == "likelihood_ratio":
                stat = dev0 - dev1
            else:
                pos = [large.index(t) for t in tested_terms]
                coef = b1[pos]
                try:
                    stat = float(coef @ np.linalg.solve(v1[np.ix_(pos, pos)], coef))
                except np.linalg.LinAlgError:
                    # Singular covariance block (separation): no Wald statistic.
                    stat = np.nan
                    out["unconverged"][-1] = 1.0
            out["chi2"].append(stat)
            out["r2"].append(r2(dev1) - r2(dev0) if null_dev > 0 else np.nan)
            out["bg"].append(b1[2])
            out["sg"].append(np.sqrt(v1[2, 2]))
            out["bi"].append(b1[3] if 3 in large else np.nan)
            out["si"].append(np.sqrt(v1[3, 3]) if 3 in large else np.nan)
        res = {k: np.array(v, dtype=np.float64) for k, v in out.items()}
        res["p"] = _dif.chi2_sf(res["chi2"], df)
        return res

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    # Warn once, about the final step only (not at every purification step).
    unconverged = [
        prep.names[j] for j, bad in zip(prep.tested, stats["unconverged"], strict=True) if bad
    ]
    if unconverged:
        warnings.warn(
            f"Logistic regression did not converge for {unconverged} (separation?); their "
            "statistics may be unreliable or NaN.",
            ConvergenceWarning,
            stacklevel=2,
        )
    columns: dict[str, np.ndarray | list[str | None]] = {
        "chi2": stats["chi2"],
        "df": np.full(prep.tested.size, df, dtype=np.int64),
        "delta_r2": stats["r2"],
        "zumbo_thomas_class": _classes(stats["r2"], ZUMBO_THOMAS),
        "jodoin_gierl_class": _classes(stats["r2"], JODOIN_GIERL),
        "group_coefficient": stats["bg"],
        "group_coefficient_se": stats["sg"],
        "interaction_coefficient": stats["bi"],
        "interaction_coefficient_se": stats["si"],
    }
    return _result(prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="logistic")


def ordinal_logistic_dif(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
    kind: Literal["uniform", "non_uniform", "both"] = "both",
    test: Literal["likelihood_ratio", "wald"] = "likelihood_ratio",
    pseudo_r2: Literal["nagelkerke", "mckelvey_zavoina"] = "nagelkerke",
) -> DIFResult:
    r"""Ordinal logistic-regression DIF for ordered items and two groups (Zumbo, 1999).

    The proportional-odds (cumulative logit) model (McCullagh, 1980; French & Miller, 1996) of
    an item with ordered categories :math:`c_0<\dots<c_{m-1}` (its observed scores), with
    :math:`S` the matching score and :math:`G` the focal indicator:

    .. math::
        M_0:\ \operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S,\quad
        M_1:\ \dots+\beta_2G,\quad
        M_2:\ \dots+\beta_2G+\beta_3SG,\qquad k=1,\dots,m-1,

    fitted by maximum likelihood (Newton–Raphson, :func:`flexpyctt._dif.ordinal_logistic_fit`).
    ``kind="both"`` compares :math:`M_0` with :math:`M_2` (:math:`df=2`), ``"uniform"``
    :math:`M_0` with :math:`M_1` and ``"non_uniform"`` :math:`M_1` with :math:`M_2`
    (:math:`df=1`), by the likelihood-ratio statistic (difference of deviances) or the Wald
    statistic of the added coefficients in the larger model (covariance from the observed
    information). :math:`\beta_2<0` means that, at :math:`S=0`, focal respondents have lower
    odds of reaching each category than matched reference respondents. With two categories
    the models, tests and ``"nagelkerke"`` effect sizes are those of :func:`logistic_dif`.

    The effect size is the difference of a pseudo-:math:`R^2` of the two models. With
    :math:`D=-2\ell` the deviance and :math:`D_{\text{null}}` that of the model with thresholds
    only, Nagelkerke's (1991) is

    .. math::
        R^2_N=\frac{1-e^{(D-D_{\text{null}})/N}}{1-e^{-D_{\text{null}}/N}};

    McKelvey & Zavoina's (1975), which Zumbo (1999) proposes for ordinal items, is the share of
    the variance of the latent response explained by the linear predictor
    :math:`\hat\eta=\hat\beta_1S+\hat\beta_2G+\hat\beta_3SG`,

    .. math::
        R^2_{MZ}=\frac{\widehat{\operatorname{Var}}(\hat\eta)}
        {\widehat{\operatorname{Var}}(\hat\eta)+\pi^2/3}

    (variance with divisor :math:`N-1`); it is not bound to grow when a term is added, so its
    difference can be slightly negative. Classes A / B / C by the thresholds of Zumbo & Thomas
    (1997; 0.13, 0.26) and of Jodoin & Gierl (2001; 0.035, 0.07) on :math:`\Delta R^2` only
    (significance is in ``flagged``), as :func:`logistic_dif`; the second pair was proposed
    for 0 / 1 items. difR: ``difPolyLogistic()``.

    Parameters
    ----------
    data, group, focal, items, anchor_items, matching, purify, max_iter, p_adjust, alpha
        As :func:`mantel_haenszel`; the studied items may have any ordered numeric scores (the
        distinct observed values of an item, in increasing order, are its categories; a score
        nobody obtained is not a category). An external ``matching`` may be continuous.
    kind : {"both", "uniform", "non_uniform"}, default "both"
        Which DIF to test.
    test : {"likelihood_ratio", "wald"}, default "likelihood_ratio"
        The test statistic.
    pseudo_r2 : {"nagelkerke", "mckelvey_zavoina"}, default "nagelkerke"
        The pseudo-:math:`R^2` behind ``delta_r2`` and the classes.

    Returns
    -------
    DIFResult
        ``table`` columns, as :func:`logistic_dif`: ``item``, ``chi2``, ``df``, ``delta_r2``,
        ``zumbo_thomas_class``, ``jodoin_gierl_class``, ``group_coefficient``,
        ``group_coefficient_se``, ``interaction_coefficient``, ``interaction_coefficient_se``
        (coefficients of :math:`G` and :math:`SG` in the larger model; NaN when it has no such
        term), ``p``, ``adj_p``, ``flagged``. An item with a single observed score has NaN
        statistics.

    Raises
    ------
    SpecificationError
        Missing responses, non-numeric scores, an unknown item or focal label, or inconsistent
        options.

    Warns
    -----
    ConvergenceWarning
        A regression did not converge (for example under separation).
    FlexpycttWarning
        A studied item has a single observed score.
    """
    if kind not in ("uniform", "non_uniform", "both"):
        raise SpecificationError(f"Unknown kind={kind!r}; use 'uniform', 'non_uniform' or 'both'.")
    if test not in ("likelihood_ratio", "wald"):
        raise SpecificationError(f"Unknown test={test!r}; use 'likelihood_ratio' or 'wald'.")
    if pseudo_r2 not in ("nagelkerke", "mckelvey_zavoina"):
        raise SpecificationError(
            f"Unknown pseudo_r2={pseudo_r2!r}; use 'nagelkerke' or 'mckelvey_zavoina'."
        )
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="ordinal_logistic_dif()",
    )
    n_obs = prep.values.shape[0]
    g = (prep.member == 1).astype(np.float64)
    df = 2 if kind == "both" else 1
    # Covariates of the larger / smaller model: 0 score, 1 group, 2 interaction.
    large = [0, 1] if kind == "uniform" else [0, 1, 2]
    small = [0, 1] if kind == "non_uniform" else [0]
    tested_terms = {"uniform": [1], "non_uniform": [2], "both": [1, 2]}[kind]
    keys = ("chi2", "r2", "bg", "sg", "bi", "si", "unconverged", "constant")

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, list[float]] = {k: [] for k in keys}
        for j in prep.tested:
            categories, y = np.unique(prep.values[:, j], return_inverse=True)
            y = np.asarray(y, dtype=np.int64).ravel()
            n_cat = categories.size
            if n_cat < 2:
                for k in keys:
                    out[k].append(np.nan)
                out["unconverged"][-1] = 0.0
                out["constant"][-1] = 1.0
                continue
            n_thr = n_cat - 1
            s = _matching_score(prep, j, anchors)
            full = np.column_stack([s, g, s * g])
            b1, v1, dev1, ok1 = _dif.ordinal_logistic_fit(y, full[:, large], n_cat)
            b0, _, dev0, ok0 = _dif.ordinal_logistic_fit(y, full[:, small], n_cat)
            out["unconverged"].append(float(not (ok0 and ok1)))
            out["constant"].append(0.0)
            if pseudo_r2 == "nagelkerke":
                share = np.bincount(y) / n_obs
                null_dev = float(-2.0 * n_obs * np.sum(share * np.log(share)))
                r2_large, r2_small = (
                    float(-np.expm1((dev - null_dev) / n_obs) / -np.expm1(-null_dev / n_obs))
                    for dev in (dev1, dev0)
                )
            else:
                r2_large, r2_small = (
                    float(v / (v + np.pi**2 / 3.0))
                    for v in (
                        np.var(full[:, large] @ b1[n_thr:], ddof=1),
                        np.var(full[:, small] @ b0[n_thr:], ddof=1),
                    )
                )
            if test == "likelihood_ratio":
                stat = dev0 - dev1
            else:
                pos = [n_thr + large.index(t) for t in tested_terms]
                coef = b1[pos]
                try:
                    stat = float(coef @ np.linalg.solve(v1[np.ix_(pos, pos)], coef))
                except np.linalg.LinAlgError:
                    # Singular covariance block (separation): no Wald statistic.
                    stat = np.nan
                    out["unconverged"][-1] = 1.0
            with np.errstate(invalid="ignore"):
                se = np.sqrt(np.diag(v1))
            out["chi2"].append(stat)
            out["r2"].append(r2_large - r2_small)
            out["bg"].append(b1[n_thr + 1])
            out["sg"].append(se[n_thr + 1])
            out["bi"].append(b1[n_thr + 2] if 2 in large else np.nan)
            out["si"].append(se[n_thr + 2] if 2 in large else np.nan)
        res = {k: np.array(v, dtype=np.float64) for k, v in out.items()}
        res["p"] = _dif.chi2_sf(res["chi2"], df)
        return res

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    # Warn once, about the final step only (not at every purification step).
    for key, message, category in (
        (
            "constant",
            "A single observed score for {}: no model can be fitted and their statistics are NaN.",
            FlexpycttWarning,
        ),
        (
            "unconverged",
            "Ordinal logistic regression did not converge for {} (separation?); their "
            "statistics may be unreliable or NaN.",
            ConvergenceWarning,
        ),
    ):
        names = [prep.names[j] for j, bad in zip(prep.tested, stats[key], strict=True) if bad]
        if names:
            warnings.warn(message.format(names), category, stacklevel=2)
    columns: dict[str, np.ndarray | list[str | None]] = {
        "chi2": stats["chi2"],
        "df": np.full(prep.tested.size, df, dtype=np.int64),
        "delta_r2": stats["r2"],
        "zumbo_thomas_class": _classes(stats["r2"], ZUMBO_THOMAS),
        "jodoin_gierl_class": _classes(stats["r2"], JODOIN_GIERL),
        "group_coefficient": stats["bg"],
        "group_coefficient_se": stats["sg"],
        "interaction_coefficient": stats["bi"],
        "interaction_coefficient_se": stats["si"],
    }
    return _result(prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="ordinal_logistic")


# ---------------------------------------------------------------------------------------------
# Standardization
# ---------------------------------------------------------------------------------------------


def standardization_dif(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    weights: Literal["focal", "reference", "total"] = "focal",
    threshold: float = 0.1,
) -> DIFResult:
    r"""Standardization DIF for 0 / 1 items and two groups (Dorans & Kulick, 1986).

    With :math:`P_{Fs}, P_{Rs}` the proportions correct of the focal and reference respondents
    at matching score :math:`s` and weights :math:`K_s`, the standardized difference is

    .. math::
        \mathrm{STD\ P\text{-}DIF}=\frac{\sum_sK_s\,(P_{Fs}-P_{Rs})}{\sum_sK_s},

    summed over the scores where both groups occur. :math:`K_s` is the number of focal
    respondents at :math:`s` (``"focal"``, Dorans & Kulick's choice), of reference respondents
    (``"reference"``) or of both (``"total"``). A negative value means the item is harder for
    the focal group than for matched reference respondents. With the focal weights
    :math:`N_{Fs}`, :math:`P_F=\sum_sN_{Fs}P_{Fs}/\sum_sN_{Fs}` is the focal proportion
    correct and :math:`P_R^{*}=\sum_sN_{Fs}P_{Rs}/\sum_sN_{Fs}` the proportion expected of
    reference respondents with the focal score distribution; their odds ratio and its delta
    (Dorans & Holland, 1993) are

    .. math::
        \hat\alpha_{\mathrm{STD}}=\frac{P_R^{*}/(1-P_R^{*})}{P_F/(1-P_F)},\qquad
        \Delta_{\mathrm{STD}}=-2.35\ln\hat\alpha_{\mathrm{STD}}.

    There is no significance test: an item is flagged when
    :math:`\lvert\mathrm{STD\ P\text{-}DIF}\rvert>` ``threshold``. Effect-size classes (Dorans,
    Schmitt & Bleistein, 1992): **A** if :math:`\lvert\mathrm{STD\ P\text{-}DIF}\rvert\le0.05`,
    **B** up to 0.10, **C** above. difR: ``difStd()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items. Studied items are scored 0 / 1; anchor items may have any numeric
        scores (they only enter the total). No missing values on the items used.
    group : pandas.Series, numpy.ndarray or sequence
        Group label of each respondent.
    focal : object
        Label of the focal group; every other respondent is in the reference group.
    items : sequence of str, optional
        Items to test (default: all).
    anchor_items : sequence of str, optional
        Items whose total is the matching score (default: all). The studied item is always
        part of its own matching score.
    matching : array-like, optional
        An external matching variable (one value per respondent; each distinct value is a
        stratum) instead of the total score. Not with ``anchor_items`` or ``purify``.
    purify : bool, default False
        Iterative purification: flagged items leave the anchors and the statistics are
        recomputed until the flagged set repeats or ``max_iter`` is reached.
    max_iter : int, default 10
        Maximum number of purification iterations.
    weights : {"focal", "reference", "total"}, default "focal"
        The weights :math:`K_s` of STD P-DIF. :math:`\hat\alpha_{\mathrm{STD}}` always uses the
        focal weights.
    threshold : float, default 0.1
        Items with :math:`\lvert\mathrm{STD\ P\text{-}DIF}\rvert` above it are flagged.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``std_p_dif``, ``p_focal``, ``p_reference`` (the
        standardized :math:`P_R^{*}`), ``odds_ratio``, ``delta``, ``effect_size_class``,
        ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, studied items not 0 / 1, an unknown item or focal label, or
        inconsistent options.

    References
    ----------
    Dorans, N. J., & Holland, P. W. (1993). DIF detection and description: Mantel-Haenszel and
    standardization. In P. W. Holland & H. Wainer (Eds.), *Differential item functioning*
    (pp. 35–66). Erlbaum.

    Dorans, N. J., & Kulick, E. (1986). Demonstrating the utility of the standardization
    approach to assessing unexpected differential item performance on the Scholastic Aptitude
    Test. *Journal of Educational Measurement, 23*(4), 355–368.

    Dorans, N. J., Schmitt, A. P., & Bleistein, C. A. (1992). The standardization approach to
    assessing comprehensive differential item functioning. *Journal of Educational Measurement,
    29*(4), 309–319.
    """
    if weights not in ("focal", "reference", "total"):
        raise SpecificationError(
            f"Unknown weights={weights!r}; use 'focal', 'reference' or 'total'."
        )
    if not threshold >= 0.0:
        raise SpecificationError(f"threshold must be non-negative, got {threshold!r}.")
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust="none",
        alpha=0.05,
        what="standardization_dif()",
    )
    _require_binary(prep, "standardization_dif()")

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        rows = [
            _dif.standardization_item(
                prep.values[:, j], prep.member, _matching_score(prep, j, anchors), weights=weights
            )
            for j in prep.tested
        ]
        return {key: np.array([r[key] for r in rows]) for key in rows[0]}

    def beyond(stats: dict[str, np.ndarray]) -> np.ndarray:
        size = np.abs(stats["std_p_dif"])
        return np.isfinite(size) & (size > threshold)

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=0.05, flag=beyond)
    stats = run[0]
    p_focal, p_reference = stats["p_focal"], stats["p_reference"]
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = (p_reference / (1.0 - p_reference)) / (p_focal / (1.0 - p_focal))
        delta = -2.35 * np.log(odds)
    size = np.abs(stats["std_p_dif"])
    classes: list[str | None] = [
        None if not np.isfinite(v) else ("A" if v <= 0.05 else ("B" if v <= 0.1 else "C"))
        for v in size
    ]
    columns: dict[str, np.ndarray | list[str | None]] = {
        "std_p_dif": stats["std_p_dif"],
        "p_focal": p_focal,
        "p_reference": p_reference,
        "odds_ratio": odds,
        "delta": delta,
        "effect_size_class": classes,
    }
    return _result(prep, columns, run, p_adjust="none", alpha=0.05, method="standardization")


def standardized_mean_difference(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    matching: pd.Series | np.ndarray | Sequence[float] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
) -> DIFResult:
    r"""Standardized mean difference for ordered items and two groups (Dorans & Schmitt, 1991).

    The extension of STD P-DIF to item scores with more than two values. With
    :math:`\bar x_{Fk}, \bar x_{Rk}` the mean item scores of the focal and reference respondents
    at matching score :math:`k` and :math:`w_k=n_{Fk}/\sum_kn_{Fk}` over the scores where both
    groups occur,

    .. math::
        \mathrm{SMD}=\sum_kw_k\,(\bar x_{Fk}-\bar x_{Rk}),

    the focal group's mean item score minus the mean expected of reference respondents with the
    focal score distribution. A negative value means the item is harder for the focal group.
    Its standard error is Zwick & Thayer's (1996), from Mantel's hypergeometric model:

    .. math::
        \operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2\Bigl(\frac1{n_{Fk}}+\frac1{n_{Rk}}\Bigr)^2
        \operatorname{Var}(F_k),\qquad
        \operatorname{Var}(F_k)=\frac{n_{Fk}n_{Rk}}{T_k^2(T_k-1)}
        \Bigl(T_k\sum_{i\in k}x_i^2-\bigl(\sum_{i\in k}x_i\bigr)^2\Bigr),

    with :math:`F_k` the sum of the focal scores and :math:`T_k` the size of stratum :math:`k`
    (:func:`mantel` uses the same :math:`\operatorname{Var}(F_k)`). ``z`` is
    :math:`\mathrm{SMD}/SE`, referred to the standard normal distribution. ``effect_size`` is
    :math:`\mathrm{SMD}/s_x` with :math:`s_x` the standard deviation of the item over all
    respondents, with classes **A** (:math:`\lvert\mathrm{SMD}/s_x\rvert\le0.17`), **B**
    (:math:`\le0.25`) and **C** (Zwick, Thayer & Mazzeo, 1997); the ETS rule also asks for a
    significant Mantel test before B or C, which is the ``flagged`` column of :func:`mantel`.
    For 0 / 1 items SMD is STD P-DIF with the focal weights (:func:`standardization_dif`).

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores (ordered categories). No missing values on
        the items used.
    group : pandas.Series, numpy.ndarray or sequence
        Group label of each respondent.
    focal : object
        Label of the focal group; every other respondent is in the reference group.
    items : sequence of str, optional
        Items to test (default: all).
    anchor_items : sequence of str, optional
        Items whose total is the matching score (default: all). The studied item is always
        part of its own matching score.
    matching : array-like, optional
        An external matching variable (one value per respondent; each distinct value is a
        stratum) instead of the total score. Not with ``anchor_items`` or ``purify``.
    purify : bool, default False
        Iterative purification: items flagged (unadjusted ``p < alpha``) leave the anchors and
        the statistics are recomputed until the flagged set repeats or ``max_iter`` is reached.
    max_iter : int, default 10
        Maximum number of purification iterations.
    p_adjust : {"none", "holm", "BH"}, default "none"
        Adjustment of the final p-values over the studied items.
    alpha : float, default 0.05
        Significance level for ``flagged`` and purification.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``smd``, ``se``, ``z``, ``effect_size``,
        ``effect_size_class``, ``p``, ``adj_p``, ``flagged``.

    Raises
    ------
    SpecificationError
        Missing responses, an unknown item or focal label, or inconsistent options.

    References
    ----------
    Dorans, N. J., & Schmitt, A. P. (1991). *Constructed response and differential item
    functioning: A pragmatic approach* (Research Report 91-47). Educational Testing Service.

    Zwick, R., & Thayer, D. T. (1996). Evaluating the magnitude of differential item
    functioning in polytomous items. *Journal of Educational and Behavioral Statistics, 21*(3),
    187–201.

    Zwick, R., Thayer, D. T., & Mazzeo, J. (1997). Descriptive and inferential procedures for
    assessing differential item functioning in polytomous items. *Applied Measurement in
    Education, 10*(4), 321–344.
    """
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=matching,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="standardized_mean_difference()",
    )

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        rows = [
            _dif.smd_item(prep.values[:, j], prep.member, _matching_score(prep, j, anchors))
            for j in prep.tested
        ]
        smd = np.array([r[0] for r in rows])
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.sqrt(np.array([r[1] for r in rows]))
            z = np.where(se > 0, smd / se, np.nan)
        return {"smd": smd, "se": se, "z": z, "p": 2.0 * norm.sf(np.abs(z))}

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    spread = prep.values[:, prep.tested].std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        effect = np.where(spread > 0, stats["smd"] / spread, np.nan)
    classes: list[str | None] = [
        None
        if not np.isfinite(v)
        else ("A" if abs(v) <= 0.17 else ("B" if abs(v) <= 0.25 else "C"))
        for v in effect
    ]
    columns: dict[str, np.ndarray | list[str | None]] = {
        "smd": stats["smd"],
        "se": stats["se"],
        "z": stats["z"],
        "effect_size": effect,
        "effect_size_class": classes,
    }
    return _result(
        prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="standardized_mean_difference"
    )


# ---------------------------------------------------------------------------------------------
# SIBTEST
# ---------------------------------------------------------------------------------------------


def sibtest(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    anchor_items: Sequence[str] | None = None,
    purify: bool = False,
    max_iter: int = 10,
    p_adjust: PAdjust = "none",
    alpha: float = 0.05,
    min_count: int = 5,
    weights: Literal["total", "focal"] = "total",
    regression_correction: bool = True,
) -> DIFResult:
    r"""SIBTEST for uniform DIF, two groups (Shealy & Stout, 1993).

    Respondents are stratified on :math:`X`, the total of the matching items without the
    studied item. With :math:`\bar Y_{Rk}, \bar Y_{Fk}` the mean studied score of the reference
    and focal respondents at :math:`X=k`,

    .. math::
        \hat\beta=\sum_k\hat p_k\,(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk}),\qquad
        \hat\sigma(\hat\beta)=\Bigl[\sum_k\hat p_k^2\Bigl(\frac{s^2_{Rk}}{N_{Rk}}
        +\frac{s^2_{Fk}}{N_{Fk}}\Bigr)\Bigr]^{1/2},\qquad
        \chi^2=\bigl(\hat\beta/\hat\sigma(\hat\beta)\bigr)^2\ (1\ \mathrm{df}),

    with :math:`\hat p_k` the proportion of respondents at :math:`k` among the valid strata.
    :math:`\hat\beta>0` means the item favours the reference group. Because the groups differ
    in ability, respondents with the same :math:`X` do not have the same expected true score;
    the regression correction replaces each mean by its value at a common true score,

    .. math::
        \bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}\,(\hat V_k-\hat V_{gk}),\quad
        \hat V_{gk}=\frac{\bar X_g+\hat\rho_g\,(k-\bar X_g)}{n},\quad
        \hat V_k=\tfrac12(\hat V_{Rk}+\hat V_{Fk}),\quad
        \hat M_{gk}=\frac{\bar Y_{g,k^+}-\bar Y_{g,k^-}}{\hat V_{g,k^+}-\hat V_{g,k^-}},

    where :math:`n` is the number of matching items, :math:`\hat\rho_g` coefficient alpha of
    the matching subtest in group :math:`g` (Kelley's regression of true on observed score) and
    :math:`k^-, k^+` the observed scores next to :math:`k`. Ordered polytomous items use the
    same estimator on their item scores (Chang, Mazzeo & Roussos, 1996).

    A stratum is valid when both groups have more than ``min_count`` respondents and a
    non-constant studied score there, it is neither the lowest nor the highest observed
    :math:`X`, and (with the correction) both groups occur at the two neighbouring scores.
    This is mirt's ``SIBTEST()``, which difR's ``difSIBTEST()`` calls.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of numeric item scores (0 / 1 or ordered categories). No missing
        values on the items used.
    group : pandas.Series, numpy.ndarray or sequence
        Group label of each respondent.
    focal : object
        Label of the focal group; every other respondent is in the reference group.
    items : sequence of str, optional
        Items to test (default: all).
    anchor_items : sequence of str, optional
        Items of the matching subtest (default: all). The studied item is never part of its
        own matching score; at least two other items are needed.
    purify : bool, default False
        Iterative purification: items flagged (unadjusted ``p < alpha``) leave the anchors and
        the tests are repeated until the flagged set repeats or ``max_iter`` is reached.
    max_iter : int, default 10
        Maximum number of purification iterations.
    p_adjust : {"none", "holm", "BH"}, default "none"
        Adjustment of the final p-values over the studied items.
    alpha : float, default 0.05
        Significance level for ``flagged`` and purification.
    min_count : int, default 5
        Strata where a group has ``min_count`` respondents or fewer are left out (mirt's
        ``Jmin``). At least 2.
    weights : {"total", "focal"}, default "total"
        :math:`\hat p_k` from all respondents (mirt's default) or from the focal group (Shealy
        & Stout's choice; mirt's ``pk_focal = TRUE``).
    regression_correction : bool, default True
        Apply the regression correction. Without it :math:`\bar Y^{*}_{gk}=\bar Y_{gk}`.

    Returns
    -------
    DIFResult
        ``table`` columns: ``item``, ``beta``, ``se``, ``chi2``, ``n_strata`` (valid strata),
        ``p``, ``adj_p``, ``flagged``. ``beta`` is NaN when no stratum is valid.

    Raises
    ------
    SpecificationError
        Missing responses, an unknown item or focal label, fewer than two matching items for a
        studied item, or inconsistent options.

    Notes
    -----
    mirt computes :math:`\hat M_{gk}` with a mean of 0 for a group that does not occur at a
    neighbouring score; such strata are left out here instead. Crossing SIBTEST (Li & Stout,
    1996; Chalmers, 2018) and item bundles are not implemented.

    References
    ----------
    Chang, H.-H., Mazzeo, J., & Roussos, L. (1996). Detecting DIF for polytomously scored items:
    An adaptation of the SIBTEST procedure. *Journal of Educational Measurement, 33*(3),
    333–353.

    Shealy, R., & Stout, W. (1993). A model-based standardization approach that separates true
    bias/DIF from group ability differences and detects test bias/DTF as well as item bias/DIF.
    *Psychometrika, 58*(2), 159–194.
    """
    if weights not in ("total", "focal"):
        raise SpecificationError(f"Unknown weights={weights!r}; use 'total' or 'focal'.")
    if isinstance(min_count, bool) or not isinstance(min_count, (int, np.integer)) or min_count < 2:
        raise SpecificationError(f"min_count must be an integer of at least 2, got {min_count!r}.")
    prep = _prepare(
        data,
        group,
        [focal],
        items=items,
        anchor_items=anchor_items,
        matching=None,
        purify=purify,
        max_iter=max_iter,
        p_adjust=p_adjust,
        alpha=alpha,
        what="sibtest()",
    )

    def statistic(anchors: np.ndarray) -> dict[str, np.ndarray]:
        rows = []
        for j in prep.tested:
            match = anchors[anchors != j]
            if match.size < 2:
                raise SpecificationError(
                    f"sibtest() needs at least two matching items besides {prep.names[j]!r}, "
                    f"got {match.size}."
                )
            rows.append(
                _dif.sibtest_item(
                    prep.values[:, j],
                    prep.member,
                    prep.values[:, match],
                    min_count=int(min_count),
                    weights=weights,
                    regression_correction=regression_correction,
                )
            )
        stats = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        with np.errstate(divide="ignore", invalid="ignore"):
            stats["chi2"] = (stats["beta"] / stats["se"]) ** 2
        stats["p"] = _dif.chi2_sf(stats["chi2"], 1)
        return stats

    run = _run(prep, statistic, purify=purify, max_iter=max_iter, alpha=alpha)
    stats = run[0]
    columns: dict[str, np.ndarray | list[str | None]] = {
        "beta": stats["beta"],
        "se": stats["se"],
        "chi2": stats["chi2"],
        "n_strata": stats["n_strata"].astype(np.int64),
    }
    return _result(prep, columns, run, p_adjust=p_adjust, alpha=alpha, method="sibtest")


# ---------------------------------------------------------------------------------------------
# Delta plot
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DeltaPlotResult(ResultMixin):
    """Result of :func:`delta_plot`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per item: ``item``, ``p_reference``, ``p_focal`` (proportions correct),
        ``delta_reference``, ``delta_focal``, ``distance`` (signed perpendicular distance to the
        final major axis) and ``flagged``.
    intercept, slope : float
        The final major axis, ``delta_focal = intercept + slope * delta_reference``.
    threshold : float
        The final threshold on the absolute distance.
    anchor_items : list of str
        Items the final major axis was fitted to (all items without purification).
    n_iter : int
        Purification iterations run.
    converged : bool
        Whether purification ended with a repeated flagged set (always ``True`` without
        purification).
    flag_history : pandas.DataFrame
        Items flagged at each step, one row per step (``0`` is the first fit).
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = (
        "intercept",
        "slope",
        "threshold",
        "n_iter",
        "converged",
        "anchor_items",
        "flagged_items",
        "table",
    )

    table: pd.DataFrame
    intercept: float
    slope: float
    threshold: float
    anchor_items: list[str]
    n_iter: int
    converged: bool
    flag_history: pd.DataFrame

    @property
    def flagged_items(self) -> list[str]:
        """Names of the items flagged in the final table."""
        return [str(i) for i in self.table.loc[self.table["flagged"], "item"]]


def _major_axis(deltas: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Intercept and slope of the major axis and the covariance matrix of the two deltas."""
    cov = np.cov(deltas, rowvar=False)
    spread = cov[1, 1] - cov[0, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = float((spread + np.sqrt(spread**2 + 4.0 * cov[0, 1] ** 2)) / (2.0 * cov[0, 1]))
    intercept = float(deltas[:, 1].mean() - slope * deltas[:, 0].mean())
    return intercept, slope, cov


def delta_plot(
    data: pd.DataFrame | np.ndarray,
    *,
    group: GroupLabels,
    focal: object,
    items: Sequence[str] | None = None,
    threshold: float | Literal["normal"] = "normal",
    purify: bool = False,
    purification: Literal["ipp1", "ipp2", "ipp3"] = "ipp1",
    max_iter: int = 10,
    alpha: float = 0.05,
    proportion_range: tuple[float, float] = (0.001, 0.999),
) -> DeltaPlotResult:
    r"""Angoff's delta plot for 0 / 1 items and two groups (Angoff & Ford, 1973).

    The proportion correct :math:`p_{gj}` of item :math:`j` in group :math:`g` becomes the
    delta score

    .. math::
        \Delta_{gj}=4\,\Phi^{-1}(1-p_{gj})+13,

    and the points :math:`(\Delta_{Rj},\Delta_{Fj})` are summarized by their major axis
    :math:`\Delta_F=a+b\,\Delta_R`,

    .. math::
        b=\frac{s_F^2-s_R^2+\sqrt{(s_F^2-s_R^2)^2+4s_{RF}^2}}{2s_{RF}},\qquad
        a=\bar\Delta_F-b\,\bar\Delta_R,

    with :math:`s_R^2, s_F^2, s_{RF}` the variances and covariance of the deltas over the items.
    The signed perpendicular distance of item :math:`j` is

    .. math::
        D_j=\frac{b\,\Delta_{Rj}-\Delta_{Fj}+a}{\sqrt{b^2+1}},

    positive when the item is easier for the focal group than the axis predicts. An item is
    flagged when :math:`\lvert D_j\rvert` exceeds the threshold: a fixed value (1.5 in Angoff &
    Ford's practice) or, with ``threshold="normal"``, :math:`z_{1-\alpha/2}\,\hat\sigma_D` with
    :math:`\hat\sigma_D^2=\mathbf c^\top S\,\mathbf c`, :math:`\mathbf c=(b,-1)^\top/\sqrt{b^2+1}`
    and :math:`S` the covariance matrix of the deltas (Magis & Facon, 2012). With ``purify=True``
    the axis is refitted to the items not flagged until the flagged set repeats (Magis & Facon,
    2013). No matching score is involved, so the method does not separate DIF from a difference
    in the groups' ability unless the items differ little in discrimination. deltaPlotR:
    ``deltaPlot()``; difR: ``difTID()``.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Respondents x items of 0 / 1 scores; NaN is missing (each proportion uses the
        respondents who answered the item).
    group : pandas.Series, numpy.ndarray or sequence
        Group label of each respondent.
    focal : object
        Label of the focal group; every other respondent is in the reference group.
    items : sequence of str, optional
        Items to analyse (default: all). At least three.
    threshold : float or "normal", default "normal"
        A fixed threshold on :math:`\lvert D_j\rvert`, or the normal threshold.
    purify : bool, default False
        Iterative purification of the major axis.
    purification : {"ipp1", "ipp2", "ipp3"}, default "ipp1"
        How the normal threshold is updated during purification (Magis & Facon, 2013):
        ``"ipp1"`` keeps the threshold of the first fit; ``"ipp2"`` recomputes it with the new
        axis and the covariance matrix of all items; ``"ipp3"`` with the new axis and the
        covariance matrix of the items not flagged. Ignored with a fixed threshold.
    max_iter : int, default 10
        Maximum number of purification iterations.
    alpha : float, default 0.05
        Level of the normal threshold.
    proportion_range : tuple of float, default (0.001, 0.999)
        Proportions are moved into this range before the transformation, so that a proportion
        of 0 or 1 has a finite delta.

    Returns
    -------
    DeltaPlotResult

    Raises
    ------
    SpecificationError
        Items not 0 / 1, an unknown item or focal label, fewer than three items, an item without
        responses in a group, deltas that do not vary across items, or inconsistent options.

    References
    ----------
    Angoff, W. H., & Ford, S. F. (1973). Item-race interaction on a test of scholastic aptitude.
    *Journal of Educational Measurement, 10*(2), 95–105.

    Magis, D., & Facon, B. (2012). Angoff's delta method revisited: Improving DIF detection
    under small samples. *British Journal of Mathematical and Statistical Psychology, 65*(2),
    302–321.

    Magis, D., & Facon, B. (2013). Item purification does not always improve DIF detection: A
    counterexample with Angoff's delta plot. *Educational and Psychological Measurement,
    73*(2), 293–311.
    """
    what = "delta_plot()"
    names, values = _scores(data, what)
    n_obs = values.shape[0]
    labels = np.asarray(group, dtype=object).ravel()
    if labels.shape[0] != n_obs:
        raise SpecificationError(f"group has {labels.shape[0]} labels for {n_obs} respondents.")
    if pd.isna(pd.Series(labels)).any():
        raise SpecificationError("group has missing labels.")
    is_focal = labels == focal
    if not is_focal.any():
        raise SpecificationError(f"Focal group {focal!r} does not occur in group.")
    if is_focal.all():
        raise SpecificationError("No reference respondents: every row belongs to a focal group.")
    fixed = not isinstance(threshold, str)
    if isinstance(threshold, str):
        if threshold != "normal":
            raise SpecificationError(
                f"threshold must be a positive number or 'normal', got {threshold!r}."
            )
    elif isinstance(threshold, bool) or not float(threshold) > 0.0:
        raise SpecificationError(
            f"threshold must be a positive number or 'normal', got {threshold!r}."
        )
    if purification not in ("ipp1", "ipp2", "ipp3"):
        raise SpecificationError(
            f"Unknown purification={purification!r}; use 'ipp1', 'ipp2' or 'ipp3'."
        )
    if not 0.0 < alpha < 1.0:
        raise SpecificationError(f"alpha must be in (0, 1), got {alpha}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be at least 1, got {max_iter}.")
    low, high = (float(v) for v in proportion_range)
    if not 0.0 < low < high < 1.0:
        raise SpecificationError(
            f"proportion_range must satisfy 0 < low < high < 1, got {proportion_range!r}."
        )
    tested = _select(names, items, "items")
    if tested.size < 3:
        raise SpecificationError(f"{what} needs at least three items, got {tested.size}.")
    sub = values[:, tested]
    item_names = [names[j] for j in tested]
    if not np.isin(sub[~np.isnan(sub)], (0.0, 1.0)).all():
        raise SpecificationError(f"{what} needs 0 / 1 item scores.")
    answered = ~np.isnan(sub)
    for rows, label in ((~is_focal, "reference"), (is_focal, "focal")):
        empty = [n for n, c in zip(item_names, answered[rows].sum(axis=0), strict=True) if c == 0]
        if empty:
            raise SpecificationError(f"No {label} respondent answered {empty}.")
    props = np.column_stack([np.nanmean(sub[~is_focal], axis=0), np.nanmean(sub[is_focal], axis=0)])
    deltas = 4.0 * norm.ppf(1.0 - np.clip(props, low, high)) + 13.0

    def fit(rows: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        intercept, slope, cov = _major_axis(deltas[rows])
        if not np.isfinite(slope):
            raise SpecificationError(
                "The major axis is undefined: the delta scores of a group do not vary across "
                "the items, or the two groups' deltas are uncorrelated."
            )
        direction = np.array([slope, -1.0]) / np.sqrt(slope**2 + 1.0)
        return intercept, slope, cov, direction

    def normal_threshold(direction: np.ndarray, cov: np.ndarray) -> float:
        return float(norm.ppf(1.0 - alpha / 2.0) * np.sqrt(direction @ cov @ direction))

    everything = np.ones(tested.size, dtype=bool)
    intercept, slope, cov_all, direction = fit(everything)
    cut = float(threshold) if fixed else normal_threshold(direction, cov_all)
    first_cut = cut
    distance = deltas @ direction + intercept / np.sqrt(slope**2 + 1.0)
    flags = np.abs(distance) > cut
    history = [flags]
    anchors = everything
    n_iter = 0
    converged = True
    if purify and flags.any():
        converged = False
        while n_iter < max_iter:
            if (~flags).sum() < 3:
                break
            n_iter += 1
            anchors = ~flags
            intercept, slope, cov_anchor, direction = fit(anchors)
            if fixed or purification == "ipp1":
                cut = first_cut
            elif purification == "ipp2":
                cut = normal_threshold(direction, cov_all)
            else:
                cut = normal_threshold(direction, cov_anchor)
            distance = deltas @ direction + intercept / np.sqrt(slope**2 + 1.0)
            new = np.abs(distance) > cut
            history.append(new)
            if np.array_equal(new, flags):
                converged = True
                break
            flags = new
        if not converged:
            warnings.warn(
                f"Purification did not converge in {n_iter} iterations; the table is from the "
                "last iteration.",
                ConvergenceWarning,
                stacklevel=2,
            )
    final = history[-1]
    table = pd.DataFrame(
        {
            "item": item_names,
            "p_reference": props[:, 0],
            "p_focal": props[:, 1],
            "delta_reference": deltas[:, 0],
            "delta_focal": deltas[:, 1],
            "distance": distance,
            "flagged": final,
        }
    )
    history_frame = pd.DataFrame(np.vstack(history), columns=item_names)
    history_frame.index.name = "step"
    return DeltaPlotResult(
        table=table,
        intercept=intercept,
        slope=slope,
        threshold=cut,
        anchor_items=[n for n, keep in zip(item_names, anchors, strict=True) if keep],
        n_iter=n_iter,
        converged=converged,
        flag_history=history_frame,
    )
