"""Conditional standard errors of measurement against csemTools and base R (V58)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyctt import CSEMResult, coefficient_alpha, conditional_sem
from flexpyctt.errors import SpecificationError
from reference_data import load_reference

REF = load_reference("v58_conditional_sem")
CASES = {case["name"]: case for case in REF["cases"]}

# csemTools rounds to 12 decimals; the base R values are unrounded.
ROUNDED = 5e-12
CLOSED_FORM = 1e-12
PART_SETS = [(name, i) for name, case in CASES.items() for i in range(len(case["parts"]))]


def _scores(case: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(case["scores"], columns=case["items"], dtype=np.float64)


def _check_table(result: CSEMResult, expected: dict[str, Any], atol: float) -> None:
    rows = result.table.loc[expected["score"]]
    if "n" in expected:
        np.testing.assert_array_equal(rows["n"], expected["n"])
    np.testing.assert_allclose(rows["csem"], expected["csem"], rtol=0.0, atol=atol)


def test_lord_matches_csemtools() -> None:
    case = CASES["binary"]
    result = conditional_sem(_scores(case))
    assert result.method == "lord"
    assert list(result.table.index) == case["lord"]["score"]
    _check_table(result, case["lord"], ROUNDED)
    assert result.table["n"].sum() == result.n_obs == 400


def test_keats_matches_csemtools() -> None:
    case = CASES["binary"]
    scores = _scores(case)
    result = conditional_sem(scores, method="keats")
    _check_table(result, case["keats"], ROUNDED)
    assert result.reliability == pytest.approx(case["keats"]["kr20"], abs=CLOSED_FORM)
    assert result.kr21 == pytest.approx(case["keats"]["kr21"], abs=CLOSED_FORM)
    assert result.reliability == pytest.approx(coefficient_alpha(scores).alpha, abs=CLOSED_FORM)


def test_keats_error_variance_averages_to_the_reliability() -> None:
    scores = _scores(CASES["binary"])
    total_variance = scores.sum(axis=1).var(ddof=0)
    result = conditional_sem(scores, method="keats")
    assert result.reliability is not None
    assert result.sem**2 == pytest.approx(total_variance * (1 - result.reliability), rel=1e-12)
    given = conditional_sem(scores, method="keats", reliability=0.8)
    assert given.reliability == 0.8
    assert given.sem**2 == pytest.approx(total_variance * 0.2, rel=1e-12)
    lord = conditional_sem(scores)
    assert result.kr21 is not None
    assert lord.sem**2 == pytest.approx(total_variance * (1 - result.kr21), rel=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_anova_matches_csemtools(name: str) -> None:
    case = CASES[name]
    result = conditional_sem(_scores(case), method="anova")
    _check_table(result, case["anova"], ROUNDED)
    # csemTools leaves out the scores with a single respondent; they are NaN here.
    single = result.table["n"] == 1
    assert result.table.loc[single, "csem"].isna().all()
    assert result.table.loc[~single, "csem"].notna().all()
    assert sorted(result.table.index[~single]) == case["anova"]["score"]


@pytest.mark.parametrize(("name", "index"), PART_SETS)
def test_feldt_qualls_matches_csemtools_and_base_r(name: str, index: int) -> None:
    case = CASES[name]
    expected = case["parts"][index]
    result = conditional_sem(_scores(case), method="feldt_qualls", parts=expected["parts"])
    _check_table(result, expected["feldt_qualls"], ROUNDED)
    assert list(result.table.index) == expected["feldt_qualls_base"]["score"]
    _check_table(result, expected["feldt_qualls_base"], CLOSED_FORM)


@pytest.mark.parametrize(("name", "index"), PART_SETS)
def test_mollenkopf_matches_csemtools(name: str, index: int) -> None:
    case = CASES[name]
    expected = case["parts"][index]
    for fit in expected["mollenkopf"]:
        result = conditional_sem(
            _scores(case), method="mollenkopf", parts=expected["parts"], degree=fit["degree"]
        )
        _check_table(result, fit["table"], 1e-10)
        assert result.coefficients is not None
        assert result.coefficients.shape == (fit["degree"] + 1,)
        scores = result.table.index.to_numpy(dtype=np.float64)
        fitted = np.polynomial.polynomial.polyval(scores, result.coefficients)
        np.testing.assert_allclose(result.table["csem"] ** 2, np.maximum(fitted, 0.0), atol=1e-10)


@pytest.mark.parametrize(("name", "index"), PART_SETS)
def test_thorndike_matches_csemtools(name: str, index: int) -> None:
    case = CASES[name]
    expected = case["parts"][index]
    if expected["thorndike"] is None:
        with pytest.raises(SpecificationError, match="exactly two parts"):
            conditional_sem(_scores(case), method="thorndike", parts=expected["parts"])
        return
    result = conditional_sem(_scores(case), method="thorndike", parts=expected["parts"])
    _check_table(result, expected["thorndike"], ROUNDED)
    single = result.table["n"] == 1
    assert result.table.loc[single, "csem"].isna().all()
    assert sorted(result.table.index[~single]) == expected["thorndike"]["score"]


def _check_band(result: CSEMResult, expected: dict[str, Any], case: dict[str, Any]) -> None:
    # csemTools cuts the band off at the lowest and highest observed total score.
    low, high = case["total_range"]
    rows = result.table.loc[expected["score"]]
    np.testing.assert_allclose(rows["lower"].clip(lower=low), expected["lower"], atol=1e-10)
    np.testing.assert_allclose(rows["upper"].clip(upper=high), expected["upper"], atol=1e-10)


@pytest.mark.parametrize("name", list(CASES))
def test_confidence_band_matches_csemtools(name: str) -> None:
    case = CASES[name]
    scores = _scores(case)
    anova = conditional_sem(scores, method="anova", confidence_level=0.9)
    assert anova.confidence_level == 0.9
    assert list(anova.table.columns) == ["n", "csem", "lower", "upper"]
    _check_band(anova, case["anova"], case)
    for expected in case["parts"]:
        if expected["thorndike"] is not None:
            result = conditional_sem(
                scores, method="thorndike", parts=expected["parts"], confidence_level=0.9
            )
            _check_band(result, expected["thorndike"], case)


def test_confidence_band_is_score_plus_minus_z_csem() -> None:
    result = conditional_sem(_scores(CASES["binary"]), method="keats", confidence_level=0.95)
    scores = result.table.index.to_numpy(dtype=np.float64)
    half_width = 1.959963984540054 * result.table["csem"]
    np.testing.assert_allclose(result.table["lower"], scores - half_width, atol=CLOSED_FORM)
    np.testing.assert_allclose(result.table["upper"], scores + half_width, atol=CLOSED_FORM)
    assert conditional_sem(_scores(CASES["binary"])).confidence_level is None


def test_default_parts_are_the_items_and_names_work() -> None:
    case = CASES["ordinal"]
    scores = _scores(case)
    default = conditional_sem(scores, method="feldt_qualls")
    by_name = conditional_sem(scores, method="feldt_qualls", parts=[[c] for c in scores.columns])
    pd.testing.assert_frame_equal(default.table, by_name.table)
    halves = [["i1", "i4", "i5", "i8"], ["i2", "i3", "i6", "i7"]]
    named = conditional_sem(scores, method="feldt_qualls", parts=halves)
    _check_table(named, case["parts"][1]["feldt_qualls_base"], CLOSED_FORM)


def test_two_parts_are_the_centred_half_difference() -> None:
    scores = _scores(CASES["binary"])
    halves = [list(range(0, 12, 2)), list(range(1, 12, 2))]
    values = scores.to_numpy()
    difference = values[:, halves[0]].sum(axis=1) - values[:, halves[1]].sum(axis=1)
    squared = pd.Series((difference - difference.mean()) ** 2)
    expected = np.sqrt(squared.groupby(values.sum(axis=1)).mean())
    result = conditional_sem(scores, method="feldt_qualls", parts=halves)
    np.testing.assert_allclose(result.table["csem"], expected, atol=CLOSED_FORM)


def test_rows_with_missing_scores_are_dropped() -> None:
    scores = _scores(CASES["binary"])
    holed = scores.copy()
    holed.iloc[:5, 0] = np.nan
    halves = [list(range(6)), list(range(6, 12))]
    for method in ("lord", "keats", "anova", "feldt_qualls", "mollenkopf", "thorndike"):
        parts = halves if method == "thorndike" else None
        expected = conditional_sem(scores.iloc[5:], method=method, parts=parts)
        result = conditional_sem(holed, method=method, parts=parts)
        assert result.n_obs == 395
        pd.testing.assert_frame_equal(result.table, expected.table)


def test_numpy_input_and_result_fields() -> None:
    scores = _scores(CASES["binary"])
    result = conditional_sem(scores.to_numpy(), method="anova")
    assert (result.n_items, result.n_obs) == (12, 400)
    assert result.reliability is None and result.kr21 is None and result.coefficients is None
    assert result.table.index.name == "score"
    assert list(result.table.columns) == ["n", "csem"]
    estimable = result.table.dropna()
    expected = np.sqrt((estimable["n"] * estimable["csem"] ** 2).sum() / estimable["n"].sum())
    assert result.sem == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "difference"}, "method must be one of"),
        ({"method": "thorndike"}, "needs parts="),
        ({"confidence_level": 1.0}, "confidence_level must be in"),
        ({"method": "lord", "parts": [[0], [1]]}, "parts applies only"),
        ({"method": "lord", "reliability": 0.8}, "reliability applies only"),
        ({"method": "keats", "reliability": 1.0}, "reliability must be in"),
        ({"method": "mollenkopf", "degree": 0}, "degree must be"),
        ({"method": "mollenkopf", "degree": 2.0}, "degree must be an integer"),
        ({"method": "mollenkopf", "degree": 50}, "degree must be"),
        ({"method": "feldt_qualls", "parts": [list(range(12))]}, "at least two parts"),
        ({"method": "feldt_qualls", "parts": [[0, 1], [2, 3]]}, "every item"),
        ({"method": "feldt_qualls", "parts": [list(range(5)), list(range(5, 12))]}, "same number"),
        ({"method": "feldt_qualls", "parts": [["i1"], ["nope"]]}, "unknown item"),
        ({"method": "feldt_qualls", "parts": [[0], [99]]}, "outside"),
        ({"method": "feldt_qualls", "parts": "i1"}, "sequence of sequences"),
    ],
)
def test_invalid_options(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecificationError, match=match):
        conditional_sem(_scores(CASES["binary"]), **kwargs)


def test_invalid_data() -> None:
    ordinal = _scores(CASES["ordinal"])
    for method in ("lord", "keats"):
        with pytest.raises(SpecificationError, match="0 / 1"):
            conditional_sem(ordinal, method=method)
    with pytest.raises(SpecificationError, match="at least 2 items"):
        conditional_sem(ordinal.iloc[:, :1])
    with pytest.raises(SpecificationError, match="does not vary"):
        conditional_sem(np.array([[1, 0], [0, 1], [1, 0]]))
    with pytest.raises(SpecificationError, match="Fewer than two complete"):
        conditional_sem(np.array([[1.0, np.nan], [0.0, 1.0]]))
    # Two negatively related items: KR-20 is below zero.
    with pytest.raises(SpecificationError, match="KR-20 is negative"):
        conditional_sem(np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 1]]), method="keats")
