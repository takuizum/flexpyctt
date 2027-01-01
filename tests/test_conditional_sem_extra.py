"""Compound binomial and bootstrap CSEM and the CSEM of scale scores (V68).

Against base R (enumeration and closed forms written from the formulas), csemTools and
betafunctions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyctt import CSEMResult, conditional_sem
from flexpyctt.errors import SpecificationError
from reference_data import load_reference

REF = load_reference("v68_conditional_sem_extra")
CB = REF["compound_binomial"]
BOOT = REF["bootstrap"]
SCALE = REF["scale"]

# Base R values are unrounded; Lord's k there is a numerical root.
EXACT = 1e-10
ROOT = 1e-11
# csemTools rounds csemStrong and csemBoots to 12 decimals.
ROUNDED = 5e-12
# Bootstrap: 20,000 replications. The Monte Carlo SE of a CSEM is about sqrt(1 / (2 B)) = 0.5%
# of its value (a little more at extreme scores); 2% is about four of them, and 3% covers the
# difference of two bootstraps.
N_BOOT = 20_000
MONTE_CARLO = 0.02
TWO_MONTE_CARLO = 0.03
CONVERSIONS = ["linear", "curved", "rounded", "s_shaped"]
WIDTHS = ["default", "1", "2", "3"]


def _data(name: str) -> pd.DataFrame:
    case = REF["data"][name]
    return pd.DataFrame(case["scores"], columns=case["items"], dtype=np.float64)


BINARY = _data("binary")
ORDINAL = _data("ordinal")


def _csemtools(block: dict[str, Any], key: str = "csemtools") -> Any:
    if block.get(key) is None:
        pytest.skip("the reference was generated without csemTools")
    return block[key]


def _width(key: str) -> int | None:
    return None if key == "default" else int(key)


# ----------------------------------------------------------------- compound binomial
def test_compound_binomial_matches_the_enumerated_model() -> None:
    result = conditional_sem(BINARY, method="compound_binomial")
    assert result.method == "compound_binomial"
    assert list(result.table.index) == CB["score"]
    np.testing.assert_array_equal(result.table["n"], CB["n"])
    assert result.lord_k == pytest.approx(CB["k"], abs=ROOT)
    np.testing.assert_allclose(result.table["csem"], CB["csem"], rtol=0.0, atol=ROOT)
    lord = conditional_sem(BINARY)
    ratio = (result.table["csem"] / lord.table["csem"]).iloc[1:-1] ** 2
    np.testing.assert_allclose(ratio, CB["factor"], rtol=0.0, atol=ROOT)


def test_lords_k_reproduces_kr20_in_the_model() -> None:
    result = conditional_sem(BINARY, method="compound_binomial")
    keats = conditional_sem(BINARY, method="keats")
    assert result.lord_k is not None and keats.reliability is not None
    j, total = result.n_items, BINARY.sum(axis=1)
    d = total.mean() * (j - total.mean()) - total.var(ddof=0)
    model = (j - 2 * result.lord_k) * d / (j * (j - 1) + 2 * result.lord_k)
    kr20_error = total.var(ddof=0) * (1 - keats.reliability)
    assert model == pytest.approx(kr20_error, rel=1e-12)
    assert CB["model_mean_error_variance"] == pytest.approx(kr20_error, rel=1e-9)
    assert keats.reliability == pytest.approx(CB["kr20"], abs=1e-12)
    # The mean of the estimates is close to, not equal to, the KR-20 error variance.
    assert result.sem**2 == pytest.approx(kr20_error, rel=0.02)
    assert abs(result.sem**2 - kr20_error) > 1e-6


def test_two_term_distribution_has_the_variance_the_estimate_uses() -> None:
    j, k = len(CB["score"]) - 1, CB["k"]
    for block in CB["distribution"]:
        zeta, probability = block["zeta"], np.asarray(block["probability"])
        assert probability.sum() == pytest.approx(1.0, abs=1e-12)
        assert block["mean"] == pytest.approx(j * zeta, abs=1e-12)
        assert block["variance"] == pytest.approx((j - 2 * k) * zeta * (1 - zeta), abs=1e-11)


def test_lords_k_matches_betafunctions() -> None:
    reference = _csemtools(CB, "betafunctions")
    result = conditional_sem(BINARY, method="compound_binomial")
    assert result.lord_k == pytest.approx(reference["k"], abs=1e-12)
    # Lords.k() itself takes the variance of the total with divisor N - 1: the same formula,
    # written with the reliability, gives its value.
    j, total = result.n_items, BINARY.sum(axis=1)
    variance = total.var(ddof=1)
    d = total.mean() * (j - total.mean()) - variance
    error = variance * (1 - CB["kr20"])
    assert j * (d - (j - 1) * error) / (2 * (d + error)) == pytest.approx(
        reference["k_sample_variance"], abs=1e-12
    )
    assert abs(reference["k_sample_variance"] - result.lord_k) < 0.02
    # dcBinom() is the two-term distribution enumerated in base R.
    for ours, theirs in zip(CB["distribution"], reference["distribution"], strict=True):
        assert ours["zeta"] == theirs["zeta"]
        np.testing.assert_allclose(ours["probability"], theirs["probability"], rtol=0, atol=1e-14)


def test_compound_binomial_is_lord_for_equally_difficult_items() -> None:
    # Every item has the same proportion correct: the columns are rotations of one pattern.
    pattern = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
    data = np.vstack([np.roll(pattern, shift, axis=1) for shift in range(4)]).astype(float)
    result = conditional_sem(data, method="compound_binomial")
    assert result.lord_k == 0.0
    np.testing.assert_array_equal(result.table["csem"], conditional_sem(data).table["csem"])


def test_csemtools_strong_uses_another_factor() -> None:
    # Documented difference (DESIGN section 11): csemStrong does not use Lord's k.
    reference = _csemtools(CB)
    lord = conditional_sem(BINARY).table["csem"].to_numpy()
    np.testing.assert_allclose(
        reference["csem"], np.sqrt(reference["factor"]) * lord, rtol=0.0, atol=ROUNDED
    )
    assert abs(reference["factor"] - CB["factor"]) > 0.01


# ----------------------------------------------------------------- bootstrap
def _check_bootstrap(result: CSEMResult, expected: dict[str, Any], rtol: float) -> None:
    rows = result.table.loc[expected["score"]]
    np.testing.assert_array_equal(rows["n"], expected["n"])
    np.testing.assert_allclose(rows["csem"], expected["csem"], rtol=rtol, atol=1e-12)


@pytest.mark.parametrize(("name", "data"), [("binary", BINARY), ("ordinal", ORDINAL)])
def test_bootstrap_converges_to_its_closed_form(name: str, data: pd.DataFrame) -> None:
    result = conditional_sem(data, method="bootstrap", n_replications=N_BOOT, rng=20270101)
    assert result.n_replications == N_BOOT
    assert list(result.table.index) == BOOT[name]["limit"]["score"]
    _check_bootstrap(result, BOOT[name]["limit"], MONTE_CARLO)
    limit = np.asarray(BOOT[name]["limit"]["csem"])
    n = result.table["n"].to_numpy()
    assert result.sem == pytest.approx(np.sqrt((n * limit**2).sum() / n.sum()), rel=0.01)


def test_bootstrap_limit_is_lord_for_binary_items() -> None:
    lord = conditional_sem(BINARY).table["csem"]
    limit = BOOT["binary"]["limit"]
    np.testing.assert_allclose(lord.loc[limit["score"]], limit["csem"], rtol=0.0, atol=EXACT)


@pytest.mark.parametrize(("name", "data"), [("binary", BINARY), ("ordinal", ORDINAL)])
def test_bootstrap_matches_csemtools_up_to_the_bias_factor(name: str, data: pd.DataFrame) -> None:
    reference = _csemtools(BOOT[name])
    j = data.shape[1]
    # csemBoots has no J / (J - 1); its own limit is the uncorrected closed form.
    limit = BOOT[name]["limit"]
    at = [limit["score"].index(score) for score in reference["score"]]
    np.testing.assert_allclose(
        reference["csem"],
        np.asarray(limit["csem_uncorrected"])[at],
        rtol=MONTE_CARLO,
        atol=1e-12,
    )
    result = conditional_sem(data, method="bootstrap", n_replications=N_BOOT, rng=7)
    rows = result.table.loc[reference["score"]]
    np.testing.assert_array_equal(rows["n"], reference["n"])
    np.testing.assert_allclose(
        rows["csem"] * np.sqrt((j - 1) / j), reference["csem"], rtol=TWO_MONTE_CARLO, atol=1e-12
    )


@pytest.mark.parametrize(("name", "data"), [("binary", BINARY), ("ordinal", ORDINAL)])
def test_stratified_bootstrap(name: str, data: pd.DataFrame) -> None:
    case = BOOT[name]
    result = conditional_sem(
        data, method="bootstrap", strata=case["strata"], n_replications=N_BOOT, rng=5
    )
    _check_bootstrap(result, case["strata_limit"], MONTE_CARLO)
    # The base R bootstrap has 4,000 replications (Monte Carlo SE about 1.1%).
    _check_bootstrap(result, case["strata_base"], 0.05)
    named = [[data.columns[j] for j in stratum] for stratum in case["strata"]]
    again = conditional_sem(data, method="bootstrap", strata=named, n_replications=N_BOOT, rng=5)
    pd.testing.assert_frame_equal(result.table, again.table)
    # Strata change the estimate.
    plain = np.asarray(case["limit"]["csem"])
    assert np.abs(np.asarray(case["strata_limit"]["csem"]) - plain).max() > 0.01


def test_bootstrap_is_reproducible() -> None:
    first = conditional_sem(ORDINAL, method="bootstrap", n_replications=200, rng=11)
    second = conditional_sem(ORDINAL, method="bootstrap", n_replications=200, rng=11)
    generator = conditional_sem(
        ORDINAL, method="bootstrap", n_replications=200, rng=np.random.default_rng(11)
    )
    other = conditional_sem(ORDINAL, method="bootstrap", n_replications=200, rng=12)
    pd.testing.assert_frame_equal(first.table, second.table)
    pd.testing.assert_frame_equal(first.table, generator.table)
    assert not first.table["csem"].equals(other.table["csem"])
    assert np.isfinite(conditional_sem(ORDINAL, method="bootstrap", n_replications=50).sem)


def test_bootstrap_in_blocks_of_respondents(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = conditional_sem(BINARY, method="bootstrap", n_replications=300, rng=3)
    monkeypatch.setattr("flexpyctt.measurement_error._BOOTSTRAP_BLOCK", 300 * 7)
    blocks = conditional_sem(BINARY, method="bootstrap", n_replications=300, rng=3)
    np.testing.assert_allclose(blocks.table["csem"], whole.table["csem"], rtol=1e-12)


def test_bootstrap_estimates_a_score_with_one_respondent() -> None:
    data = ORDINAL.to_numpy()
    total = data.sum(axis=1)
    keep = np.ones(total.size, dtype=bool)
    keep[np.flatnonzero(total == 12)[1:]] = False
    result = conditional_sem(data[keep], method="bootstrap", n_replications=500, rng=1)
    assert result.table.loc[12, "n"] == 1
    assert np.isfinite(result.table["csem"].to_numpy()[list(result.table.index).index(12)])


# ----------------------------------------------------------------- scale scores
@pytest.mark.parametrize("name", CONVERSIONS)
def test_binomial_scale_csem_matches_enumeration(name: str) -> None:
    case = SCALE["binary"][name]
    result = conditional_sem(BINARY, scale=case["conversion"])
    assert result.scale_method == "binomial"
    expected = case["binomial"]
    np.testing.assert_allclose(result.table["scale"], case["conversion"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        result.table["scale_csem"], expected["scale_csem"], rtol=0.0, atol=EXACT
    )
    assert result.scale_sem == pytest.approx(expected["scale_sem"], abs=EXACT)
    assert result.scale_reliability == pytest.approx(expected["scale_reliability"], abs=EXACT)
    # The raw-score part of the result is the one without scale.
    plain = conditional_sem(BINARY)
    pd.testing.assert_frame_equal(result.table[["n", "csem"]], plain.table)
    assert result.sem == plain.sem


def test_binomial_scale_csem_of_a_linear_conversion_is_lord_times_the_slope() -> None:
    result = conditional_sem(BINARY, scale=SCALE["binary"]["linear"]["conversion"])
    np.testing.assert_allclose(
        result.table["scale_csem"], 5.0 * result.table["csem"], rtol=0.0, atol=1e-10
    )
    assert result.scale_sem == pytest.approx(5.0 * result.sem, abs=1e-10)
    total_variance = BINARY.sum(axis=1).var(ddof=0)
    assert result.scale_reliability == pytest.approx(1 - result.sem**2 / total_variance, abs=1e-12)


@pytest.mark.parametrize("name", CONVERSIONS)
@pytest.mark.parametrize("width", WIDTHS)
def test_slope_scale_csem_matches_base_r_and_csemtools(name: str, width: str) -> None:
    case = SCALE["binary"][name]
    expected = case["slope"][width]
    result = conditional_sem(
        BINARY, scale=case["conversion"], scale_method="slope", half_width=_width(width)
    )
    assert result.scale_method == "slope"
    np.testing.assert_allclose(
        result.table["scale_csem"], expected["scale_csem"], rtol=0.0, atol=EXACT
    )
    assert result.scale_sem == pytest.approx(expected["scale_sem"], abs=EXACT)
    assert result.scale_reliability == pytest.approx(expected["scale_reliability"], abs=EXACT)
    np.testing.assert_allclose(
        result.table["scale_csem"], _csemtools(expected), rtol=0.0, atol=EXACT
    )


def test_default_half_width_is_the_rounded_mean_rule() -> None:
    case = SCALE["binary"]["curved"]
    used = case["slope"]["default"]["half_width_used"]
    default = conditional_sem(BINARY, scale=case["conversion"], scale_method="slope")
    given = conditional_sem(BINARY, scale=case["conversion"], scale_method="slope", half_width=used)
    pd.testing.assert_frame_equal(default.table, given.table)
    other = conditional_sem(
        BINARY, scale=case["conversion"], scale_method="slope", half_width=used + 1
    )
    assert not default.table["scale_csem"].equals(other.table["scale_csem"])


@pytest.mark.parametrize("width", ["2", "4"])
def test_slope_scale_csem_of_ordered_items(width: str) -> None:
    case = SCALE["ordinal"]
    expected = case["slope"][width]
    result = conditional_sem(
        ORDINAL, method="feldt_qualls", scale=case["conversion"], half_width=int(width)
    )
    assert result.scale_method == "slope"
    assert list(result.table.index) == case["raw"]
    np.testing.assert_allclose(result.table["csem"], case["csem"], rtol=0.0, atol=EXACT)
    np.testing.assert_allclose(
        result.table["scale_csem"], expected["scale_csem"], rtol=0.0, atol=EXACT
    )
    assert result.scale_sem == pytest.approx(expected["scale_sem"], abs=EXACT)
    assert result.scale_reliability == pytest.approx(expected["scale_reliability"], abs=EXACT)
    # csemTools takes the ends of the table as the ends of the conversion.
    raw = case["raw"]
    observed_range = pd.Series(np.asarray(case["conversion"])[raw], index=raw)
    cut = conditional_sem(
        ORDINAL, method="feldt_qualls", scale=observed_range, half_width=int(width)
    )
    np.testing.assert_allclose(
        cut.table["scale_csem"],
        _csemtools(expected, "csemtools_observed_range"),
        rtol=0.0,
        atol=EXACT,
    )


def test_scale_is_read_from_a_mapping_a_series_or_a_sequence() -> None:
    conversion = SCALE["binary"]["curved"]["conversion"]
    sequence = conditional_sem(BINARY, scale=conversion)
    array = conditional_sem(BINARY, scale=np.asarray(conversion))
    mapping = conditional_sem(BINARY, scale=dict(enumerate(conversion)))
    series = conditional_sem(BINARY, scale=pd.Series(conversion)[::-1])
    for other in (array, mapping, series):
        pd.testing.assert_frame_equal(sequence.table, other.table)
    # A conversion that starts below 0 and ends above J.
    wide = pd.Series(np.r_[0.0, conversion, 99.0], index=range(-1, len(conversion) + 1))
    pd.testing.assert_frame_equal(sequence.table, conditional_sem(BINARY, scale=wide).table)


def test_scale_columns_follow_the_band() -> None:
    conversion = SCALE["binary"]["linear"]["conversion"]
    result = conditional_sem(BINARY, method="keats", confidence_level=0.9, scale=conversion)
    assert list(result.table.columns) == ["n", "csem", "lower", "upper", "scale", "scale_csem"]
    assert result.scale_method == "slope"
    np.testing.assert_allclose(result.table["scale_csem"], 5.0 * result.table["csem"], rtol=1e-12)
    plain = conditional_sem(BINARY, method="keats", confidence_level=0.9)
    assert plain.scale_method is None and plain.scale_sem is None
    assert plain.scale_reliability is None and plain.lord_k is None and plain.n_replications is None


def test_scale_with_a_score_that_has_no_estimate() -> None:
    data = ORDINAL.to_numpy()
    total = data.sum(axis=1)
    keep = np.ones(total.size, dtype=bool)
    keep[np.flatnonzero(total == 12)[1:]] = False
    result = conditional_sem(data[keep], method="anova", scale=np.arange(25.0) * 2)
    assert np.isnan(result.table["scale_csem"].to_numpy()[list(result.table.index).index(12)])
    assert result.scale_sem == pytest.approx(2.0 * result.sem, rel=1e-12)
    constant = conditional_sem(data, method="anova", scale=np.full(25, 3.0))
    assert constant.scale_sem == 0.0
    assert constant.scale_reliability is not None and np.isnan(constant.scale_reliability)


# ----------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "compound_binomial", "strata": [[0, 1], [2, 3]]}, "strata applies only"),
        ({"method": "bootstrap", "n_replications": 1}, "n_replications"),
        ({"method": "bootstrap", "n_replications": 2.5}, "n_replications"),
        ({"method": "bootstrap", "rng": -1}, "rng"),
        ({"method": "bootstrap", "rng": "seed"}, "rng"),
        ({"method": "bootstrap", "strata": [[0], list(range(1, 12))]}, "at least two items"),
        ({"method": "bootstrap", "strata": [[0, 1], [1, 2]]}, "exactly one set"),
        ({"method": "bootstrap", "strata": [["i1", "nope"]]}, "unknown item"),
        ({"method": "bootstrap", "strata": "i1"}, "sequence of sequences"),
        ({"scale_method": "slope"}, "only with scale"),
        ({"half_width": 2}, "only with scale"),
        ({"scale": list(range(13)), "scale_method": "delta"}, "scale_method must be"),
        ({"scale": list(range(13)), "half_width": 2}, "half_width applies only"),
        ({"scale": list(range(13)), "scale_method": "slope", "half_width": 0}, "positive integer"),
        ({"scale": list(range(13)), "scale_method": "slope", "half_width": 1.5}, "positive"),
        ({"method": "keats", "scale": list(range(13)), "scale_method": "binomial"}, "only to"),
        ({"scale": list(range(12))}, "covers the raw scores"),
        ({"scale": {0: 1.0, 2: 2.0, 3: 4.0}}, "consecutive integers"),
        ({"scale": {0.5: 1.0, 1.5: 2.0}}, "consecutive integers"),
        ({"scale": [1.0, np.nan] + [2.0] * 11}, "missing or infinite"),
        ({"scale": "table"}, "scale must map"),
        ({"scale": [[1.0, 2.0]]}, "one-dimensional"),
        ({"scale": ["a", "b"]}, "numeric"),
    ],
)
def test_specification_errors(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecificationError, match=match):
        conditional_sem(BINARY, **kwargs)


def test_binomial_scale_needs_the_whole_range() -> None:
    data = BINARY[BINARY.sum(axis=1).between(1, 11)]
    with pytest.raises(SpecificationError, match="covers the raw scores"):
        conditional_sem(data, scale=pd.Series(np.arange(11.0), index=range(1, 12)))
    with pytest.raises(SpecificationError, match="integer total scores"):
        conditional_sem(ORDINAL / 2, method="anova", scale=np.arange(25.0))
    with pytest.raises(SpecificationError, match="0 / 1"):
        conditional_sem(ORDINAL, method="compound_binomial")
