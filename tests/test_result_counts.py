"""``n_items`` and ``n_obs`` on the result classes (CONTRIBUTING.md, "API conventions").

The classes released in 0.1 without them got them in 0.2 as last fields with the default
``None``, so that a result built the old way (positionally or by keyword) still works.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import flexpyctt as fc

N_OBS, N_ITEMS = 400, 8


@pytest.fixture(scope="module")
def responses() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    theta = rng.normal(size=N_OBS)
    prob = 1 / (1 + np.exp(-(theta[:, None] - np.linspace(-1.0, 1.0, N_ITEMS))))
    return pd.DataFrame(
        (rng.random((N_OBS, N_ITEMS)) < prob).astype(int),
        columns=[f"q{j}" for j in range(1, N_ITEMS + 1)],
    )


def _corr(data: pd.DataFrame) -> np.ndarray:
    out: np.ndarray = data.corr().to_numpy()
    return out


CALLS: dict[str, tuple[Callable[[pd.DataFrame], Any], int | None]] = {
    "empirical_kaiser": (lambda d: fc.empirical_kaiser(_corr(d), n_obs=N_OBS), N_OBS),
    "velicer_map": (lambda d: fc.velicer_map(_corr(d)), None),
    "parallel_analysis": (
        lambda d: fc.parallel_analysis(d, rng=0, correlation="pearson", n_replications=10),
        N_OBS,
    ),
    "detect": (lambda d: fc.detect(d, [1, 1, 1, 1, 2, 2, 2, 2]), N_OBS),
    "exploratory_detect": (lambda d: fc.exploratory_detect(d, rng=0), N_OBS),
    "efa": (lambda d: fc.efa(_corr(d), n_factors=1, n_obs=N_OBS), N_OBS),
    "efa without n_obs": (lambda d: fc.efa(_corr(d), n_factors=1), None),
    "efa rotated": (
        lambda d: fc.efa(_corr(d), n_factors=2, n_obs=N_OBS, rotation="varimax"),
        N_OBS,
    ),
    "hull": (lambda d: fc.hull(_corr(d), n_obs=N_OBS, max_factors=2), N_OBS),
    "hull without n_obs": (lambda d: fc.hull(_corr(d), max_factors=2), None),
    "comparison_data": (
        lambda d: fc.comparison_data(d, rng=0, max_factors=1, n_population=500, n_replications=10),
        N_OBS,
    ),
    "dimtest": (lambda d: fc.dimtest(d, rng=0, n_replications=10), N_OBS),
    "dimtest with assessment_items": (
        lambda d: fc.dimtest(d, rng=0, n_replications=10, assessment_items=["q1", "q2"]),
        N_OBS,
    ),
    "coefficient_omega": (lambda d: fc.coefficient_omega(d, correlation="pearson"), N_OBS),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_counts_are_populated(name: str, responses: pd.DataFrame) -> None:
    call, n_obs = CALLS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fc.errors.FlexpycttWarning)
        result = call(responses)
    assert result.n_items == N_ITEMS and isinstance(result.n_items, int)
    fields = {f.name for f in dataclasses.fields(result)}
    if "n_obs" in fields:
        assert result.n_obs == n_obs
        assert n_obs is None or isinstance(result.n_obs, int)
    else:
        assert n_obs is None
    summary = result.summary()
    assert re.search(rf"^  n_items:\s+{N_ITEMS}$", summary, flags=re.M)
    assert ("n_obs:" in summary) == (n_obs is not None)


def test_respondents_without_any_response_are_not_counted_by_omega(
    responses: pd.DataFrame,
) -> None:
    data = responses.astype(float)
    data.iloc[0, :] = np.nan
    data.iloc[1, 0] = np.nan
    assert fc.coefficient_omega(data, correlation="pearson").n_obs == N_OBS - 1


def test_efa_and_hull_take_n_obs_from_a_polychoric_result(responses: pd.DataFrame) -> None:
    correlation = fc.polychoric(responses)
    assert correlation.n_items == N_ITEMS
    assert "n_items:" in correlation.summary()
    assert isinstance(correlation.n_obs, pd.DataFrame)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fc.errors.FlexpycttWarning)
        assert fc.efa(correlation, n_factors=1).n_obs == N_OBS
        assert fc.hull(correlation, max_factors=2).n_obs == N_OBS


@pytest.mark.parametrize(
    ("cls", "added"),
    [
        (fc.EmpiricalKaiserResult, ["n_items"]),
        (fc.MAPResult, ["n_items"]),
        (fc.ParallelAnalysisResult, ["n_items", "n_obs"]),
        (fc.DetectResult, ["n_items"]),
        (fc.ExploratoryDetectResult, ["n_items", "n_obs"]),
        (fc.EFAResult, ["n_items", "n_obs"]),
        (fc.HullResult, ["n_items", "n_obs"]),
        (fc.ComparisonDataResult, ["n_items", "n_obs"]),
        (fc.DimtestResult, ["n_items", "n_obs"]),
        (fc.OmegaResult, ["n_items", "n_obs"]),
    ],
)
def test_added_fields_are_last_and_optional(cls: Any, added: list[str]) -> None:
    """A result can still be built as in 0.1: the added fields are last and default to None."""
    fields = dataclasses.fields(cls)
    assert [f.name for f in fields][-len(added) :] == added
    assert all(f.default is None for f in fields[-len(added) :])


def test_polychoric_result_is_built_as_before(responses: pd.DataFrame) -> None:
    """flexpyirt builds ``PolychoricResult`` itself: no field was added, ``n_items`` is derived."""
    result = fc.polychoric(responses)
    names = [f.name for f in dataclasses.fields(result)]
    assert "n_items" not in names and names[-1] == "min_eigenvalue"
    rebuilt = fc.PolychoricResult(**{name: getattr(result, name) for name in names})
    assert rebuilt.n_items == N_ITEMS
