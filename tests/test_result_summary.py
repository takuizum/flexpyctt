"""summary() and str() of the result classes (CONTRIBUTING.md, "API conventions")."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

import flexpyctt
from flexpyctt._result import ResultMixin
from flexpyctt.errors import SpecificationError

RESULT_CLASSES = sorted(name for name in flexpyctt.__all__ if name.endswith("Result"))


@pytest.fixture(scope="module")
def responses() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    theta = rng.normal(size=400)
    prob = 1 / (1 + np.exp(-(theta[:, None] - np.linspace(-1.0, 1.0, 8))))
    return pd.DataFrame(
        (rng.random((400, 8)) < prob).astype(int), columns=[f"q{j}" for j in range(1, 9)]
    )


@pytest.mark.parametrize("name", RESULT_CLASSES)
def test_every_result_class_is_a_frozen_dataclass_with_a_summary(name: str) -> None:
    cls: Any = getattr(flexpyctt, name)
    assert dataclasses.is_dataclass(getattr(flexpyctt, name))
    assert cls.__dataclass_params__.frozen
    assert issubclass(cls, ResultMixin)
    fields = {f.name for f in dataclasses.fields(cls)}
    assert "summary" not in fields
    for listed in cls._summary_fields or ():
        assert listed in fields or isinstance(getattr(cls, listed), property), listed


def test_summary_lists_single_values_then_tables(responses: pd.DataFrame) -> None:
    result = flexpyctt.coefficient_alpha(responses)
    text = result.summary()
    lines = text.splitlines()
    assert lines[0] == "flexpyctt AlphaResult"
    assert f"{result.alpha:.4f}" in lines[1]
    assert "n_obs:" in text and "400" in text
    assert text.index("n_obs:") < text.index("if_deleted:")
    assert f"{result.alpha:.2f}" in result.summary(digits=2).splitlines()[1]
    assert f"{result.alpha:.4f}" not in result.summary(digits=2)


def test_summary_leaves_out_what_does_not_apply(responses: pd.DataFrame) -> None:
    result = flexpyctt.conditional_sem(responses)
    assert result.lord_k is None
    assert "lord_k" not in result.summary()
    assert "lord_k" not in str(result)
    assert "lord_k" in flexpyctt.conditional_sem(responses, method="compound_binomial").summary()


def test_summary_can_show_properties_and_shows_small_values(responses: pd.DataFrame) -> None:
    group = np.repeat(["r", "f"], 200)
    dif = flexpyctt.mantel_haenszel(responses, group=group, focal="f")
    assert "flagged_items:" in dif.summary()
    assert "flag_history" not in dif.summary()
    glb = flexpyctt.greatest_lower_bound(responses)
    gap_line = next(line for line in glb.summary().splitlines() if "gap:" in line)
    assert 0.0 < glb.gap < 5e-5
    assert "e-" in gap_line


def test_str_is_one_line_and_repr_is_the_dataclass_repr(responses: pd.DataFrame) -> None:
    result = flexpyctt.split_half(responses)
    assert "\n" not in str(result)
    assert str(result).startswith("SplitHalfResult(correlation=")
    assert "n_obs=400" in str(result)
    assert repr(result).startswith("SplitHalfResult(correlation=")
    assert "halves=" in repr(result) and "halves=" not in str(result)


@pytest.mark.parametrize("digits", [-1, 1.5, True, "4"])
def test_summary_rejects_digits_that_are_not_a_count(
    responses: pd.DataFrame, digits: object
) -> None:
    with pytest.raises(SpecificationError, match="digits"):
        flexpyctt.split_half(responses).summary(digits=digits)  # type: ignore[arg-type]
