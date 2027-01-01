"""Arguments renamed in 0.2 keep their former names for one minor version.

``dimtest(n_bootstrap=)`` and ``comparison_data(n_samples=)`` became ``n_replications=``
(CONTRIBUTING.md, "API conventions"): the former keyword gives the same result with one
``DeprecationWarning`` that points at the caller, and passing both names is an error.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyctt import comparison_data, dimtest
from flexpyctt._validation import renamed_arguments
from flexpyctt.errors import SpecificationError


def _binary(seed: int = 3, n: int = 400, p: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n, 1))
    scores = (theta + rng.normal(size=(n, p)) > rng.normal(scale=0.5, size=p)).astype(float)
    return pd.DataFrame(scores, columns=[f"i{j + 1}" for j in range(p)])


def _continuous(seed: int = 4, n: int = 200, p: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, 1)) + rng.normal(size=(n, p))
    return pd.DataFrame(scores, columns=[f"v{j + 1}" for j in range(p)])


def _dimtest(**kwargs: Any) -> Any:
    return dimtest(_binary(), rng=1, **kwargs)


def _comparison_data(**kwargs: Any) -> Any:
    return comparison_data(_continuous(), rng=1, max_factors=2, n_population=500, **kwargs)


CASES: list[tuple[Callable[..., Any], str, int]] = [
    (_dimtest, "n_bootstrap", 12),
    (_comparison_data, "n_samples", 20),
]
IDS = ["dimtest", "comparison_data"]


def _same(first: Any, second: Any) -> None:
    for name in first.__dataclass_fields__:
        a, b = getattr(first, name), getattr(second, name)
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b)
        elif isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b)
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b, name


@pytest.mark.parametrize(("call", "old", "value"), CASES, ids=IDS)
def test_former_name_gives_the_same_result_with_one_warning(
    call: Callable[..., Any], old: str, value: int
) -> None:
    expected = call(n_replications=value)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call(**{old: value})
    assert len(caught) == 1
    warning = caught[0]
    assert warning.category is DeprecationWarning
    assert f"({old}=) is deprecated" in str(warning.message)
    assert "use n_replications= instead" in str(warning.message)
    _same(result, expected)


def test_warning_points_at_the_caller() -> None:
    """``stacklevel=2``: the warning is attributed to the line that calls the function."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        dimtest(_binary(), rng=1, n_bootstrap=12)  # type: ignore[call-arg]
        comparison_data(  # type: ignore[call-arg]
            _continuous(), rng=1, max_factors=2, n_population=500, n_samples=20
        )
    assert [w.filename for w in caught] == [__file__, __file__]
    assert [w.lineno for w in caught] == [line, line + 1]


@pytest.mark.parametrize(("call", "old", "value"), CASES, ids=IDS)
def test_both_names_raise(call: Callable[..., Any], old: str, value: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(SpecificationError, match=f"both n_replications= and .* {old}="):
            call(n_replications=value, **{old: value})


@pytest.mark.parametrize(("call", "old", "value"), CASES, ids=IDS)
def test_new_name_does_not_warn(call: Callable[..., Any], old: str, value: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        call(n_replications=value)
        call()


@pytest.mark.parametrize(
    ("function", "old", "default"),
    [(dimtest, "n_bootstrap", 100), (comparison_data, "n_samples", 500)],
)
def test_signature_shows_the_current_name_only(
    function: Callable[..., Any], old: str, default: int
) -> None:
    parameters = inspect.signature(function).parameters
    assert old not in parameters
    assert parameters["n_replications"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["n_replications"].default == default
    assert f"``{old}`` is the former name of ``n_replications``" in (function.__doc__ or "")


@pytest.mark.parametrize(("call", "old", "value"), CASES, ids=IDS)
def test_former_name_is_validated_like_the_current_one(
    call: Callable[..., Any], old: str, value: int
) -> None:
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(SpecificationError, match="n_replications must be an integer"),
    ):
        call(**{old: 1})


def test_decorator_leaves_other_arguments_alone() -> None:
    @renamed_arguments(old="new", older="newer")
    def function(first: int, *, new: int = 1, newer: int = 2, other: int = 3) -> tuple[int, ...]:
        """Docstring."""
        return first, new, newer, other

    assert function(0) == (0, 1, 2, 3)
    assert function(0, new=5, other=7) == (0, 5, 2, 7)
    with pytest.warns(DeprecationWarning) as caught:
        assert function(0, old=5, older=6) == (0, 5, 6, 3)  # type: ignore[call-arg]
    assert len(caught) == 2
    assert function.__name__ == "function" and function.__doc__ == "Docstring."
    with pytest.raises(TypeError):
        function(0, unknown=1)  # type: ignore[call-arg]
