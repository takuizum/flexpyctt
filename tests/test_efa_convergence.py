"""The ``converged`` flag of the factor extraction (DESIGN.md §5, "Convergence"; issue #21).

``converged`` is decided from the projected gradient at the returned point, not from the
message L-BFGS-B ends with. The optimizer's outcomes are imitated by wrapping
``scipy.optimize.minimize``, so the tests do not depend on which matrices hit an abnormal line
search on a given platform.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from flexpyctt import _efa, coefficient_omega, efa, hull
from flexpyctt.errors import ConvergenceWarning, HeywoodWarning
from reference_data import load_reference

pytestmark = pytest.mark.filterwarnings("ignore::flexpyctt.errors.HeywoodWarning")


def _simulate(seed: int, p: int = 10, k: int = 2, n: int = 300) -> np.ndarray:
    """Continuous scores of a ``k``-factor model (the generator of issue #21)."""
    rng = np.random.default_rng(seed)
    loadings = rng.uniform(0.2, 0.8, (p, k)) * (rng.random((p, k)) < 0.7)
    out: np.ndarray = rng.normal(size=(n, k)) @ loadings.T + rng.normal(size=(n, p))
    return out


def _corr(seed: int) -> np.ndarray:
    out: np.ndarray = np.corrcoef(_simulate(seed), rowvar=False)
    return out


def _heywood_corr() -> np.ndarray:
    cases = load_reference("v28_efa_hull")["cases"]
    return np.asarray(next(c for c in cases if c["name"] == "tetrachoric_sim")["correlation"])


def _patch_minimize(
    monkeypatch: pytest.MonkeyPatch, *, max_iter: int | None = None, **overrides: Any
) -> None:
    """Make the optimizer stop after ``max_iter`` iterations and / or report ``overrides``."""

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if max_iter is not None:
            kwargs["options"] = {**kwargs["options"], "maxiter": max_iter}
        result = scipy.optimize.minimize(*args, **kwargs)
        for name, value in overrides.items():
            result[name] = value
        return result

    monkeypatch.setattr(_efa, "minimize", wrapped)


_ABNORMAL: dict[str, Any] = {"success": False, "status": 2, "message": "ABNORMAL: "}


@pytest.mark.parametrize("method", ["uls", "ml"])
@pytest.mark.parametrize("n_factors", [1, 2, 3])
def test_abnormal_line_search_at_a_minimum_is_converged(
    monkeypatch: pytest.MonkeyPatch, method: str, n_factors: int
) -> None:
    """An optimizer that reports failure at the minimum: the flag is true and nothing warns."""
    corr = _corr(7)
    plain = efa(corr, n_factors=n_factors, method=method)  # type: ignore[arg-type]
    _patch_minimize(monkeypatch, max_iter=None, **_ABNORMAL)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        result = efa(corr, n_factors=n_factors, method=method)  # type: ignore[arg-type]
    assert result.converged
    pd.testing.assert_frame_equal(result.loadings, plain.loadings)
    pd.testing.assert_series_equal(result.uniquenesses, plain.uniquenesses)
    assert result.objective == plain.objective and result.fit == plain.fit


@pytest.mark.parametrize(
    ("seed", "n_factors", "method"),
    [(97, 1, "uls"), (143, 2, "uls"), (7, 3, "ml"), (13, 3, "ml"), (16, 3, "ml")],
)
def test_issue_21_cases_are_converged(seed: int, n_factors: int, method: str) -> None:
    """The solutions that had ``converged=False`` in issue #21 (macOS arm64, SciPy 1.18)."""
    corr = _corr(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        result = efa(corr, n_factors=n_factors, method=method)  # type: ignore[arg-type]
    assert result.converged
    gradient = _efa.projected_gradient(result.uniquenesses.to_numpy(), corr, n_factors, method)
    assert np.abs(gradient).max() < 1e-6


@pytest.mark.parametrize("method", ["uls", "ml"])
def test_iteration_limit_is_not_converged(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """Stopped after two iterations, away from the minimum: false, with a warning."""
    corr = _corr(7)
    _patch_minimize(monkeypatch, max_iter=2)
    with pytest.warns(ConvergenceWarning, match="2-factor solution did not converge"):
        result = efa(corr, n_factors=2, method=method)  # type: ignore[arg-type]
    assert not result.converged
    gradient = _efa.projected_gradient(result.uniquenesses.to_numpy(), corr, 2, method)
    assert np.abs(gradient).max() > 1e-4


def test_reported_success_away_from_a_minimum_is_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optimizer's ``success`` does not decide: the gradient at the returned point does."""
    corr = _corr(7)
    _patch_minimize(monkeypatch, max_iter=2, success=True, status=0)
    with pytest.warns(ConvergenceWarning):
        result = efa(corr, n_factors=2)
    assert not result.converged


def test_heywood_case_is_converged() -> None:
    """A uniqueness on its bound with the gradient pointing outwards satisfies the conditions."""
    corr = _heywood_corr()
    with pytest.warns(HeywoodWarning) as caught:
        result = efa(corr, n_factors=3)
    assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert result.heywood and result.converged
    psi = result.uniquenesses.to_numpy()
    _, gradient = _efa._uls_objective(psi, corr, 3)
    on_bound = psi <= _efa.UNIQUENESS_FLOOR
    assert on_bound.any() and np.all(gradient[on_bound] > 1e-4)
    projected = _efa.projected_gradient(psi, corr, 3, "uls")
    assert np.all(projected[on_bound] == 0.0) and np.abs(projected).max() < 1e-6


def test_gradient_into_the_feasible_region_at_a_bound_is_not_stationary() -> None:
    """On a bound the sign of the gradient matters: pointing inwards is not a minimum."""
    corr = _corr(7)
    solution = _efa.fit_factors(corr, 2, "uls")
    assert solution.converged and _efa.is_stationary(solution, corr, "uls")
    psi = np.full(corr.shape[0], _efa.UNIQUENESS_FLOOR)
    _, gradient = _efa._uls_objective(psi, corr, 2)
    assert np.any(gradient < -1e-3)
    moved = _efa.FactorSolution(solution.loadings, psi, solution.objective, True, solution.n_iter)
    assert not _efa.is_stationary(moved, corr, "uls")


def test_omega_and_hull_follow_the_same_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """``coefficient_omega()`` and ``hull()`` use the same extraction and the same flag."""
    scores = pd.DataFrame(_simulate(7)).add_prefix("i")
    corr = scores.corr().to_numpy()
    _patch_minimize(monkeypatch, max_iter=None, **_ABNORMAL)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("ignore", HeywoodWarning)
        coefficient_omega(scores, correlation="pearson")
        table = hull(corr, n_obs=300, max_factors=3).table
    assert table["converged"].all()

    _patch_minimize(monkeypatch, max_iter=2)
    with pytest.warns(ConvergenceWarning, match="1-factor solution did not converge"):
        coefficient_omega(scores, correlation="pearson")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = hull(corr, n_obs=300, max_factors=3).table
    assert list(table["converged"]) == [True, False, False, False]
