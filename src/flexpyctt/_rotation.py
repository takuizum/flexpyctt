r"""Rotation of factor loadings and the Schmid–Leiman transformation (DESIGN.md §5, §12).

The rotation criteria (varimax, quartimax, oblimin, geomin) with their gradients, the gradient
projection algorithm of Jennrich (2001, 2002; Bernaards & Jennrich, 2005) for orthogonal and
oblique rotation, promax (Hendrickson & White, 1964), the ordering and reflection of rotated
factors, and the second-order step of Schmid & Leiman (1957). Pure NumPy.

Notation: :math:`A` is the unrotated loading matrix (:math:`p\times k`), :math:`M` the rotation
matrix with rotated pattern :math:`L=AM` and factor correlations
:math:`\Phi=(M^\top M)^{-1}` (:math:`M` orthogonal and :math:`\Phi=I` for an orthogonal
rotation).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from flexpyctt import _efa

__all__ = [
    "ORTHOGONAL",
    "Rotated",
    "SecondOrder",
    "criterion",
    "random_orthogonal",
    "rotate",
    "second_order",
]

ORTHOGONAL: tuple[str, ...] = ("varimax", "quartimax")
"""The orthogonal criteria; the others (oblimin, geomin, promax) are oblique."""

Criterion = Callable[[np.ndarray], tuple[float, np.ndarray]]

_MAX_HALVINGS = 10
_NOISE = 1e-13


def _varimax(loadings: np.ndarray) -> tuple[float, np.ndarray]:
    r"""Varimax (Kaiser, 1958).

    .. math::
        Q(L)=-\tfrac14\sum_r\sum_i\bigl(l_{ir}^2-\bar{l^2_{\cdot r}}\bigr)^2,\qquad
        \frac{\partial Q}{\partial l_{ir}}=-l_{ir}\bigl(l_{ir}^2-\bar{l^2_{\cdot r}}\bigr),

    with :math:`\bar{l^2_{\cdot r}}` the mean of the squared loadings of factor :math:`r`.
    """
    squared = loadings**2
    centred = squared - squared.mean(axis=0)
    return -0.25 * float(np.sum(centred**2)), -loadings * centred


def _quartimax(loadings: np.ndarray) -> tuple[float, np.ndarray]:
    r"""Quartimax (Neuhaus & Wrigley, 1954).

    :math:`Q(L)=-\tfrac14\sum_{i,r}l_{ir}^4`, :math:`\partial Q/\partial l_{ir}=-l_{ir}^3`.
    """
    return -0.25 * float(np.sum(loadings**4)), -(loadings**3)


def _oblimin(loadings: np.ndarray, gamma: float) -> tuple[float, np.ndarray]:
    r"""Oblimin family (Jennrich, 1979; :math:`\gamma=0` is quartimin, Carroll, 1953).

    .. math::
        Q(L)=\tfrac14\sum_{r\ne s}\Bigl(\sum_i l_{ir}^2l_{is}^2
        -\frac{\gamma}{p}\sum_i l_{ir}^2\sum_i l_{is}^2\Bigr),\qquad
        \frac{\partial Q}{\partial L}=L\circ\bigl((I-\tfrac{\gamma}{p}\mathbf 1\mathbf 1^\top)
        L^{\circ2}N\bigr),

    with :math:`N=\mathbf 1\mathbf 1^\top-I` (:math:`k\times k`) and :math:`L^{\circ2}` the
    elementwise square.
    """
    squared = loadings**2
    squared_c = squared - gamma * squared.mean(axis=0) if gamma != 0.0 else squared
    other = squared_c.sum(axis=1, keepdims=True) - squared_c
    return 0.25 * float(np.sum(squared * other)), loadings * other


def _geomin(loadings: np.ndarray, epsilon: float) -> tuple[float, np.ndarray]:
    r"""Geomin (Yates, 1987; Browne, 2001).

    .. math::
        Q(L)=\sum_i\Bigl(\prod_r(l_{ir}^2+\epsilon)\Bigr)^{1/k},\qquad
        \frac{\partial Q}{\partial l_{ir}}=\frac{2}{k}\,\frac{l_{ir}}{l_{ir}^2+\epsilon}
        \Bigl(\prod_s(l_{is}^2+\epsilon)\Bigr)^{1/k}.
    """
    k = loadings.shape[1]
    shifted = loadings**2 + epsilon
    row = np.exp(np.sum(np.log(shifted), axis=1) / k)
    return float(np.sum(row)), (2.0 / k) * loadings / shifted * row[:, None]


def criterion(method: str, *, gamma: float = 0.0, epsilon: float = 0.01) -> Criterion:
    """Return the function ``L -> (Q(L), dQ/dL)`` of a rotation criterion."""
    if method == "varimax":
        return _varimax
    if method == "quartimax":
        return _quartimax
    if method == "oblimin":
        return lambda loadings: _oblimin(loadings, gamma)
    if method == "geomin":
        return lambda loadings: _geomin(loadings, epsilon)
    raise ValueError(method)  # pragma: no cover - the public function checks the name


@dataclass(frozen=True)
class Rotated:
    """Rotated solution: pattern ``loadings``, ``phi``, ``rotation`` (:math:`L=AM`), diagnostics."""

    loadings: np.ndarray
    phi: np.ndarray
    rotation: np.ndarray
    criterion: float
    converged: bool
    n_iter: int


def _pattern(unrotated: np.ndarray, transform: np.ndarray, oblique: bool) -> np.ndarray:
    if oblique:
        out: np.ndarray = np.linalg.solve(transform, unrotated.T).T  # A (T^T)^{-1}
        return out
    return np.asarray(unrotated @ transform)


def _gradient(
    unrotated: np.ndarray,
    transform: np.ndarray,
    loadings: np.ndarray,
    dq: np.ndarray,
    oblique: bool,
) -> np.ndarray:
    if oblique:
        out: np.ndarray = -np.linalg.solve(transform.T, dq.T @ loadings)  # -(L^T dQ T^{-1})^T
        return out
    return np.asarray(unrotated.T @ dq)


def _project(transform: np.ndarray, gradient: np.ndarray, oblique: bool) -> np.ndarray:
    if oblique:
        out: np.ndarray = gradient - transform * np.sum(transform * gradient, axis=0)
        return out
    inner = transform.T @ gradient
    return np.asarray(gradient - transform @ ((inner + inner.T) / 2.0))


def _retract(point: np.ndarray, oblique: bool) -> np.ndarray:
    if oblique:
        out: np.ndarray = point / np.sqrt(np.sum(point**2, axis=0))
        return out
    u, _, vt = np.linalg.svd(point)
    return u @ vt


def gradient_projection(
    unrotated: np.ndarray,
    start: np.ndarray,
    function: Criterion,
    *,
    oblique: bool,
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, float, bool, int]:
    r"""Minimize :math:`Q` over rotations by gradient projection.

    Orthogonal: :math:`L=AT`, :math:`T^\top T=I`, :math:`G=A^\top\,\partial Q/\partial L`,
    projected gradient :math:`G_p=G-T\,\mathrm{sym}(T^\top G)`, and the step
    :math:`T-\alpha G_p` is mapped back by its polar factor (:math:`UV^\top` of the singular
    value decomposition). Oblique: :math:`L=A(T^\top)^{-1}` with unit-length columns of
    :math:`T` (:math:`\Phi=T^\top T`),
    :math:`G=-(L^\top\,\partial Q/\partial L\,T^{-1})^\top`,
    :math:`G_p=G-T\operatorname{diag}(T^\top G)`, and the step is mapped back by scaling the
    columns to unit length (Jennrich, 2001, 2002; Bernaards & Jennrich, 2005).

    The step :math:`\alpha` is doubled at the start of an iteration and halved (at most ten
    times) until :math:`Q` falls by at least :math:`\tfrac12\alpha\lVert G_p\rVert^2`. When that
    predicted fall is below the rounding error of :math:`Q` (:math:`10^{-13}\max(1,|Q|)`), the
    values of :math:`Q` can no longer tell a good step from a bad one, and a step is accepted
    if it reduces :math:`\lVert G_p\rVert` instead; this lets the iteration reach a small
    ``tol`` (the iteration stops without convergence if no step does). Converged when
    :math:`\lVert G_p\rVert_F<` ``tol``.

    Returns
    -------
    tuple
        :math:`T`, the criterion value, whether it converged and the number of iterations.
    """
    transform = start
    loadings = _pattern(unrotated, transform, oblique)
    value, dq = function(loadings)
    projected = _project(transform, _gradient(unrotated, transform, loadings, dq, oblique), oblique)
    norm = float(np.linalg.norm(projected))
    alpha = 1.0
    for n_iter in range(max_iter + 1):
        if norm < tol:
            return transform, value, True, n_iter
        if n_iter == max_iter:
            break
        alpha *= 2.0
        accepted = False
        for _ in range(_MAX_HALVINGS + 1):
            trial = _retract(transform - alpha * projected, oblique)
            trial_loadings = _pattern(unrotated, trial, oblique)
            trial_value, trial_dq = function(trial_loadings)
            trial_projected = _project(
                trial, _gradient(unrotated, trial, trial_loadings, trial_dq, oblique), oblique
            )
            trial_norm = float(np.linalg.norm(trial_projected))
            fall = 0.5 * norm**2 * alpha
            if fall < _NOISE * max(1.0, abs(value)):
                accepted = trial_norm < norm
            else:
                accepted = trial_value < value - fall
            if accepted:
                break
            alpha /= 2.0
        if not accepted and fall < _NOISE * max(1.0, abs(value)):
            return transform, value, False, n_iter + 1
        transform, value, projected, norm = trial, trial_value, trial_projected, trial_norm
    return transform, value, False, max_iter


def random_orthogonal(rng: np.random.Generator, k: int) -> np.ndarray:
    """Draw a random orthogonal matrix (the Q factor of a standard normal matrix)."""
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    out: np.ndarray = q * np.where(np.diag(r) < 0, -1.0, 1.0)
    return out


def _promax_step(varimax_loadings: np.ndarray, power: float) -> np.ndarray:
    r"""Return the promax transformation :math:`U` of varimax loadings :math:`V`.

    The target is :math:`P=V\circ|V|^{m-1}`, :math:`U=(V^\top V)^{-1}V^\top P` (least squares),
    and the columns of :math:`U` are scaled by :math:`\sqrt{\operatorname{diag}((U^\top
    U)^{-1})}` so that the factors have unit variance (Hendrickson & White, 1964).
    """
    target = varimax_loadings * np.abs(varimax_loadings) ** (power - 1.0)
    u, *_ = np.linalg.lstsq(varimax_loadings, target, rcond=None)
    scale = np.sqrt(np.diag(np.linalg.inv(u.T @ u)))
    out: np.ndarray = u * scale
    return out


def _arrange(loadings: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reflect factors to non-negative column sums; order by decreasing sum of squares."""
    signs = np.where(loadings.sum(axis=0) < 0, -1.0, 1.0)
    loadings = loadings * signs
    rotation = rotation * signs
    order = np.argsort(-np.sum(loadings**2, axis=0), kind="stable")
    return loadings[:, order], rotation[:, order]


def rotate(
    unrotated: np.ndarray,
    method: str,
    *,
    normalize: bool,
    gamma: float,
    epsilon: float,
    power: float,
    starts: list[np.ndarray],
    tol: float,
    max_iter: int,
) -> Rotated:
    r"""Rotate ``unrotated`` from each orthogonal start and keep the smallest criterion.

    With ``normalize`` the rows are divided by :math:`\sqrt{h_i^2}` before the rotation and
    multiplied back afterwards (Kaiser, 1958), which is the same as applying the rotation matrix
    found for the normalized rows to ``unrotated``. Promax is varimax from each start followed
    by :func:`_promax_step`, both on the normalized rows if ``normalize``; its criterion value
    and convergence are those of the varimax step.
    The factors are then reflected and ordered (:func:`_arrange`).
    """
    weights = np.sqrt(np.sum(unrotated**2, axis=1)) if normalize else None
    scaled = unrotated / weights[:, None] if weights is not None else unrotated
    oblique = method in ("oblimin", "geomin")
    function = criterion("varimax" if method == "promax" else method, gamma=gamma, epsilon=epsilon)
    best: tuple[np.ndarray, float, bool, int] | None = None
    for start in starts:
        found = gradient_projection(
            scaled, start, function, oblique=oblique, tol=tol, max_iter=max_iter
        )
        if best is None or found[1] < best[1]:
            best = found
    assert best is not None
    transform, value, converged, n_iter = best
    rotation = np.linalg.inv(transform).T if oblique else transform
    if method == "promax":
        rotation = rotation @ _promax_step(scaled @ rotation, power)
    loadings = unrotated @ rotation
    loadings, rotation = _arrange(loadings, rotation)
    if oblique or method == "promax":
        phi = np.linalg.inv(rotation.T @ rotation)
        phi = (phi + phi.T) / 2.0
        np.fill_diagonal(phi, 1.0)
    else:
        phi = np.eye(unrotated.shape[1])
    return Rotated(
        loadings=loadings,
        phi=phi,
        rotation=rotation,
        criterion=value,
        converged=converged,
        n_iter=n_iter,
    )


@dataclass(frozen=True)
class SecondOrder:
    """Second-order loadings ``gamma`` of the group factors and whether a bound was reached."""

    gamma: np.ndarray
    heywood: bool
    converged: bool


def second_order(pattern: np.ndarray, phi: np.ndarray) -> SecondOrder:
    r"""Fit one general factor to the factor correlations :math:`\Phi` of the pattern :math:`F`.

    One factor: :math:`\gamma=(1)`. Two factors: the loadings are not identified and are set
    equal in absolute value, :math:`\gamma_1=\sqrt{|\phi_{12}|}`,
    :math:`\gamma_2=\operatorname{sign}(\phi_{12})\sqrt{|\phi_{12}|}` (psych's
    ``option = "equal"``). Three or more: the one-factor ULS (minres) solution of
    :math:`\Phi` (:func:`flexpyctt._efa.fit_factors`, with its bound
    :math:`1-\gamma_r^2\ge0.005` on the uniquenesses). The sign of :math:`\gamma` is chosen so
    that the general loadings :math:`F\gamma` sum to a non-negative number (if that sum is 0,
    so that :math:`\gamma` does).
    """
    k = phi.shape[0]
    heywood = False
    converged = True
    if k == 1:
        gamma = np.ones(1)
    elif k == 2:
        value = float(np.sqrt(abs(phi[0, 1])))
        gamma = np.array([value, -value if phi[0, 1] < 0 else value])
    else:
        solution = _efa.fit_factors(phi, 1, "uls")
        gamma = solution.loadings[:, 0]
        heywood = bool(np.any(solution.uniquenesses <= _efa.UNIQUENESS_FLOOR * (1 + 1e-9)))
        converged = solution.converged or _efa.is_stationary(solution, phi, "uls")
    total = float(np.sum(pattern @ gamma))
    if total < 0 or (total == 0 and gamma.sum() < 0):
        gamma = -gamma
    return SecondOrder(gamma=gamma, heywood=heywood, converged=converged)
