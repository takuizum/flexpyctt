"""Kernels for observed-score DIF (DESIGN.md §8).

Every function here works on plain NumPy arrays for one studied item: ``x`` (the item scores),
``member`` (0 = reference, 1..G-1 = focal groups) and ``score`` (the matching variable, one value
per respondent; every distinct value is a stratum). The public layer (:mod:`flexpyctt.dif`)
builds the matching scores, runs purification and assembles the tables.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2 as chi2_dist

__all__ = [
    "adjust_p",
    "generalized_mh_item",
    "liu_agresti_item",
    "logistic_fit",
    "mantel_haenszel_item",
    "mantel_item",
    "ordinal_logistic_fit",
    "sibtest_item",
    "smd_item",
    "standardization_item",
]


def adjust_p(p: np.ndarray, method: str) -> np.ndarray:
    """Holm (1979) or Benjamini–Hochberg (1995) adjusted p-values; NaN entries are left out.

    Identical to R's ``p.adjust(method = "holm" / "BH")`` on the finite entries.
    """
    p = np.asarray(p, dtype=np.float64)
    if method == "none":
        return p.copy()
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = ok.size
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    ranks = np.arange(1, m + 1)
    if method == "holm":
        adj = np.maximum.accumulate((m - ranks + 1) * p[order])
    else:  # "BH"
        adj = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    out[order] = np.minimum(adj, 1.0)
    return out


def _strata(score: np.ndarray) -> tuple[np.ndarray, int]:
    _, inverse = np.unique(score, return_inverse=True)
    inverse = np.asarray(inverse, dtype=np.int64).ravel()
    return inverse, int(inverse.max()) + 1 if inverse.size else 0


def mantel_haenszel_item(
    x: np.ndarray, member: np.ndarray, score: np.ndarray, *, continuity_correction: bool
) -> dict[str, float]:
    r"""Mantel–Haenszel statistic, common odds ratio and the variance of its log for one item.

    With, in stratum :math:`k`, :math:`A_k, B_k` the correct / incorrect reference counts,
    :math:`C_k, D_k` the focal ones, :math:`n_{Rk}, n_{Fk}` the group sizes, :math:`m_{1k},
    m_{0k}` the numbers correct / incorrect and :math:`T_k` the stratum size (strata with
    :math:`T_k>1` only; Mantel & Haenszel, 1959; Holland & Thayer, 1988):

    .. math::
        \chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-c\big)^2}{\sum_k\operatorname{Var}(A_k)},
        \quad E(A_k)=\frac{n_{Rk}m_{1k}}{T_k},\quad
        \operatorname{Var}(A_k)=\frac{n_{Rk}n_{Fk}m_{1k}m_{0k}}{T_k^2(T_k-1)},

    :math:`c=1/2` with the continuity correction (always, as Holland & Thayer, 1988, and difR;
    ``stats::mantelhaen.test`` drops it when the difference is below 1/2), else 0;
    :math:`\hat\alpha_{MH}=\sum_kA_kD_k/T_k\big/\sum_kB_kC_k/T_k` and the Phillips & Holland
    (1987) variance

    .. math::
        \widehat{\operatorname{Var}}(\ln\hat\alpha_{MH})=\frac{\sum_k(A_kD_k+\hat\alpha_{MH}B_kC_k)
        (A_k+D_k+\hat\alpha_{MH}(B_k+C_k))/T_k^2}{2\left(\sum_kA_kD_k/T_k\right)^2}.
    """
    inverse, n_strata = _strata(score)
    ref = member == 0
    correct = x == 1

    def count(mask: np.ndarray) -> np.ndarray:
        return np.bincount(inverse, weights=mask.astype(np.float64), minlength=n_strata)

    a = count(ref & correct)
    b = count(ref & ~correct)
    c = count(~ref & correct)
    d = count(~ref & ~correct)
    total = a + b + c + d
    keep = total > 1
    a, b, c, d, total = a[keep], b[keep], c[keep], d[keep], total[keep]
    n_ref = a + b
    n_foc = c + d
    m1 = a + c
    m0 = b + d
    expected = n_ref * m1 / total
    variance = n_ref * n_foc * m1 * m0 / (total**2 * (total - 1.0))
    diff = float(np.sum(a - expected))
    var_sum = float(np.sum(variance))
    yates = 0.5 if continuity_correction else 0.0
    stat = (abs(diff) - yates) ** 2 / var_sum if var_sum > 0 else np.nan
    ad = float(np.sum(a * d / total))
    bc = float(np.sum(b * c / total))
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = ad / bc if bc > 0 else (np.inf if ad > 0 else np.nan)
        if np.isfinite(alpha) and alpha > 0:
            var_log = float(
                np.sum((a * d + alpha * b * c) * (a + d + alpha * (b + c)) / total**2)
                / (2.0 * ad**2)
            )
        else:
            var_log = np.nan
    return {"chi2": float(stat), "odds_ratio": float(alpha), "var_log_odds_ratio": var_log}


def mantel_item(x: np.ndarray, member: np.ndarray, score: np.ndarray) -> float:
    r"""Mantel's (1963) statistic for an ordered item and two groups.

    With :math:`F_k=\sum_{i\in F,k}x_i` the sum of the focal scores in stratum :math:`k`,

    .. math::
        \chi^2_{M}=\frac{\big(\sum_kF_k-\sum_kE(F_k)\big)^2}{\sum_k\operatorname{Var}(F_k)},\quad
        E(F_k)=n_{Fk}\bar x_k,\quad
        \operatorname{Var}(F_k)=\frac{n_{Fk}n_{Rk}}{T_k^2(T_k-1)}
        \Big(T_k\sum_{i\in k}x_i^2-\big(\sum_{i\in k}x_i\big)^2\Big),

    over strata with both groups present (other strata add nothing); :math:`df=1`. For 0 / 1
    items it equals :math:`\chi^2_{MH}` without continuity correction.
    """
    inverse, n_strata = _strata(score)
    foc = (member == 1).astype(np.float64)
    n_foc = np.bincount(inverse, weights=foc, minlength=n_strata)
    total = np.bincount(inverse, minlength=n_strata).astype(np.float64)
    n_ref = total - n_foc
    sum_x = np.bincount(inverse, weights=x, minlength=n_strata)
    sum_x2 = np.bincount(inverse, weights=x * x, minlength=n_strata)
    sum_foc = np.bincount(inverse, weights=x * foc, minlength=n_strata)
    keep = (n_foc > 0) & (n_ref > 0) & (total > 1)
    t = total[keep]
    diff = float(np.sum(sum_foc[keep] - n_foc[keep] * sum_x[keep] / t))
    var = float(
        np.sum(
            n_foc[keep] * n_ref[keep] / (t**2 * (t - 1.0)) * (t * sum_x2[keep] - sum_x[keep] ** 2)
        )
    )
    return diff**2 / var if var > 0 else np.nan


def liu_agresti_item(x: np.ndarray, member: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    r"""Liu–Agresti (1996) cumulative common odds ratio and the standard error of its log.

    With the categories :math:`y_1<\dots<y_L` of the item and, in stratum :math:`k` and for
    :math:`j<L`, :math:`a_{jk}` / :math:`c_{jk}` the reference / focal counts with
    :math:`x\le y_j`, :math:`b_{jk}=n_{Rk}-a_{jk}`, :math:`d_{jk}=n_{Fk}-c_{jk}` (Liu & Agresti's
    eq. 2 with the focal group as their row 1, so :math:`X^*_{1jk}=c_{jk}`, :math:`X^*_{2jk}=
    a_{jk}`, :math:`n_{1k}=n_{Fk}`, :math:`n_{2k}=n_{Rk}`):

    .. math::
        \hat\psi=\frac{\sum_k\sum_jb_{jk}c_{jk}/T_k}{\sum_k\sum_ja_{jk}d_{jk}/T_k},

    oriented so that it reduces to :math:`\hat\alpha_{MH}` for 0 / 1 items (values above 1
    favour the reference group; difR's ``liu_agresti_ccor`` reports :math:`1/\hat\psi`). The
    variance of :math:`\ln\hat\psi` is Liu & Agresti's (1996) eq. 3, which generalizes Robins,
    Breslow & Greenland (1986) and is consistent both with a fixed number of large strata and
    with many sparse strata:

    .. math::
        \widehat{\operatorname{Var}}(\ln\hat\psi)=
        \frac{\sum_k\hat\xi_k}{\big(\sum_k\sum_jb_{jk}c_{jk}/T_k\big)^2},\quad
        \hat\xi_k=\sum_j\hat\phi_{jjk}+2\sum_{j<s}\hat\phi_{jsk},

    .. math::
        \hat\phi_{jsk}=\frac{n_{Fk}n_{Rk}}{T_k^2}\Big\{
        \frac{\hat\psi\,d_{sk}a_{jk}}{n_{Fk}}\Big[1+(\hat\psi-1)\frac{a_{sk}}{n_{Rk}}\Big]
        +\frac{c_{jk}b_{sk}}{n_{Rk}}\Big[\hat\psi-(\hat\psi-1)\frac{c_{sk}}{n_{Fk}}\Big]\Big\}
        \quad(j\le s).

    (Liu & Agresti's denominator :math:`\hat\theta^2(\sum S)^2` equals the one above.) For
    0 / 1 items it is a different dually consistent estimator from the Robins–Breslow–Greenland
    (= Phillips–Holland) variance of :func:`mantel_haenszel_item`; the two agree closely except in
    very small samples. Strata without both groups add nothing and are dropped.
    """
    cats = np.unique(x)
    n_cat = cats.size
    if n_cat < 2:
        return np.nan, np.nan
    inverse, n_strata = _strata(score)
    cat_index = np.searchsorted(cats, x)
    foc = member == 1
    ref_counts = np.zeros((n_strata, n_cat))
    foc_counts = np.zeros((n_strata, n_cat))
    np.add.at(ref_counts, (inverse[~foc], cat_index[~foc]), 1.0)
    np.add.at(foc_counts, (inverse[foc], cat_index[foc]), 1.0)
    n_ref = ref_counts.sum(axis=1)
    n_foc = foc_counts.sum(axis=1)
    keep = (n_ref > 0) & (n_foc > 0)
    ref_counts, foc_counts = ref_counts[keep], foc_counts[keep]
    n_ref, n_foc = n_ref[keep][:, None], n_foc[keep][:, None]
    total = n_ref + n_foc
    a = np.cumsum(ref_counts, axis=1)[:, :-1]
    c = np.cumsum(foc_counts, axis=1)[:, :-1]
    b = n_ref - a
    d = n_foc - c
    s_sum = float(np.sum(b * c / total))
    r_sum = float(np.sum(a * d / total))
    if s_sum <= 0 or r_sum <= 0:
        return (s_sum / r_sum if r_sum > 0 else np.nan), np.nan
    psi = s_sum / r_sum
    # phi[k, j, s]: the j index enters through a_j, c_j and the s index through a_s .. d_s.
    first = (psi * a / n_foc)[:, :, None] * (d * (1.0 + (psi - 1.0) * a / n_ref))[:, None, :]
    second = (c / n_ref)[:, :, None] * (b * (psi - (psi - 1.0) * c / n_foc))[:, None, :]
    phi = (n_foc * n_ref / total**2)[:, :, None] * (first + second)
    # xi_k = sum_j phi_jj + 2 sum_{j<s} phi_js: weight 1 on the diagonal, 2 above it.
    weight = np.triu(np.full((n_cat - 1, n_cat - 1), 2.0), k=1) + np.eye(n_cat - 1)
    var = float(np.sum(phi * weight))
    if not var > 0:
        return psi, np.nan
    return psi, float(np.sqrt(var) / s_sum)


def generalized_mh_item(
    x: np.ndarray, member: np.ndarray, score: np.ndarray, n_groups: int
) -> tuple[float, int]:
    r"""Generalized Mantel–Haenszel statistic for a groups x categories table in each stratum.

    With :math:`\mathbf n_k` the counts of the focal groups (rows :math:`2..G`) and the
    categories :math:`1..C-1` in stratum :math:`k` (strata with :math:`T_k>1`), row and column
    proportions :math:`\mathbf p_k, \mathbf q_k` (Landis, Heyman & Koch, 1978; Somes, 1986):

    .. math::
        \mathbf m_k=T_k\,(\mathbf p_k\otimes\mathbf q_k),\quad
        \mathbf V_k=\frac{T_k^2}{T_k-1}\big(D_{\mathbf p_k}-\mathbf p_k\mathbf p_k^\top\big)
        \otimes\big(D_{\mathbf q_k}-\mathbf q_k\mathbf q_k^\top\big),

    :math:`Q=\big(\sum_k\mathbf n_k-\mathbf m_k\big)^\top\big(\sum_k\mathbf V_k\big)^{-1}
    \big(\sum_k\mathbf n_k-\mathbf m_k\big)` with :math:`df=(G-1)(C-1)` (the rank of
    :math:`\sum_k\mathbf V_k`; a generalized inverse is used when it is singular). Returns
    ``(Q, df)``.
    """
    cats = np.unique(x)
    n_cat = cats.size
    if n_cat < 2:
        return np.nan, 0
    inverse, n_strata = _strata(score)
    cat_index = np.searchsorted(cats, x)
    counts = np.zeros((n_strata, n_groups, n_cat))
    np.add.at(counts, (inverse, member, cat_index), 1.0)
    total = counts.sum(axis=(1, 2))
    counts = counts[total > 1]
    total = total[total > 1]
    dim = (n_groups - 1) * (n_cat - 1)
    observed = np.zeros(dim)
    expected = np.zeros(dim)
    cov = np.zeros((dim, dim))
    for table, t in zip(counts, total, strict=True):
        p = table.sum(axis=1) / t
        q = table.sum(axis=0) / t
        observed += table[1:, :-1].ravel()
        expected += t * np.outer(p[1:], q[:-1]).ravel()
        row = (np.diag(p) - np.outer(p, p))[1:, 1:]
        col = (np.diag(q) - np.outer(q, q))[:-1, :-1]
        cov += t**2 / (t - 1.0) * np.kron(row, col)
    diff = observed - expected
    rank = int(np.linalg.matrix_rank(cov, hermitian=True))
    if rank == 0:
        return np.nan, 0
    if rank == dim:
        stat = float(diff @ np.linalg.solve(cov, diff))
    else:
        stat = float(diff @ np.linalg.pinv(cov, hermitian=True) @ diff)
    return stat, rank


def logistic_fit(
    y: np.ndarray, design: np.ndarray, *, max_iter: int = 100, tol: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    r"""Maximum-likelihood logistic regression by Newton–Raphson (= IRLS for the canonical link).

    :math:`\beta\leftarrow\beta+(X^\top WX)^{-1}X^\top(y-p)`, :math:`W=\operatorname{diag}
    (p(1-p))`, from :math:`\beta=0` until the step is below ``tol`` (max-norm, relative to
    :math:`1+\lvert\beta\rvert`). Returns the coefficients, their covariance
    :math:`(X^\top WX)^{-1}`, the deviance :math:`-2\sum[y\eta-\ln(1+e^\eta)]` and whether the
    iteration converged (it does not under complete or quasi-complete separation, where the
    information matrix becomes singular; a pseudo-inverse is then returned).
    """
    beta = np.zeros(design.shape[1])
    converged = False
    for _ in range(max_iter):
        eta = design @ beta
        prob = expit(eta)
        weight = prob * (1.0 - prob)
        hessian = design.T @ (design * weight[:, None])
        try:
            step = np.linalg.solve(hessian, design.T @ (y - prob))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        beta = beta + step
        if np.max(np.abs(step) / (1.0 + np.abs(beta))) < tol:
            converged = True
            break
    eta = design @ beta
    prob = expit(eta)
    weight = prob * (1.0 - prob)
    information = design.T @ (design * weight[:, None])
    try:
        cov = np.linalg.inv(information)
    except np.linalg.LinAlgError:
        converged = False
        cov = np.linalg.pinv(information, hermitian=True)
    deviance = float(-2.0 * np.sum(y * eta - np.logaddexp(0.0, eta)))
    return beta, cov, deviance, converged


def _ordinal_derivatives(
    theta: np.ndarray, category: np.ndarray, design: np.ndarray, n_thresholds: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood, gradient and Hessian of the cumulative-logit model at ``theta``.

    The log-likelihood is ``-inf`` (with an empty gradient and Hessian) when a category
    probability is not positive, that is, when the thresholds are out of order.
    """
    alpha = theta[:n_thresholds]
    linear = design @ theta[n_thresholds:]
    # Category c lies between eta_c (above; +inf for c = 0) and eta_{c+1} (below; -inf for the
    # last category).
    above = np.concatenate([[np.inf], alpha])[category] + linear
    below = np.concatenate([alpha, [-np.inf]])[category] + linear
    cdf_above = expit(above)
    cdf_below = expit(below)
    # F(u) - F(l) = F(u) (1 - F(l)) (1 - e^{l-u}): no cancellation in the tails.
    prob = cdf_above * expit(-below) * -np.expm1(below - above)
    if not np.all(prob > 0.0):
        return -np.inf, np.zeros(0), np.zeros((0, 0))
    loglik = float(np.sum(np.log(prob)))
    pdf_above = cdf_above * (1.0 - cdf_above)
    pdf_below = cdf_below * (1.0 - cdf_below)
    g_above = pdf_above / prob
    g_below = -pdf_below / prob
    h_aa = pdf_above * (1.0 - 2.0 * cdf_above) / prob - g_above**2
    h_bb = -pdf_below * (1.0 - 2.0 * cdf_below) / prob - g_below**2
    h_ab = -g_above * g_below
    has_above = category >= 1
    has_below = category < n_thresholds
    both = has_above & has_below
    k_above = category[has_above] - 1
    k_below = category[has_below]
    n_par = theta.size
    gradient = np.empty(n_par)
    gradient[:n_thresholds] = np.bincount(
        k_above, weights=g_above[has_above], minlength=n_thresholds
    ) + np.bincount(k_below, weights=g_below[has_below], minlength=n_thresholds)
    gradient[n_thresholds:] = design.T @ (g_above + g_below)
    hessian = np.zeros((n_par, n_par))
    diagonal = np.bincount(k_above, weights=h_aa[has_above], minlength=n_thresholds) + np.bincount(
        k_below, weights=h_bb[has_below], minlength=n_thresholds
    )
    hessian[np.arange(n_thresholds), np.arange(n_thresholds)] = diagonal
    if n_thresholds > 1:
        off = np.bincount(category[both] - 1, weights=h_ab[both], minlength=n_thresholds - 1)
        lower = np.arange(n_thresholds - 1)
        hessian[lower, lower + 1] = off
        hessian[lower + 1, lower] = off
    cross = np.zeros((n_thresholds, design.shape[1]))
    np.add.at(cross, k_above, ((h_aa + h_ab)[:, None] * design)[has_above])
    np.add.at(cross, k_below, ((h_bb + h_ab)[:, None] * design)[has_below])
    hessian[:n_thresholds, n_thresholds:] = cross
    hessian[n_thresholds:, :n_thresholds] = cross.T
    hessian[n_thresholds:, n_thresholds:] = design.T @ (
        design * (h_aa + 2.0 * h_ab + h_bb)[:, None]
    )
    return loglik, gradient, hessian


def ordinal_logistic_fit(
    category: np.ndarray,
    design: np.ndarray,
    n_categories: int,
    *,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    r"""Maximum-likelihood fit of the proportional-odds (cumulative logit) model.

    For categories :math:`0,\dots,m-1` (``category``; every one observed) and covariates
    :math:`\mathbf x` (``design``, without a constant column; McCullagh, 1980),

    .. math::
        \operatorname{logit}P(Y\ge k\mid\mathbf x)=\alpha_k+\mathbf x^\top\boldsymbol\beta,
        \qquad k=1,\dots,m-1,\qquad \alpha_1>\dots>\alpha_{m-1},

    so that with :math:`\eta_k=\alpha_k+\mathbf x^\top\boldsymbol\beta`, :math:`\eta_0=+\infty`,
    :math:`\eta_m=-\infty` and :math:`F` the logistic distribution function the log-likelihood
    is :math:`\ell=\sum_i\ln[F(\eta_{y_i})-F(\eta_{y_i+1})]`. It is maximized by Newton–Raphson
    with the analytic gradient and Hessian, from :math:`\boldsymbol\beta=0` and the logits of
    the observed cumulative proportions, halving a step that lowers :math:`\ell` or puts the
    thresholds out of order, until the step is below ``tol`` (max-norm, relative to
    :math:`1+\lvert\theta\rvert`). For :math:`m=2` the model is the logistic regression of
    :func:`logistic_fit` with intercept :math:`\alpha_1`.

    Returns the parameters :math:`(\alpha_1,\dots,\alpha_{m-1},\boldsymbol\beta)`, their
    covariance (the inverse of the observed information :math:`-\partial^2\ell/\partial\theta
    \partial\theta^\top`), the deviance :math:`-2\ell` and whether the iteration converged (it
    does not under separation or with collinear covariates; a pseudo-inverse is returned when
    the information matrix is singular).
    """
    n_obs = category.shape[0]
    n_thresholds = n_categories - 1
    counts = np.bincount(category, minlength=n_categories)
    at_or_above = np.cumsum(counts[::-1])[::-1][1:] / n_obs
    theta = np.concatenate([logit(at_or_above), np.zeros(design.shape[1])])
    loglik, gradient, hessian = _ordinal_derivatives(theta, category, design, n_thresholds)
    converged = False
    for _ in range(max_iter):
        try:
            step = np.linalg.solve(-hessian, gradient)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        accepted = False
        for _ in range(40):
            candidate = theta + step
            new = _ordinal_derivatives(candidate, category, design, n_thresholds)
            if new[0] >= loglik - 1e-9 * (1.0 + abs(loglik)):
                accepted = True
                break
            step = step / 2.0
        if not accepted:
            break
        theta = candidate
        loglik, gradient, hessian = new
        if np.max(np.abs(step) / (1.0 + np.abs(theta))) < tol:
            converged = True
            break
    try:
        cov = np.linalg.inv(-hessian)
    except np.linalg.LinAlgError:
        converged = False
        cov = np.linalg.pinv(-hessian, hermitian=True)
    return theta, cov, -2.0 * loglik, converged


def standardization_item(
    x: np.ndarray, member: np.ndarray, score: np.ndarray, *, weights: str
) -> dict[str, float]:
    r"""Standardized difference in proportions correct for one item (Dorans & Kulick, 1986).

    Over the strata :math:`s` where both groups occur, with :math:`P_{Fs}, P_{Rs}` the
    proportions correct and :math:`N_{Fs}, N_{Rs}` the group sizes,

    .. math::
        \mathrm{STD\ P\text{-}DIF}=\frac{\sum_sK_s(P_{Fs}-P_{Rs})}{\sum_sK_s},\qquad
        P_F=\frac{\sum_sN_{Fs}P_{Fs}}{\sum_sN_{Fs}},\qquad
        P_R^{*}=\frac{\sum_sN_{Fs}P_{Rs}}{\sum_sN_{Fs}},

    with :math:`K_s=N_{Fs}` (``"focal"``), :math:`N_{Rs}` (``"reference"``) or their sum
    (``"total"``). All NaN when no stratum has both groups.
    """
    strata, n_strata = _strata(score)
    focal = member == 1
    n_focal = np.bincount(strata[focal], minlength=n_strata).astype(np.float64)
    n_reference = np.bincount(strata[~focal], minlength=n_strata).astype(np.float64)
    both = (n_focal > 0) & (n_reference > 0)
    if not both.any():
        return {"std_p_dif": np.nan, "p_focal": np.nan, "p_reference": np.nan}
    right_focal = np.bincount(strata[focal], weights=x[focal], minlength=n_strata)
    right_reference = np.bincount(strata[~focal], weights=x[~focal], minlength=n_strata)
    n_f, n_r = n_focal[both], n_reference[both]
    p_fs, p_rs = right_focal[both] / n_f, right_reference[both] / n_r
    k = {"focal": n_f, "reference": n_r, "total": n_f + n_r}[weights]
    return {
        "std_p_dif": float((k * (p_fs - p_rs)).sum() / k.sum()),
        "p_focal": float((n_f * p_fs).sum() / n_f.sum()),
        "p_reference": float((n_f * p_rs).sum() / n_f.sum()),
    }


def smd_item(x: np.ndarray, member: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    r"""Standardized mean difference of an ordered item and its variance.

    With :math:`\bar x_{Fk}, \bar x_{Rk}` the mean item scores of the focal and reference
    respondents in stratum :math:`k` and :math:`w_k=n_{Fk}/\sum_kn_{Fk}` over the strata where
    both groups occur (Dorans & Schmitt, 1991),

    .. math::
        \mathrm{SMD}=\sum_kw_k\,(\bar x_{Fk}-\bar x_{Rk}),\qquad
        \operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2\Bigl(\frac1{n_{Fk}}+\frac1{n_{Rk}}\Bigr)^2
        \operatorname{Var}(F_k),

    where :math:`\operatorname{Var}(F_k)` is the hypergeometric variance of the focal score sum
    of :func:`mantel_item` (Zwick & Thayer, 1996): given the stratum's scores,
    :math:`\bar x_{Fk}-\bar x_{Rk}=F_k(1/n_{Fk}+1/n_{Rk})-\sum_{i\in k}x_i/n_{Rk}`. Both are
    NaN when no stratum has both groups.
    """
    inverse, n_strata = _strata(score)
    foc = (member == 1).astype(np.float64)
    n_foc = np.bincount(inverse, weights=foc, minlength=n_strata)
    total = np.bincount(inverse, minlength=n_strata).astype(np.float64)
    n_ref = total - n_foc
    keep = (n_foc > 0) & (n_ref > 0)
    if not keep.any():
        return float("nan"), float("nan")
    sum_x = np.bincount(inverse, weights=x, minlength=n_strata)[keep]
    sum_x2 = np.bincount(inverse, weights=x * x, minlength=n_strata)[keep]
    sum_foc = np.bincount(inverse, weights=x * foc, minlength=n_strata)[keep]
    n_f, n_r, t = n_foc[keep], n_ref[keep], total[keep]
    weight = n_f / n_f.sum()
    smd = float(np.sum(weight * (sum_foc / n_f - (sum_x - sum_foc) / n_r)))
    var_focal_sum = n_f * n_r / (t**2 * (t - 1.0)) * (t * sum_x2 - sum_x**2)
    variance = float(np.sum(weight**2 * (1.0 / n_f + 1.0 / n_r) ** 2 * var_focal_sum))
    return smd, variance


def _coefficient_alpha(values: np.ndarray) -> float:
    cov = np.atleast_2d(np.cov(values, rowvar=False))
    k = cov.shape[0]
    total = float(cov.sum())
    if k < 2 or total <= 0.0:
        return float("nan")
    return float(k / (k - 1) * (1.0 - np.trace(cov) / total))


def sibtest_item(
    y: np.ndarray,
    member: np.ndarray,
    matching: np.ndarray,
    *,
    min_count: int,
    weights: str,
    regression_correction: bool,
) -> dict[str, float]:
    r"""SIBTEST :math:`\hat\beta` and its standard error for one item (Shealy & Stout, 1993).

    ``matching`` is the respondents x items array of the matching subtest (the studied item
    left out); its row sum :math:`X` forms the strata. With :math:`\bar Y_{gk}`, :math:`s^2_{gk}`
    and :math:`N_{gk}` the mean, variance and count of the studied score in group :math:`g`
    at :math:`X=k`,

    .. math::
        \hat\beta=\sum_k\hat p_k\,(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk}),\qquad
        \hat\sigma(\hat\beta)=\Bigl[\sum_k\hat p_k^2\Bigl(\frac{s^2_{Rk}}{N_{Rk}}
        +\frac{s^2_{Fk}}{N_{Fk}}\Bigr)\Bigr]^{1/2},

    over the valid strata, with the regression correction

    .. math::
        \bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}\,(\hat V_k-\hat V_{gk}),\quad
        \hat V_{gk}=\frac{\bar X_g+\hat\rho_g\,(k-\bar X_g)}{n},\quad
        \hat V_k=\tfrac12(\hat V_{Rk}+\hat V_{Fk}),\quad
        \hat M_{gk}=\frac{\bar Y_{g,k^+}-\bar Y_{g,k^-}}{\hat V_{g,k^+}-\hat V_{g,k^-}},

    :math:`n` the number of matching items, :math:`\hat\rho_g` coefficient alpha of the matching
    subtest in group :math:`g` and :math:`k^-, k^+` the observed scores next to :math:`k`.
    """
    nan = {"beta": np.nan, "se": np.nan, "n_strata": 0.0}
    total = matching.sum(axis=1)
    scores, strata = np.unique(total, return_inverse=True)
    strata = np.asarray(strata, dtype=np.int64).ravel()
    n_strata = scores.size
    if n_strata < 3:
        return nan
    focal = member == 1
    mean = np.full((2, n_strata), np.nan)
    variance = np.full((2, n_strata), np.nan)
    count = np.zeros((2, n_strata))
    true_score = np.zeros((2, n_strata))
    n_items = matching.shape[1]
    for g, rows in enumerate((~focal, focal)):
        count[g] = np.bincount(strata[rows], minlength=n_strata)
        sums = np.bincount(strata[rows], weights=y[rows], minlength=n_strata)
        squares = np.bincount(strata[rows], weights=y[rows] ** 2, minlength=n_strata)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean[g] = sums / count[g]
            variance[g] = np.where(
                count[g] > 1, (squares - count[g] * mean[g] ** 2) / (count[g] - 1), np.nan
            )
        variance[g] = np.where(variance[g] < 1e-14, 0.0, variance[g])  # constant scores
        centre = float(total[rows].mean())
        rho = _coefficient_alpha(matching[rows])
        true_score[g] = (centre + rho * (scores - centre)) / n_items
    valid = (count > min_count).all(axis=0) & (variance > 0.0).all(axis=0)
    valid[[0, -1]] = False
    adjusted = mean.copy()
    if regression_correction:
        target = true_score.mean(axis=0)
        slope = np.full((2, n_strata), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope[:, 1:-1] = (mean[:, 2:] - mean[:, :-2]) / (true_score[:, 2:] - true_score[:, :-2])
        adjusted = mean + slope * (target - true_score)
        valid &= np.isfinite(adjusted).all(axis=0)
    if not valid.any():
        return nan
    weight = count[1] if weights == "focal" else count.sum(axis=0)
    weight = np.where(valid, weight, 0.0)
    weight = weight / weight.sum()
    beta = float((weight[valid] * (adjusted[0, valid] - adjusted[1, valid])).sum())
    se = float(np.sqrt((weight[valid] ** 2 * (variance[:, valid] / count[:, valid]).sum(0)).sum()))
    return {"beta": beta, "se": se, "n_strata": float(valid.sum())}


def chi2_sf(stat: np.ndarray, df: np.ndarray | int) -> np.ndarray:
    """Upper tail of the chi-square distribution (NaN where the statistic is NaN)."""
    return np.asarray(chi2_dist.sf(stat, df), dtype=np.float64)
