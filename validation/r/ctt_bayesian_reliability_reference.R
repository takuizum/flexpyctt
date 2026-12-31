# Bayesian estimation of single-test reliability coefficients (V66), after Pfadt, van den
# Bergh, Sijtsma, Moshagen & Wagenmakers (2022, Multivariate Behavioral Research 57(4),
# 620-641).
# Run from the repository root:  Rscript validation/r/ctt_bayesian_reliability_reference.R
# Writes tests/reference/v66_bayesian_reliability.json. CI does not run R; the JSON is
# committed. The script takes a few minutes (the samplers are plain R loops).
#
# Monte Carlo output cannot agree with another program's random numbers digit by digit, so the
# references are of two kinds.
#
# Exact (flexpyctt must agree to rounding):
#   1. posterior: the scale matrix Psi_n and the degrees of freedom nu_n of the inverse Wishart
#      posterior of the covariance matrix (eq. 9), and its mean Psi_n / (nu_n - k - 1).
#   2. intervals: coda::HPDinterval() and quantile() of stored draws.
#   3. diagnostics: split R-hat and the effective sample size of Gelman et al. (2013,
#      sections 11.4-11.5), written out in R, of stored chains; coda::effectiveSize() of the
#      same chains is stored for a loose comparison (it is another estimator).
#
# Distributional (flexpyctt must agree within Monte Carlo error; the summaries carry the
# number of draws or the effective sample size):
#   4. covariance: 400,000 draws of Sigma^-1 from stats::rWishart(nu_n, Psi_n^-1), inverted,
#      and alpha, lambda 2 and lambda 6 of each (mean, standard deviation, quantiles).
#   5. omega: a sampler written here from eqs. 10-13 of the paper, item by item, 4 chains of
#      25,000 kept sweeps after a burn-in of 1,000. This is an independent implementation of
#      the same published algorithm (it checks the code, not the reading of the paper).
#
# Both for the paper's default priors and for another set of priors, on two data sets.
#
# Also stored: the sample alpha, lambda 2 and lambda 6, and omega of a one-factor model fitted
# by maximum likelihood (lavaan::cfa), as frequentist points of comparison.
#
# The reference of record:
#   6. bayesrel: the authors' package Bayesrel, strel() with freq = FALSE, on three data sets
#      (the two above and the first 30 rows of the second, where the prior matters most) with
#      its default priors, and on the second with other priors (k0 = 1, df0 = k + 3, a0 = 3,
#      b0 = 2). 3 chains of 34,000 iterations with a burn-in of 1,000, so that the Monte Carlo
#      error is small; the effective sample size (coda) is stored with each summary. Only the
#      exported function and its documented output are used. Bayesrel computes lambda 6 from
#      the correlation matrix of each draw, flexpyctt from the covariance matrix
#      (guttman_lambda()), so its lambda 6 is stored as lambda6_correlation.
#      Bayesrel is not in the system library: install it into a private library and run
#        R_LIBS=/path/to/lib Rscript validation/r/ctt_bayesian_reliability_reference.R
#      Without it this reference is left out of the JSON and its tests are skipped, so run the
#      script with it before committing a regenerated JSON.
suppressMessages({
  library(coda)
  library(lavaan)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
probs <- c(0.025, 0.25, 0.5, 0.75, 0.975)

# ---- coefficients of a covariance matrix ---------------------------------------------------
alpha_of <- function(cv) {
  k <- ncol(cv)
  k / (k - 1) * (1 - sum(diag(cv)) / sum(cv))
}
lambda2_of <- function(cv) {
  k <- ncol(cv)
  off <- cv
  diag(off) <- 0
  (sum(off) + sqrt(k / (k - 1) * sum(off^2))) / sum(cv)
}
lambda6_of <- function(cv) 1 - sum(1 / diag(solve(cv))) / sum(cv)

# ---- priors --------------------------------------------------------------------------------
# covariance_scale is Psi itself; the paper's default is (kappa_0^-1 I)^-1 = 1e-10 I.
default_prior <- function(k) {
  list(covariance_scale = 1e-10 * diag(k), covariance_df = k, mean = rep(0, k),
       mean_precision = 1e-10, factor_scale = k, factor_df = k + 2, residual_shape = 2,
       residual_rate = 1, loading_mean = rep(0, k), loading_scale = 1)
}
other_prior <- function(k) {
  list(covariance_scale = 0.5 * diag(k) + 0.1, covariance_df = k + 3, mean = rep(1, k),
       mean_precision = 2, factor_scale = 3, factor_df = 6, residual_shape = 3,
       residual_rate = 2, loading_mean = rep(0, k), loading_scale = 2)
}
# The prior mean of the loadings stays 0 in the comparison of whole chains: another value
# removes the symmetry between the two signs of the factor, the posterior of omega then has
# two modes of different mass, and a chain stays in the one it starts near (seen here with
# loading_mean = 0.5: chain means of 0.735 and 0.742 on the second data set). The step that
# uses loading_mean is checked against its closed form in the tests.

# ---- 1. the posterior of the covariance matrix (eq. 9) -------------------------------------
posterior_of <- function(x, prior) {
  n <- nrow(x)
  k <- ncol(x)
  xbar <- colMeans(x)
  s <- crossprod(sweep(x, 2, xbar))
  d <- xbar - prior$mean
  psi_n <- prior$covariance_scale + s +
    prior$mean_precision * n / (prior$mean_precision + n) * tcrossprod(d)
  nu_n <- prior$covariance_df + n
  list(scale = psi_n, df = nu_n, mean = psi_n / (nu_n - k - 1))
}

# ---- 4. draws of the coefficients of the covariance matrix ---------------------------------
summary_of <- function(v) {
  list(mean = mean(v), sd = sd(v), quantiles = unname(as.list(quantile(v, probs))))
}
covariance_summaries <- function(post, n_draws, seed) {
  set.seed(seed)
  precision <- rWishart(n_draws, post$df, solve(post$scale))
  out <- matrix(NA_real_, n_draws, 3, dimnames = list(NULL, c("alpha", "lambda2", "lambda6")))
  for (d in seq_len(n_draws)) {
    sigma <- chol2inv(chol(precision[, , d]))
    out[d, ] <- c(alpha_of(sigma), lambda2_of(sigma), lambda6_of(sigma))
  }
  c(list(n_draws = n_draws), lapply(as.data.frame(out), summary_of),
    list(probability_alpha_above_0.8 = mean(out[, "alpha"] > 0.8)))
}

# ---- 5. the sampler for omega (eqs. 10-13), item by item -----------------------------------
omega_chain <- function(x, prior, n_keep, n_burn) {
  n <- nrow(x)
  k <- ncol(x)
  x <- sweep(x, 2, colMeans(x))
  phi <- 1 / rgamma(1, shape = prior$factor_df / 2, rate = prior$factor_scale / 2)
  psi <- 1 / rgamma(k, shape = prior$residual_shape, rate = prior$residual_rate)
  lambda <- rnorm(k, prior$loading_mean, sqrt(psi * prior$loading_scale))
  omega <- numeric(n_keep)
  for (it in seq_len(n_burn + n_keep)) {
    # eq. 10, then the scores are divided by their standard deviation
    v <- 1 / (1 / phi + sum(lambda^2 / psi))
    f <- rnorm(n, v * as.vector(x %*% (lambda / psi)), sqrt(v))
    f <- f / sd(f)
    # eq. 11: a one-dimensional inverse Wishart is an inverse gamma
    phi <- 1 / rgamma(1, shape = (n + prior$factor_df) / 2,
                      rate = (sum(f^2) + prior$factor_scale) / 2)
    # eqs. 12-13
    a <- 1 / (1 / prior$loading_scale + sum(f^2))
    for (j in seq_len(k)) {
      m <- a * (prior$loading_mean[j] / prior$loading_scale + sum(f * x[, j]))
      rate <- prior$residual_rate +
        0.5 * (sum(x[, j]^2) - m^2 / a + prior$loading_mean[j]^2 / prior$loading_scale)
      psi[j] <- 1 / rgamma(1, shape = n / 2 + prior$residual_shape, rate = rate)
      lambda[j] <- rnorm(1, m * sqrt(phi), sqrt(psi[j] * a))
    }
    if (it > n_burn) omega[it - n_burn] <- sum(lambda)^2 / (sum(lambda)^2 + sum(psi))
  }
  omega
}
omega_summary <- function(x, prior, n_chains, n_keep, n_burn, seed) {
  set.seed(seed)
  chains <- lapply(seq_len(n_chains), function(i) omega_chain(x, prior, n_keep, n_burn))
  ess <- unname(effectiveSize(as.mcmc.list(lapply(chains, mcmc))))
  c(list(n_chains = n_chains, n_keep = n_keep, n_burn_in = n_burn, ess = ess,
         chain_means = sapply(chains, mean)),
    summary_of(unlist(chains)))
}

# ---- 3. split R-hat and effective sample size (Gelman et al., 2013, 11.4-11.5) -------------
split_diagnostics <- function(chains) {  # chains: one row per chain
  half <- ncol(chains) %/% 2
  split <- rbind(chains[, seq_len(half), drop = FALSE],
                 chains[, ncol(chains) - half + seq_len(half), drop = FALSE])
  m <- nrow(split)
  n <- ncol(split)
  w <- mean(apply(split, 1, var))
  b <- n * var(rowMeans(split))
  var_plus <- (n - 1) / n * w + b / n
  rho <- function(t) {
    1 - mean((split[, (t + 1):n, drop = FALSE] - split[, 1:(n - t), drop = FALSE])^2) /
      (2 * var_plus)
  }
  # T: the first odd lag with rho(T + 1) + rho(T + 2) < 0
  big_t <- 1
  while (big_t + 2 <= n - 1 && rho(big_t + 1) + rho(big_t + 2) >= 0) big_t <- big_t + 2
  list(rhat = sqrt(var_plus / w),
       ess = m * n / (1 + 2 * sum(sapply(seq_len(big_t), rho))),
       truncation_lag = big_t)
}
diagnostic_case <- function(name, chains) {
  c(list(name = name, chains = rows_of(chains),
         coda_ess = unname(effectiveSize(as.mcmc.list(lapply(seq_len(nrow(chains)),
                                                             function(i) mcmc(chains[i, ])))))),
    split_diagnostics(chains))
}
ar1 <- function(n, rho, shift = 0) shift + as.numeric(arima.sim(list(ar = rho), n))

# ---- 2. intervals of stored draws ----------------------------------------------------------
interval_case <- function(name, draws) {
  levels <- c(0.5, 0.8, 0.95)
  list(name = name, draws = draws,
       levels = levels,
       hpd = lapply(levels, function(p) unname(as.list(HPDinterval(mcmc(draws), prob = p)[1, ]))),
       equal_tailed = lapply(levels, function(p) {
         unname(as.list(quantile(draws, c((1 - p) / 2, 1 - (1 - p) / 2))))
       }))
}

# ---- frequentist points of comparison ------------------------------------------------------
ml_omega <- function(x) {
  nm <- colnames(x)
  fit <- cfa(paste("f =~", paste(nm, collapse = " + ")), data = as.data.frame(x), std.lv = TRUE)
  est <- parameterEstimates(fit)
  loadings <- est$est[est$op == "=~"]
  residuals <- est$est[est$op == "~~" & est$lhs == est$rhs & est$lhs != "f"]
  stopifnot(lavInspect(fit, "converged"), length(residuals) == ncol(x))
  sum(loadings)^2 / (sum(loadings)^2 + sum(residuals))
}

# ---- data ----------------------------------------------------------------------------------
# Normal items, one factor, unequal loadings, residual variances and means.
set.seed(6601)
theta <- rnorm(200)
loadings6 <- c(0.9, 0.7, 0.5, 1.1, 0.6, 0.8)
normal6 <- outer(theta, loadings6) + matrix(rnorm(200 * 6), 200) *
  rep(c(0.8, 1.0, 0.7, 1.2, 0.9, 0.6), each = 200)
normal6 <- sweep(normal6, 2, c(2, 0, -1, 3, 0.5, 1), "+")
colnames(normal6) <- paste0("x", 1:6)
# Five-category items, few respondents (the priors matter here).
set.seed(6602)
theta <- rnorm(60)
latent <- outer(theta, c(0.8, 0.6, 0.7, 0.5, 0.75)) +
  matrix(rnorm(60 * 5), 60) * rep(sqrt(1 - c(0.8, 0.6, 0.7, 0.5, 0.75)^2), each = 60)
likert5 <- matrix(findInterval(latent, qnorm(1:4 / 5)), 60, 5)
colnames(likert5) <- paste0("x", 1:5)

case <- function(name, x, prior_name, prior, seed) {
  post <- posterior_of(x, prior)
  cat(name, prior_name, "\n")
  prior_out <- prior
  prior_out$covariance_scale <- rows_of(prior$covariance_scale)
  list(name = paste(name, prior_name, sep = "_"), data = name, prior = prior_out,
       posterior = list(scale = rows_of(post$scale), df = post$df, mean = rows_of(post$mean)),
       covariance = covariance_summaries(post, 400000, seed),
       omega = omega_summary(x, prior, 4, 25000, 1000, seed + 1),
       sample = list(alpha = alpha_of(cov(x)), lambda2 = lambda2_of(cov(x)),
                     lambda6 = lambda6_of(cov(x)), omega_ml = ml_omega(x)))
}

# ---- 6. Bayesrel ---------------------------------------------------------------------------
have_bayesrel <- requireNamespace("Bayesrel", quietly = TRUE)
bayesrel_case <- function(name, x, seed, ...) {
  set.seed(seed)
  fit <- Bayesrel::strel(x, estimates = c("alpha", "lambda2", "lambda6", "omega"),
                         n.iter = 34000, n.burnin = 1000, n.chains = 3, thin = 1,
                         freq = FALSE, ...)
  draws <- fit$Bayes$samp
  one <- function(v) {  # v: chains x iterations
    chains <- as.mcmc.list(lapply(seq_len(nrow(v)), function(i) mcmc(v[i, ])))
    c(summary_of(as.vector(v)), list(ess = unname(effectiveSize(chains)),
                                     hpd = unname(as.list(HPDinterval(mcmc(as.vector(v)))[1, ]))))
  }
  cat("Bayesrel", name, "\n")
  list(name = name, priors = fit$priors, n_draws = length(draws$Bayes_alpha),
       alpha = one(draws$Bayes_alpha), lambda2 = one(draws$Bayes_lambda2),
       lambda6_correlation = one(draws$Bayes_lambda6), omega = one(draws$Bayes_omega),
       factor_variance = list(mean = mean(fit$Bayes$f_var), sd = sd(fit$Bayes$f_var)))
}
bayesrel_default_run <- function(x, seed) {  # strel() as it comes: 3 x 1,000, burn-in 50
  set.seed(seed)
  fit <- Bayesrel::strel(x, freq = FALSE)
  list(n_iter = fit$n.iter, n_burn_in = fit$n.burnin, thin = fit$thin, n_chains = fit$n.chains,
       n_draws = length(fit$Bayes$samp$Bayes_alpha), estimates = fit$estimates,
       interval = fit$interval, est = fit$Bayes$est, cred = fit$Bayes$cred)
}
bayesrel <- if (have_bayesrel) {
  list(version = as.character(packageVersion("Bayesrel")),
       laplacesdemon = as.character(packageVersion("LaplacesDemon")),
       default_run = bayesrel_default_run(normal6, 6650),
       cases = list(
         bayesrel_case("normal6", normal6, 6651),
         bayesrel_case("likert5", likert5, 6652),
         bayesrel_case("likert5_30", likert5[1:30, ], 6653),
         bayesrel_case("likert5_priors", likert5, 6654, k0 = 1, df0 = 8, a0 = 3, b0 = 2)
       ))
} else {
  message("Bayesrel is not installed: that reference is left out.")
  NULL
}

set.seed(6603)
iid <- matrix(rnorm(4 * 400), 4)
set.seed(6604)
correlated <- t(sapply(1:4, function(i) ar1(400, 0.7)))
set.seed(6605)
apart <- t(sapply(1:4, function(i) ar1(301, 0.5, shift = i / 2)))
set.seed(6606)
skewed <- rbeta(1999, 12, 3)
few <- rbeta(37, 2, 5)

out <- list(
  meta = list(case = "v66_bayesian_reliability", converged = TRUE, r = R.version.string,
              coda = as.character(packageVersion("coda")),
              lavaan = as.character(packageVersion("lavaan")),
              bayesrel = if (have_bayesrel) bayesrel$version else NULL, probs = probs),
  data = list(normal6 = rows_of(normal6), likert5 = rows_of(likert5)),
  cases = list(
    case("normal6", normal6, "default", default_prior(6), 6611),
    case("normal6", normal6, "other", other_prior(6), 6621),
    case("likert5", likert5, "default", default_prior(5), 6631),
    case("likert5", likert5, "other", other_prior(5), 6641)
  ),
  intervals = list(interval_case("skewed", skewed), interval_case("few", few)),
  diagnostics = list(
    diagnostic_case("iid", iid),
    diagnostic_case("correlated", correlated),
    diagnostic_case("apart", apart)
  ),
  bayesrel = bayesrel
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v66_bayesian_reliability.json")
