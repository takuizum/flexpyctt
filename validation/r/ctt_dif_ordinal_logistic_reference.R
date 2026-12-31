# Ordinal logistic-regression DIF (DESIGN.md §10, V67): the proportional-odds model of an ordered
# item on the matching score, the group and their interaction (Zumbo, 1999).
# Run from the repository root:  Rscript validation/r/ctt_dif_ordinal_logistic_reference.R
# Writes tests/reference/v67_dif_ordinal_logistic.json. CI does not run R; the JSON is committed.
#
# References
# - Model fits (M0: S; M1: S + G; M2: S + G + S:G): ordinal::clm (Newton-Raphson with analytic
#   gradient and Hessian, observed information; gradient tolerance tightened to 1e-10) is the
#   tight reference for estimates, standard errors and log-likelihoods. MASS::polr (BFGS with a
#   numerical Hessian) and VGAM::vglm(cumulative(parallel = TRUE, reverse = TRUE)) (Fisher
#   scoring, expected information) are kept as independent, looser checks; the script stops if
#   the three disagree by more than the tolerances below.
# - Pseudo-R^2: DescTools::PseudoR2(which = "Nagelkerke") on the polr fits; VGAM::R2latvar
#   (McKelvey & Zavoina) on the vglm fits.
# - DIF statistics, purification, anchors, external matching: difR::difPolyLogistic (6.1.0),
#   which fits the models with VGAM. Its Wald statistics therefore use the expected
#   information; the Wald references of the tests come from clm (observed information) and
#   difR's are stored next to them. difR's deltaR2 is documented as McKelvey & Zavoina's but is
#   another quantity (0.75 where VGAM::R2latvar gives 0.42); it is stored for the record only.
# - difNLR::difORD and lordif are not installed and were not used.
suppressMessages({
  library(difR)
  library(MASS)
  library(ordinal)
  library(VGAM)
  library(DescTools)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_null <- function(x) {
  x <- unname(as.numeric(x))
  lapply(x, function(v) if (is.na(v)) NULL else v)
}
flags_of <- function(difitems, n) {
  out <- rep(FALSE, n)
  if (!is.character(difitems)) out[difitems] <- TRUE
  out
}

# Graded responses; `values` are the scores given to the ordered categories.
simulate_grm <- function(n_by_group, mu, cuts, b_shift, a_shift, seed, n_items = 8,
                         values = seq_along(cuts) - 0) {
  set.seed(seed)
  out <- NULL
  grp <- NULL
  b <- seq(-1, 1, length.out = n_items)
  for (g in seq_along(n_by_group)) {
    n <- n_by_group[g]
    theta <- rnorm(n, mu[g], 1)
    a <- 1.2 + (g == 2) * a_shift
    eta <- outer(theta, b + (g == 2) * b_shift, "-") * matrix(a, n, n_items, byrow = TRUE)
    u <- matrix(runif(n * n_items), n)
    k <- matrix(0L, n, n_items)
    for (cut in cuts) k <- k + (u < plogis(eta - cut))
    out <- rbind(out, k)
    grp <- c(grp, rep(g - 1L, n))
  }
  colnames(out) <- paste0("q", seq_len(n_items))
  list(y = out, group = grp)
}

clm_control <- clm.control(gradTol = 1e-10, relTol = 1e-12, maxIter = 200L)
agreement <- c(polr_coef = 0, polr_se = 0, polr_loglik = 0, vglm_coef = 0, vglm_loglik = 0,
               nagelkerke = 0)

# One model: thresholds as alpha_k = logit P(Y >= k) at x = 0 (minus clm's / polr's zeta_k).
fit_model <- function(formula, d) {
  m <- clm(formula, data = d, control = clm_control)
  stopifnot(m$convergence$code == 0, max(abs(m$gradient)) < 1e-8)
  n_thr <- nlevels(d$y) - 1
  est <- coef(m)
  se <- sqrt(diag(vcov(m)))
  thr <- seq_len(n_thr)
  p <- polr(formula, data = d, Hess = TRUE, control = list(reltol = 1e-14, maxit = 1000))
  v <- vglm(formula, family = cumulative(parallel = TRUE, reverse = TRUE), data = d,
            control = vglm.control(epsilon = 1e-10, maxit = 100))
  # polr orders its parameters as (coefficients, zeta); vglm gives alpha_k directly.
  polr_est <- c(p$zeta, coef(p))
  polr_se <- sqrt(diag(vcov(p)))[c(length(coef(p)) + thr, seq_along(coef(p)))]
  rel <- function(a, b) max(abs(a - b) / (1 + abs(b)))
  agreement["polr_coef"] <<- max(agreement["polr_coef"], rel(polr_est, est))
  agreement["polr_se"] <<- max(agreement["polr_se"], rel(polr_se, se))
  agreement["polr_loglik"] <<- max(agreement["polr_loglik"],
                                   abs(as.numeric(logLik(p)) - as.numeric(logLik(m))))
  agreement["vglm_coef"] <<- max(agreement["vglm_coef"],
                                 rel(coef(v), c(-est[thr], est[-thr])))
  agreement["vglm_loglik"] <<- max(agreement["vglm_loglik"],
                                   abs(as.numeric(logLik(v)) - as.numeric(logLik(m))))
  ll <- as.numeric(logLik(m))
  n <- nrow(d)
  share <- table(d$y) / n
  ll0 <- n * sum(share * log(share))
  nagelkerke <- (1 - exp(2 * (ll0 - ll) / n)) / (1 - exp(2 * ll0 / n))
  agreement["nagelkerke"] <<- max(agreement["nagelkerke"],
                                  abs(nagelkerke - unname(PseudoR2(p, which = "Nagelkerke"))))
  list(thresholds = unname(-est[thr]), thresholds_se = unname(se[thr]),
       coefficients = unname(est[-thr]), coefficients_se = unname(se[-thr]),
       covariance = rows_of(unname(vcov(m))[-thr, -thr, drop = FALSE]),
       loglik = ll, nagelkerke = nagelkerke, mckelvey_zavoina = unname(R2latvar(v)),
       vglm_covariance = rows_of(unname(vcov(v))[-thr, -thr, drop = FALSE]))
}

wald <- function(model, terms, covariance = "covariance") {
  b <- model$coefficients[terms]
  v <- do.call(rbind, lapply(model[[covariance]], unlist))[terms, terms, drop = FALSE]
  drop(t(b) %*% solve(v) %*% b)
}

# The three models of every tested item on a given matching score, and the tests built on them.
table_for <- function(y, group, anchor = seq_len(ncol(y)), tested = seq_len(ncol(y)),
                      matching = NULL) {
  out <- lapply(tested, function(j) {
    s <- if (is.null(matching)) rowSums(y[, union(anchor, j), drop = FALSE]) else matching
    d <- data.frame(y = ordered(y[, j]), s = s, g = group)
    m0 <- fit_model(y ~ s, d)
    m1 <- fit_model(y ~ s + g, d)
    m2 <- fit_model(y ~ s + g + s:g, d)
    list(item = colnames(y)[j], m0 = m0, m1 = m1, m2 = m2,
         lrt = list(both = 2 * (m2$loglik - m0$loglik), uniform = 2 * (m1$loglik - m0$loglik),
                    non_uniform = 2 * (m2$loglik - m1$loglik)),
         wald = list(both = wald(m2, 2:3), uniform = wald(m1, 2), non_uniform = wald(m2, 3)),
         # The same statistics with VGAM's covariance (expected information), as difR's.
         wald_expected = list(both = wald(m2, 2:3, "vglm_covariance"),
                              uniform = wald(m1, 2, "vglm_covariance"),
                              non_uniform = wald(m2, 3, "vglm_covariance")))
  })
  out
}

difr_runs <- function(y, group) {
  yd <- as.data.frame(y)
  runs <- list()
  for (type in c("both", "udif", "nudif")) {
    for (criterion in c("LRT", "Wald")) {
      r <- difPolyLogistic(yd, group, focal.name = 1, type = type, criterion = criterion)
      runs[[length(runs) + 1]] <- list(
        type = type, criterion = criterion, chi2 = na_null(r$LogistikPoly),
        p = na_null(r$p.value), flagged = flags_of(r$DIFitems, ncol(y)),
        delta_r2 = na_null(r$deltaR2))
    }
  }
  runs
}

difr_purify <- function(y, group, p.adjust.method = NULL, alpha = 0.05, nrIter = 10) {
  r <- difPolyLogistic(as.data.frame(y), group, focal.name = 1, purify = TRUE, alpha = alpha,
                       p.adjust.method = p.adjust.method, nrIter = nrIter)
  list(chi2 = na_null(r$LogistikPoly), p = na_null(r$p.value),
       adj_p = if (is.null(r$adjusted.p)) NULL else na_null(r$adjusted.p),
       flagged = flags_of(r$DIFitems, ncol(y)),
       # nrPur, convergence and difPur are absent when nothing is flagged at the first step.
       n_iter = if (is.null(r$nrPur)) 0 else r$nrPur,
       converged = if (is.null(r$convergence)) TRUE else isTRUE(r$convergence),
       flag_history = if (is.null(r$difPur)) NULL else rows_of(r$difPur == 1),
       alpha = alpha, max_iter = nrIter)
}

case_for <- function(name, sim) {
  y <- sim$y
  list(name = name, items = colnames(y), data = rows_of(y), group = sim$group,
       fits = table_for(y, sim$group), difr = difr_runs(y, sim$group),
       purify = difr_purify(y, sim$group))
}

# Three categories, unequal groups, one uniform and one non-uniform DIF item.
sim3 <- simulate_grm(c(700, 350), c(0, -0.4), c(-0.9, 0.9),
                     b_shift = c(0, 0.6, 0, 0, 0, 0, 0, 0), a_shift = c(0, 0, 0, 0, 0, -0.6, 0, 0),
                     seed = 6701)
# Four categories scored 1, 2, 4, 7 (not 0..m-1), two uniform DIF items.
sim4 <- simulate_grm(c(600, 600), c(0, 0.3), c(-1.2, 0, 1.2),
                     b_shift = c(0, 0, -0.5, 0, 0, 0, 0.7, 0), a_shift = rep(0, 8), seed = 6702)
sim4$y[] <- c(1L, 2L, 4L, 7L)[sim4$y + 1L]
# Five categories, no DIF, small unequal groups.
sim5 <- simulate_grm(c(450, 250), c(0, 0), c(-1.5, -0.5, 0.5, 1.5),
                     b_shift = rep(0, 8), a_shift = rep(0, 8), seed = 6703)
# Five categories with strong DIF in three items: purification takes more than one step.
sim5d <- simulate_grm(c(800, 500), c(0, -0.5), c(-1.5, -0.5, 0.5, 1.5),
                      b_shift = c(0.8, 0, 0, 0.7, 0, 0, 0, 0.6),
                      a_shift = c(0, 0, 0, 0, -0.5, 0, 0, 0), seed = 6704, n_items = 8)

cases <- list(case_for("three_categories", sim3), case_for("four_categories", sim4),
              case_for("five_categories_null", sim5), case_for("five_categories_dif", sim5d))

# User anchors, a subset of tested items, an external matching variable, p-value adjustment.
anchor <- c(1, 3, 4, 5, 7, 8)
tested <- c(2, 6)
ra <- difPolyLogistic(as.data.frame(sim3$y), sim3$group, focal.name = 1, anchor = anchor)
set.seed(6705)
external <- round(rowSums(sim3$y) / 2) + rbinom(nrow(sim3$y), 1, 0.4)
rm <- difPolyLogistic(as.data.frame(sim3$y), sim3$group, focal.name = 1, match = external)
options <- list(
  case = "three_categories",
  anchor = list(anchor_items = as.list(colnames(sim3$y)[anchor]),
                tested = as.list(colnames(sim3$y)[tested]),
                fits = table_for(sim3$y, sim3$group, anchor = anchor, tested = tested),
                difr_chi2 = na_null(ra$LogistikPoly)),
  matching = list(matching = external,
                  fits = table_for(sim3$y, sim3$group, matching = external, tested = tested),
                  difr_chi2 = na_null(rm$LogistikPoly)),
  holm = difr_purify(sim5d$y, sim5d$group, p.adjust.method = "holm"),
  bh = difr_purify(sim5d$y, sim5d$group, p.adjust.method = "BH", alpha = 0.01)
)

print(agreement)
stopifnot(agreement["polr_coef"] < 1e-4, agreement["polr_se"] < 1e-2,
          agreement["polr_loglik"] < 1e-6, agreement["vglm_coef"] < 1e-6,
          agreement["vglm_loglik"] < 1e-8, agreement["nagelkerke"] < 1e-10)

out <- list(
  meta = list(case = "v67_dif_ordinal_logistic", converged = TRUE, r = R.version.string,
              difR = as.character(packageVersion("difR")),
              ordinal = as.character(packageVersion("ordinal")),
              MASS = as.character(packageVersion("MASS")),
              VGAM = as.character(packageVersion("VGAM")),
              DescTools = as.character(packageVersion("DescTools")),
              agreement = as.list(agreement)),
  cases = cases,
  options = options
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v67_dif_ordinal_logistic.json")
