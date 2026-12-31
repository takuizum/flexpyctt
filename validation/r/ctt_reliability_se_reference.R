# Distribution-free standard errors of reliability coefficients (V65), after
# van der Ark (2025, Psychometrika 90(5), 1679-1704).
# Run from the repository root:  Rscript validation/r/ctt_reliability_se_reference.R
# Writes tests/reference/v65_reliability_se.json. CI does not run R; the JSON is committed.
#
# The script builds three references that need nothing but R packages, and a fourth from the
# author's own R functions when a local copy is given:
#
#   FLEXPYCTT_VDARK_OSF_DIR=/path/to/dir Rscript validation/r/ctt_reliability_se_reference.R
#
# where the directory holds seFunctions.R from the Open Science Framework project osf.io/y3bae.
# That file is not in this repository (the project states no licence). Without the variable the
# fourth reference is left out of the JSON and its tests are skipped, so run the script with it
# before committing a regenerated JSON.
#
# 1. two_step: the paper's two-step procedure applied literally. The unique response patterns
#    and their frequencies n are tabulated, each coefficient is written as a function g(n) of
#    the frequencies (weighted moments with N = sum(n) and divisor N - 1), the Jacobian G is
#    obtained by numerical differentiation with respect to n (numDeriv::jacobian, Richardson
#    extrapolation), and the variance is G (D(n) - n n'/N) G' (eq. 11). No analytic derivative
#    enters, so this checks flexpyctt's per-respondent formulas to the accuracy of the
#    numerical derivative.
# 2. lavaan: a saturated covariance model with the coefficients as defined parameters (:=)
#    and estimator = "MLM". For a saturated model the robust (sandwich) covariance matrix of
#    the sample covariances is Browne's asymptotically distribution-free matrix Gamma / N,
#    and lavaan applies its own delta method: the ADF standard error of Maydeu-Olivares,
#    Coffman & Hartmann (2007) for alpha, here also for lambda 1, lambda 2 and the split-half
#    coefficient. Agreement is limited by lavaan's optimizer (about 1e-7 relative).
# 3. appendix_f: the J^2 x J^2 matrix V_vec(C) of appendix F from the respondent-level terms
#    d_ij,n = [(X_in - mean_i)(X_jn - mean_j) - C_ij] / (N - 1) (eqs. 15-16), combined with
#    the weights of appendix G (lambda 1) and eq. H16 (lambda 2).
#
# 4. osf: the author's functions seLambda1(), seLambda2(), seLambda3(), seSplithalf() and
#    seCor() (file seFunctions.R, sourced into its own environment; its SHA-256 is written to
#    the JSON). Item-rest correlations use seCor(item, rest score) and alpha if an item is
#    deleted uses seLambda3() on the remaining items, as the paper describes. flexpyctt agrees
#    with them to about 1e-14 relative.
#
# Recorded rather than hidden: the Jacobian of lambda 1 as printed in eqs. G4-G9 and eq. 25,
#    [sum_j S_j^2 1' - (sum_j S_j^2)^2 / S_X^2 e'], is not the derivative of lambda 1 (eq. G4
#    multiplies where the chain rule of eq. 4 divides). Following eqs. 4-5 through gives
#    [sum_j S_j^2 / S_X^4 1' - 1 / S_X^2 e'], which is what references 1, 2 and 4 confirm (the author's seLambda1() computes this
#    form, not the printed one). The
#    value of the printed form is stored as lambda1_se_as_printed to document the difference.
suppressMessages({
  library(numDeriv)
  library(lavaan)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))

simulate_poly <- function(n, loadings, n_cat, seed) {
  set.seed(seed)
  theta <- rnorm(n)
  j <- length(loadings)
  latent <- outer(theta, loadings) + matrix(rnorm(n * j), n) * rep(sqrt(1 - loadings^2), each = n)
  cuts <- qnorm(seq_len(n_cat - 1) / n_cat)
  out <- matrix(findInterval(latent, cuts), n, j)
  colnames(out) <- paste0("x", seq_len(j))
  out
}

# ---- coefficients as functions of a covariance matrix --------------------------------------
coefficients_of <- function(cv, first) {
  k <- ncol(cv)
  total <- sum(cv)
  off <- cv
  diag(off) <- 0
  lambda1 <- 1 - sum(diag(cv)) / total
  a <- as.numeric(seq_len(k) %in% first)
  r <- sum(outer(a, 1 - a) * cv) / sqrt(sum(outer(a, a) * cv) * sum(outer(1 - a, 1 - a) * cv))
  sums <- colSums(cv)
  item_rest <- (sums - diag(cv)) / sqrt(diag(cv) * (total - 2 * sums + diag(cv)))
  if_deleted <- sapply(seq_len(k), function(j) {
    sub <- cv[-j, -j, drop = FALSE]
    if (k > 2) (k - 1) / (k - 2) * (1 - sum(diag(sub)) / sum(sub)) else NA_real_
  })
  c(lambda1 = lambda1, lambda2 = lambda1 + sqrt(k / (k - 1) * sum(off^2)) / total,
    alpha = k / (k - 1) * lambda1, spearman_brown = 2 * r / (1 + r),
    item_rest = unname(item_rest), alpha_if_deleted = unname(if_deleted))
}

# ---- reference 1: the two-step procedure with a numerical Jacobian --------------------------
two_step <- function(x, first) {
  key <- apply(x, 1, paste, collapse = " ")
  patterns <- x[!duplicated(key), , drop = FALSE]
  patterns <- patterns[do.call(order, as.data.frame(patterns)), , drop = FALSE]
  n <- as.numeric(table(key)[apply(patterns, 1, paste, collapse = " ")])
  stopifnot(sum(n) == nrow(x))
  g <- function(freq) {
    total <- sum(freq)
    centred <- sweep(patterns, 2, colSums(patterns * freq) / total)
    coefficients_of(crossprod(centred * freq, centred) / (total - 1), first)
  }
  estimate <- g(n)
  stopifnot(max(abs(estimate - coefficients_of(cov(x), first))) < 1e-12)
  jac <- jacobian(g, n)
  variance <- jac %*% (diag(n) - tcrossprod(n) / sum(n)) %*% t(jac)
  list(estimate = estimate, se = setNames(sqrt(diag(variance)), names(estimate)),
       n_patterns = length(n))
}

# ---- reference 2: lavaan's robust standard errors of defined parameters --------------------
lavaan_se <- function(x, first) {
  k <- ncol(x)
  nm <- colnames(x)
  lab <- function(i, j) paste0("c", min(i, j), "_", max(i, j))
  pairs <- which(upper.tri(diag(k), diag = TRUE), arr.ind = TRUE)
  model <- sprintf("%s ~~ %s*%s", nm[pairs[, 1]], mapply(lab, pairs[, 1], pairs[, 2]),
                   nm[pairs[, 2]])
  # sum of the covariance matrix over a set of rows and a set of columns
  block <- function(rows, cols) {
    paste0("(", paste(outer(rows, cols, Vectorize(lab)), collapse = " + "), ")")
  }
  all <- seq_len(k)
  second <- setdiff(all, first)
  trace <- paste0("(", paste(mapply(lab, all, all), collapse = " + "), ")")
  total <- block(all, all)
  offs <- pairs[pairs[, 1] != pairs[, 2], , drop = FALSE]
  squares <- paste(sprintf("%s^2", mapply(lab, offs[, 1], offs[, 2])), collapse = " + ")
  defined <- c(
    sprintf("lambda1 := 1 - %s / %s", trace, total),
    sprintf("lambda2 := 1 - %s / %s + sqrt(%d / %d * 2 * (%s)) / %s", trace, total, k, k - 1,
            squares, total),
    sprintf("alpha := %d / %d * (1 - %s / %s)", k, k - 1, trace, total),
    sprintf("rhalf := %s / sqrt(%s * %s)", block(first, second), block(first, first),
            block(second, second)),
    "spearman_brown := 2 * rhalf / (1 + rhalf)"
  )
  fit <- lavaan(paste(c(model, defined), collapse = "\n"), data = as.data.frame(x),
                estimator = "MLM")
  stopifnot(lavInspect(fit, "converged"))
  est <- parameterEstimates(fit)
  est <- est[est$op == ":=" & est$lhs != "rhalf", ]
  list(estimate = as.list(setNames(est$est, est$lhs)), se = as.list(setNames(est$se, est$lhs)))
}

# ---- reference 3: V_vec(C) of appendix F with the weights of appendices G and H -------------
appendix_f <- function(x) {
  n <- nrow(x)
  k <- ncol(x)
  cv <- cov(x)
  centred <- sweep(x, 2, colMeans(x))
  # d[, (j - 1) * k + i] = d_ij,n (eq. 15), in the order of vec(C)
  d <- sapply(seq_len(k^2), function(col) {
    i <- (col - 1) %% k + 1
    j <- (col - 1) %/% k + 1
    (centred[, i] * centred[, j] - cv[i, j]) / (n - 1)
  })
  v_vec <- crossprod(d) - tcrossprod(colSums(d)) / n  # eqs. 16 and F8
  is_var <- as.numeric(diag(k))
  trace <- sum(diag(cv))
  total <- sum(cv)
  se_of <- function(w) sqrt(drop(t(w) %*% v_vec %*% w))
  w1 <- trace / total^2 - is_var / total
  lambda1 <- 1 - trace / total
  off <- cv
  diag(off) <- 0
  sum_sq <- sum(off^2)
  tilde <- sqrt(k / (k - 1) * sum_sq)
  lambda2 <- lambda1 + tilde / total
  # eq. H16: G(ij) = W1 (1 - delta_ij) C_ij + W2 (1 - delta_ij) + W3
  w2 <- tilde / (sum_sq * total) * as.numeric(off) + (1 - is_var) / total - lambda2 / total
  list(lambda1 = se_of(w1), lambda2 = se_of(w2), alpha = k / (k - 1) * se_of(w1),
       lambda1_se_as_printed = se_of(trace - trace^2 / total * is_var))
}

# ---- reference 4: the author's functions (optional) ----------------------------------------
osf_dir <- Sys.getenv("FLEXPYCTT_VDARK_OSF_DIR")
osf_file <- file.path(osf_dir, "seFunctions.R")
have_osf <- nzchar(osf_dir) && file.exists(osf_file)
if (have_osf) {
  osf <- new.env()
  sys.source(osf_file, envir = osf)
} else {
  message("FLEXPYCTT_VDARK_OSF_DIR is not set or has no seFunctions.R: the osf reference is left out.")
}

osf_se <- function(x, first) {
  k <- ncol(x)
  in_first <- seq_len(k) %in% first
  v_cov <- osf$varCM(x)
  half <- function(keep) rowSums(x[, keep, drop = FALSE])
  list(
    se = list(lambda1 = drop(osf$seLambda1(x, v_cov)), lambda2 = drop(osf$seLambda2(x, v_cov)),
              alpha = drop(osf$seLambda3(x, v_cov)),
              spearman_brown = osf$seSplithalf(half(in_first), half(!in_first))),
    item_rest = sapply(seq_len(k), function(j) osf$seCor(x[, j], half(-j))),
    alpha_if_deleted = if (k > 2) {
      sapply(seq_len(k), function(j) drop(osf$seLambda3(x[, -j, drop = FALSE])))
    } else {
      rep(list(NULL), k)
    }
  )
}

case <- function(name, x, first) {
  ts <- two_step(x, first)
  k <- ncol(x)
  scale <- c("lambda1", "lambda2", "alpha", "spearman_brown")
  pick <- function(v, prefix) unname(v[paste0(prefix, seq_len(k))])
  na_list <- function(v) lapply(v, function(e) if (is.na(e)) NULL else e)
  list(
    name = name, items = colnames(x), data = rows_of(x), first_half = as.list(colnames(x)[first]),
    n_patterns = ts$n_patterns,
    two_step = list(
      estimate = as.list(ts$estimate[scale]), se = as.list(ts$se[scale]),
      item_rest = list(estimate = pick(ts$estimate, "item_rest"), se = pick(ts$se, "item_rest")),
      alpha_if_deleted = list(estimate = na_list(pick(ts$estimate, "alpha_if_deleted")),
                              se = na_list(pick(ts$se, "alpha_if_deleted")))
    ),
    lavaan = lavaan_se(x, first),
    appendix_f = appendix_f(x),
    osf = if (have_osf) osf_se(x, first) else NULL
  )
}

poly6 <- simulate_poly(300, c(0.8, 0.7, 0.6, 0.75, 0.5, 0.65), 4, 6501)
bin8 <- simulate_poly(400, rep(c(0.5, 0.7, 0.6, 0.4), 2), 2, 6502)
poly5 <- simulate_poly(150, c(0.45, 0.6, 0.75, 0.55, 0.3), 5, 6503)
# The frequencies of Table 2 of van der Ark (2025): three 0 / 1 items, 425 respondents.
grid <- as.matrix(expand.grid(x3 = 0:1, x2 = 0:1, x1 = 0:1)[, 3:1])
table2 <- grid[rep(seq_len(8), c(74, 74, 97, 52, 17, 58, 16, 37)), ]
rownames(table2) <- NULL

out <- list(
  meta = list(case = "v65_reliability_se", converged = TRUE, r = R.version.string,
              numDeriv = as.character(packageVersion("numDeriv")),
              lavaan = as.character(packageVersion("lavaan")),
              osf = if (have_osf) {
                list(project = "osf.io/y3bae", file = "seFunctions.R",
                     sha256 = unname(tools::sha256sum(osf_file)),
                     file_modified = "2026-06-04", retrieved = "2026-12-31")
              } else {
                NULL
              }),
  cases = list(
    case("poly6", poly6, c(1, 3, 5)),
    case("binary8", bin8, c(1, 2, 5, 6)),
    case("poly5_uneven", poly5, c(2, 5)),
    case("table2", table2, c(1, 3))
  )
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v65_reliability_se.json")
