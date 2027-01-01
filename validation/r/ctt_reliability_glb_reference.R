# ten Berge and Zegers' mu, psych's lambda 5' and the greatest lower bound (V69).
# Run from the repository root:  Rscript validation/r/ctt_reliability_glb_reference.R
# Writes tests/reference/v69_reliability_glb.json. CI does not run R; the JSON is committed.
#
# References:
# - psych::tenberge() on the covariance matrix: mu0 ... mu3;
# - psych::guttman() (deprecated in psych but still computed) for lambda.5p. It works on the
#   correlation matrix, so the test feeds flexpyctt the standardized items; lambda 5' on the
#   covariance matrix is from the formula in base R;
# - the greatest lower bound by a different algorithm from flexpyctt's, in base R: the DUAL
#   programme  min <C, Z>  s.t.  Z >= 0 (psd), z_jj >= 1,  with Z = Y Y', row j of Y of length
#   sqrt(1 + s_j^2), minimized over Y and s by BFGS (optim) from several starts. The minimum
#   is the largest sum of unique variances, and the unique variances follow from
#   complementary slackness, u_j = (C Z)_jj / z_jj. flexpyctt uses a primal barrier method;
# - psych::glb.algebraic(), the semidefinite programme solved by Rcsdp (CSDP). Rcsdp 0.1.57.6
#   (CRAN) is not in the system library: it was installed, with the owner's approval, into a
#   private library, so run
#     R_LIBS=~/.local/share/flexpyctt/rlib Rscript validation/r/ctt_reliability_glb_reference.R
#   Without Rcsdp "rcsdp" is null in every case, the other values are still written and the
#   tests against it are skipped: do not commit a JSON generated without it;
# - psych::glb.fa(): an approximation by factor analysis, recorded for a loose comparison.
suppressMessages({
  library(psych)
  library(jsonlite)
})
has_rcsdp <- requireNamespace("Rcsdp", quietly = TRUE)

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_rows <- function(m) lapply(seq_len(nrow(m)), function(i) {
  lapply(unname(m[i, ]), function(v) if (is.na(v)) NULL else v)
})

simulate_poly <- function(n, loadings, n_cat, seed) {
  set.seed(seed)
  loadings <- as.matrix(loadings)
  j <- nrow(loadings)
  theta <- matrix(rnorm(n * ncol(loadings)), n)
  unique <- sqrt(pmax(1 - rowSums(loadings^2), 0.05))
  latent <- theta %*% t(loadings) + matrix(rnorm(n * j), n) * rep(unique, each = n)
  out <- if (n_cat > 0) {
    matrix(findInterval(latent, qnorm(seq_len(n_cat - 1) / n_cat)), n, j)
  } else {
    round(latent * rep(seq(0.5, 2.5, length.out = j), each = n), 3)
  }
  colnames(out) <- paste0("x", seq_len(j))
  out
}

# --- the dual programme in base R -------------------------------------------------------------
dual_glb <- function(cv, starts = 6, seed = 1) {
  j <- ncol(cv)
  scale <- sum(diag(cv)) / j
  cs <- cv / scale
  unpack <- function(par) {
    v <- matrix(par[seq_len(j * j)], j, j)
    s <- par[j * j + seq_len(j)]
    len <- sqrt(rowSums(v^2))
    r <- sqrt(1 + s^2)
    list(v = v, s = s, len = len, r = r, y = v * (r / len))
  }
  fn <- function(par) {
    p <- unpack(par)
    sum(cs * tcrossprod(p$y))
  }
  gr <- function(par) {
    p <- unpack(par)
    g <- 2 * cs %*% p$y
    radial <- rowSums(g * p$v) / p$len
    gv <- (g - p$v * (radial / p$len)) * (p$r / p$len)
    c(gv, radial * p$s / p$r)
  }
  set.seed(seed)
  best <- NULL
  for (k in seq_len(starts)) {
    par <- c(rnorm(j * j), rnorm(j, sd = 0.3))
    for (pass in 1:3) {
      fit <- optim(par, fn, gr, method = "BFGS", control = list(maxit = 20000, reltol = 1e-15))
      par <- fit$par
    }
    if (is.null(best) || fit$value < best$value) best <- fit
  }
  y <- unpack(best$par)$y
  z <- tcrossprod(y)
  u <- diag(cv %*% z) / diag(z)
  list(max_unique = best$value * scale, glb = 1 - best$value * scale / sum(cv),
       unique = as.list(unname(u)), gradient = max(abs(gr(best$par))))
}

glb_values <- function(cv) {
  out <- list(dual = dual_glb(cv), glb_fa = unname(glb.fa(cv)$glb), rcsdp = NULL)
  if (has_rcsdp) {
    sdp <- glb.algebraic(cv)
    out$rcsdp <- list(glb = sdp$glb, unique = as.list(unname(diag(cv) - sdp$solution)),
                      status = sdp$status)
  }
  out
}

lambda5_prime <- function(cv) {
  off <- cv
  diag(off) <- 0
  n <- ncol(cv)
  1 - sum(diag(cv)) / sum(cv) + n / (n - 1) * 2 * sqrt(max(colSums(off^2))) / sum(cv)
}

case <- function(name, x) {
  complete <- !anyNA(x)
  cv <- cov(x, use = "pairwise")
  out <- list(name = name, items = colnames(x), data = if (complete) rows_of(x) else na_rows(x),
              mu = unname(unlist(tenberge(cv))), lambda5_prime = lambda5_prime(cv))
  if (complete) {
    gt <- suppressWarnings(suppressMessages(guttman(cor(x))))
    out$standardized <- list(lambda5 = gt$lambda.5, lambda5_prime = gt$lambda.5p,
                             mu = unname(unlist(gt$tenberge)))
  }
  listwise <- cov(x[complete.cases(x), , drop = FALSE])
  out$glb <- glb_values(listwise)
  if (!complete && min(eigen(cv, only.values = TRUE)$values) > 0) {
    out$glb_pairwise <- glb_values(cv)
  }
  out
}

matrix_case <- function(name, cv) {
  list(name = name, covariance = rows_of(cv), mu = unname(unlist(tenberge(cv))),
       lambda5_prime = lambda5_prime(cv), glb = glb_values(cv))
}

cont4 <- simulate_poly(200, c(0.8, 0.6, 0.7, 0.5), 0, 6901)
cont6 <- simulate_poly(250, cbind(c(0.7, 0.6, 0.5, 0.2, 0.1, 0.3), c(0.1, 0.2, 0.3, 0.6, 0.7, 0.5)),
                       0, 6902)
poly8 <- simulate_poly(500, c(0.8, 0.7, 0.6, 0.75, 0.5, 0.65, 0.4, 0.7), 5, 6903)
bin12 <- simulate_poly(600, rep(c(0.5, 0.7, 0.6), 4), 2, 6904)
two10 <- simulate_poly(300, cbind(rep(c(0.7, 0.1), each = 5), rep(c(0.2, 0.6), each = 5)), 4, 6905)
poly20 <- simulate_poly(400, cbind(seq(0.4, 0.8, length.out = 20), rep(c(0.3, -0.2), 10)), 4, 6906)
holed <- poly8
set.seed(6907)
holed[sample(length(holed), 0.05 * length(holed))] <- NA

# The example of psych's help page for glb.algebraic(): four subtests.
subtests <- matrix(c(215, 64, 33, 22, 64, 97, 57, 25, 33, 57, 103, 36, 22, 25, 36, 77), 4)
# One factor with unique variances: the minimum-trace solution is the unique variances when no
# loading exceeds the sum of the others, and is not when one does.
one_factor <- tcrossprod(c(0.8, 0.7, 0.6, 0.5, 0.4)) + diag(c(0.36, 0.51, 0.64, 0.75, 0.84))
dominant <- tcrossprod(c(1.5, 0.3, 0.2, 0.2)) + diag(c(0.4, 0.9, 0.9, 0.9))
symmetric <- matrix(0.4, 5, 5) + diag(0.6, 5)
negative <- matrix(c(1, -0.3, 0.2, -0.3, 1.5, 0.4, 0.2, 0.4, 2), 3)

cases <- list(case("cont4", cont4), case("cont6_two_factors", cont6), case("poly8", poly8),
              case("binary12", bin12), case("poly10_two_factors", two10),
              case("poly20", poly20), case("missing", holed))
matrices <- list(matrix_case("subtests", subtests), matrix_case("one_factor", one_factor),
                 matrix_case("dominant_loading", dominant),
                 matrix_case("compound_symmetric", symmetric), matrix_case("negative", negative))

meta <- list(case = "v69_reliability_glb", converged = TRUE, r = R.version.string,
             psych = as.character(packageVersion("psych")),
             rcsdp = if (has_rcsdp) as.character(packageVersion("Rcsdp")) else NULL)
out <- list(meta = meta, cases = cases, matrices = matrices)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v69_reliability_glb.json")
