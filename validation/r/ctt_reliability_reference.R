# Lower bounds to reliability (V63): split-half coefficients for a given split and Guttman's
# lambda 1-6 with the best, worst and average split.
# Run from the repository root:  Rscript validation/r/ctt_reliability_reference.R
# Writes tests/reference/v63_reliability.json. CI does not run R; the JSON is committed.
#
# References:
# - psych::splitHalf(covar = TRUE, check.keys = FALSE, brute = TRUE): alpha (lambda 3),
#   lambda2, lambda6, maxrb (lambda 4), minrb, meanr and the two extreme splits;
# - psych::guttman() (deprecated in psych but still computed) for lambda 1 and 5. It works on
#   the correlation matrix, so the test feeds flexpyctt the standardized items;
# - a given split: cor() of the two half scores in base R, stepped up by hand.
#
# Known differences, recorded rather than hidden:
# - psych takes the absolute value of every split-half coefficient and by default reverses
#   items that load negatively (check.keys); flexpyctt does neither. The data here have
#   positive coefficients throughout and check.keys is off.
suppressMessages({
  library(psych)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_rows <- function(m) lapply(seq_len(nrow(m)), function(i) {
  lapply(unname(m[i, ]), function(v) if (is.na(v)) NULL else v)
})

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

split_stats <- function(x, first) {
  a <- rowSums(x[, first, drop = FALSE])
  b <- rowSums(x[, setdiff(colnames(x), first), drop = FALSE])
  r <- cor(a, b)
  list(first_half = as.list(first), correlation = r, spearman_brown = 2 * r / (1 + r),
       guttman = 4 * cov(a, b) / var(a + b))
}

case <- function(name, x, complete = !anyNA(x)) {
  sh <- suppressWarnings(splitHalf(x, covar = TRUE, check.keys = FALSE, brute = TRUE))
  cv <- cov(x, use = "pairwise")
  off <- cv
  diag(off) <- 0
  out <- list(
    name = name, items = colnames(x), data = if (complete) rows_of(x) else na_rows(x),
    lambda2 = sh$lambda2, lambda3 = sh$alpha, lambda4 = sh$maxrb, lambda6 = sh$lambda6,
    min_split_half = sh$minrb, mean_split_half = sh$meanr,
    max_split = lapply(unname(sh$maxAB), as.list), min_split = lapply(unname(sh$minAB), as.list),
    # lambda 1 and 5 from the definition, on the covariance matrix
    lambda1 = 1 - sum(diag(cv)) / sum(cv),
    lambda5 = 1 - sum(diag(cv)) / sum(cv) + 2 * sqrt(max(colSums(off^2))) / sum(cv)
  )
  if (complete) {
    gt <- suppressWarnings(suppressMessages(guttman(cor(x))))
    out$standardized <- list(lambda1 = gt$lambda.1, lambda2 = gt$lambda.2, lambda3 = gt$lambda.3,
                             lambda4 = gt$lambda.4, lambda5 = gt$lambda.5, lambda6 = gt$lambda.6)
    odd <- colnames(x)[seq(1, ncol(x), by = 2)]
    out$splits <- list(split_stats(x, odd), split_stats(x, colnames(x)[c(2, 3, ncol(x))]))
  }
  out
}

poly8 <- simulate_poly(500, c(0.8, 0.7, 0.6, 0.75, 0.5, 0.65, 0.4, 0.7), 5, 6301)
poly9 <- simulate_poly(350, seq(0.45, 0.85, length.out = 9), 4, 6302)
bin12 <- simulate_poly(600, rep(c(0.5, 0.7, 0.6), 4), 2, 6303)
holed <- poly8
set.seed(6304)
holed[sample(length(holed), 0.08 * length(holed))] <- NA

out <- list(
  meta = list(case = "v63_reliability", converged = TRUE, r = R.version.string,
              psych = as.character(packageVersion("psych"))),
  cases = list(case("poly8", poly8), case("poly9_odd", poly9), case("binary12", bin12),
               case("missing", holed))
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v63_reliability.json")
