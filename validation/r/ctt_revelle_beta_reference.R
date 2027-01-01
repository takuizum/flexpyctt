# Revelle's beta, the worst split-half coefficient (V64).
# Run from the repository root:  Rscript validation/r/ctt_revelle_beta_reference.R
# Writes tests/reference/v64_revelle_beta.json. CI does not run R; the JSON is committed.
#
# References (blox 0.0.2, Bauer 2026):
# - blox::bd.approx(R, search = "exhaustive") with blox::hc.beta(R, splits = ...): the split
#   with the smallest mean absolute between-set correlation over all 2^(p-1) - 1 splits and
#   its beta. This is the exact value that flexpyctt's exhaustive search must reproduce;
# - blox::bd.approx(R) (HC-SVD, the defaults: average linkage, q = 1, h.power = 2) with
#   hc.beta(): the heuristic value, an upper bound of beta.
#
# Known differences, recorded rather than hidden:
# - flexpyctt's HC-SVD search is written from the papers, not from blox: it also evaluates
#   the sparsity patterns of the intermediate iterations and then moves single items, so
#   the two heuristics can stop at different splits. The "designs" block holds both blox
#   values for every matrix so that the test can say which one reached the minimum;
# - with missing responses blox is given cov2cor(cov(x, use = "pairwise")), the matrix
#   flexpyctt uses (cor(x, use = "pairwise") scales each pair by its own variances).
suppressMessages({
  library(blox)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_rows <- function(m) lapply(seq_len(nrow(m)), function(i) {
  lapply(unname(m[i, ]), function(v) if (is.na(v)) NULL else v)
})

simulate_poly <- function(n, loadings, n_cat, seed) {
  set.seed(seed)
  k <- ncol(loadings)
  theta <- matrix(rnorm(n * k), n)
  j <- nrow(loadings)
  unique_sd <- sqrt(1 - rowSums(loadings^2))
  latent <- theta %*% t(loadings) + matrix(rnorm(n * j), n) * rep(unique_sd, each = n)
  cuts <- qnorm(seq_len(n_cat - 1) / n_cat)
  out <- matrix(findInterval(latent, cuts), n, j)
  colnames(out) <- paste0("x", seq_len(j))
  out
}

worst <- function(r, search) {
  bd <- if (search == "exhaustive") bd.approx(r, search = "exhaustive") else bd.approx(r)
  hb <- hc.beta(r, splits = bd, verbose = FALSE)
  list(beta = hb$betas, split = list(as.list(hb$A), as.list(hb$B)),
       n_candidates = bd$n.candidates)
}

symmetric <- function(r) {
  r <- (r + t(r)) / 2
  diag(r) <- 1
  r
}

case <- function(name, x) {
  r <- symmetric(cov2cor(cov(x, use = "pairwise")))
  p <- ncol(x)
  out <- list(name = name, items = colnames(x),
              data = if (anyNA(x)) na_rows(x) else rows_of(x),
              hcsvd = worst(r, "hcsvd"),
              between_correlation = NULL, mean_correlation = sum(abs(r)) / p^2)
  if (p <= 20) {
    out$exhaustive <- worst(r, "exhaustive")
    a <- unlist(out$exhaustive$split[[1]])
    b <- unlist(out$exhaustive$split[[2]])
    out$between_correlation <- mean(abs(r[a, b]))
  }
  out
}

# One general factor; two clusters of unequal size; three clusters with an odd number of
# items; a reverse-keyed item; missing responses; more items than can be enumerated.
general <- cbind(c(0.8, 0.7, 0.6, 0.75, 0.5, 0.65, 0.4, 0.7))
two <- cbind(c(rep(0.75, 4), rep(0.3, 6)), c(rep(0, 4), rep(0.65, 6)))
three <- cbind(rep(0.45, 11), c(rep(0.6, 4), rep(0, 7)), c(rep(0, 4), rep(0.55, 3), rep(0, 4)))
many <- cbind(rep(0.4, 30), c(rep(0.55, 12), rep(0, 18)), c(rep(0, 12), rep(0.5, 18)))

poly8 <- simulate_poly(500, general, 5, 6401)
two10 <- simulate_poly(400, two, 4, 6402)
three11 <- simulate_poly(450, three, 5, 6403)
reversed <- two10
reversed[, c(2, 7)] <- 3 - reversed[, c(2, 7)]
holed <- two10
set.seed(6404)
holed[sample(length(holed), 0.08 * length(holed))] <- NA
many30 <- simulate_poly(600, many, 5, 6405)

# Example 2.6 of Bauer (2026): beta is about 0.62.
example <- matrix(0.4, 6, 6)
example[1:3, 1:3] <- example[4:6, 4:6] <- matrix(c(1, 0.9, 0.8, 0.9, 1, 0.8, 0.8, 0.8, 1), 3)
dimnames(example) <- list(paste0("x", 1:6), paste0("x", 1:6))

# The two simulation designs of Bauer (2026, section 3.3), as correlation matrices: the
# heuristic against the exhaustive search.
design <- function(p, d, kind) {
  n <- 5 * p
  u <- qr.Q(qr(matrix(rnorm(n * 2), n)))
  if (kind == "A") {
    v <- matrix(0, p, 2)
    v[1:5, 1] <- runif(5, 0.2, 0.8)
    v[6:p, 2] <- runif(p - 5, 0.2, 0.8)
    v <- sweep(v, 2, sqrt(colSums(v^2)), "/")
  } else {
    f <- matrix(rnorm(p * 2), p)
    v <- eigen(f %*% t(f), symmetric = TRUE)$vectors[, 1:2]
  }
  x <- u %*% diag(d, 2) %*% t(v) + matrix(rnorm(n * p, 0, 0.5), n)
  r <- symmetric(cor(x))
  dimnames(r) <- list(paste0("x", seq_len(p)), paste0("x", seq_len(p)))
  r
}
set.seed(6406)
grid <- rbind(expand.grid(rep = 1:5, p = c(8, 11, 14), d = c(0.5, 1, 2), kind = "A"),
              expand.grid(rep = 1:5, p = c(8, 11, 14), d = c(1, 2, 4), kind = "B"))
designs <- lapply(seq_len(nrow(grid)), function(i) {
  r <- design(grid$p[i], grid$d[i], as.character(grid$kind[i]))
  list(kind = as.character(grid$kind[i]), d = grid$d[i], correlation = rows_of(r),
       exhaustive = worst(r, "exhaustive"), hcsvd = worst(r, "hcsvd"))
})

out <- list(
  meta = list(case = "v64_revelle_beta", converged = TRUE, r = R.version.string,
              blox = as.character(packageVersion("blox"))),
  cases = list(case("poly8", poly8), case("two10", two10), case("three11_odd", three11),
               case("reversed", reversed), case("missing", holed), case("many30", many30)),
  example = list(correlation = rows_of(example), exhaustive = worst(example, "exhaustive"),
                 hcsvd = worst(example, "hcsvd")),
  designs = designs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v64_revelle_beta.json")
