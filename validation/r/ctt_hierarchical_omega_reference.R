# Schmid-Leiman transformation, hierarchical omega and omega total (DESIGN.md §12 and §10, V71).
# Run from the repository root:
#   Rscript validation/r/ctt_hierarchical_omega_reference.R
# Writes tests/reference/v71_hierarchical_omega.json. CI does not run R; the JSON is committed.
#
# Three references per data set:
#   "psych":  psych::omega(R, nfactors = k, fm = "minres", rotate = "oblimin",
#             n.rotations = 1), end to end. psych rotates with GPArotation's default
#             eps = 1e-5 (omega() does not pass eps on), which limits this comparison.
#   "tight":  the same steps with every stage converged: psych::fa(rotate = "none"),
#             GPArotation::oblimin() at the smallest eps that converges, psych::fa(Phi, 1) for
#             the second-order factor, and the coefficients written out in base R.
#   "from_solution": psych::omega(m = F, Phi = Phi) on the tightly rotated solution, which
#             checks the Schmid-Leiman step and the coefficients apart from the extraction and
#             the rotation. With a pattern matrix psych takes the total variance from the
#             model-implied matrix F Phi F' with a unit diagonal.
suppressMessages({
  library(psych)
  library(GPArotation)
  library(lavaan)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
quiet <- function(expr) {
  out <- NULL
  invisible(capture.output(out <- suppressWarnings(suppressMessages(expr))))
  out
}

omega_out <- function(om, k) {
  # With one factor psych returns the two coefficients only ("omega_h is not meaningful").
  if (k == 1) return(list(omega_h = om$omega_h, omega_total = om$omega.tot))
  sl <- unclass(om$schmid$sl)
  list(omega_h = om$omega_h, omega_total = om$omega.tot, ecv = om$ECV,
       general = unname(sl[, 1]), group = rows_of(sl[, 1 + seq_len(k), drop = FALSE]),
       h2 = unname(sl[, "h2"]), u2 = unname(sl[, "u2"]), p2 = unname(sl[, "p2"]),
       gloading = unname(as.numeric(unlist(om$schmid$gloading))[seq_len(k)]),
       phi = rows_of(om$schmid$phi), key = unname(as.numeric(om$key)),
       group_table = rows_of(as.matrix(om$omega.group)[-1, , drop = FALSE]),
       general_row = unname(as.numeric(as.matrix(om$omega.group)[1, ])))
}

tight_oblique <- function(A, fun = GPArotation::oblimin, ...) {
  for (eps in c(1e-9, 1e-8, 1e-7, 1e-6)) {
    r <- suppressWarnings(fun(A, eps = eps, maxit = 5000, ...))
    if (isTRUE(r$convergence)) break
  }
  list(loadings = unclass(r$loadings), phi = r$Phi, eps = eps)
}

# The coefficients from their definitions, for a pattern F, factor correlations Phi, second-order
# loadings gam and a correlation matrix R.
coefficients_of <- function(Fo, Phi, gam, R) {
  g <- as.numeric(Fo %*% gam)
  grp <- Fo %*% diag(sqrt(1 - gam^2), length(gam))
  s <- ifelse(g < 0, -1, 1)
  V <- sum(R * outer(s, s))
  u2 <- 1 - diag(Fo %*% Phi %*% t(Fo))
  list(omega_h = sum(s * g)^2 / V, omega_total = 1 - sum(u2) / V,
       ecv = sum(g^2) / (sum(g^2) + sum(grp^2)), general = g, group = rows_of(grp),
       u2 = unname(u2), key = s)
}

tight_case <- function(R, k, fm = "minres") {
  f <- quiet(psych::fa(R, k, rotate = "none", fm = fm))
  rot <- tight_oblique(unclass(f$loadings))
  gam <- if (k >= 3) as.numeric(quiet(psych::fa(rot$phi, 1, fm = "minres"))$loadings[, 1])
         else rep(sqrt(abs(rot$phi[1, 2])), 2) * c(1, sign(rot$phi[1, 2]))
  Fo <- rot$loadings
  # The sign of the general factor: its loadings sum to a non-negative number.
  if (sum(Fo %*% gam) < 0) gam <- -gam
  dimnames(Fo) <- list(rownames(R), paste0("F", seq_len(k)))
  Phi <- rot$phi
  dimnames(Phi) <- list(colnames(Fo), colnames(Fo))
  from <- omega_out(quiet(psych::omega(Fo, Phi = Phi, nfactors = k, plot = FALSE)), k)
  implied <- Fo %*% Phi %*% t(Fo)
  diag(implied) <- 1
  list(eps = rot$eps, pattern = rows_of(Fo), phi = rows_of(Phi), gamma = gam,
       direct = coefficients_of(Fo, Phi, gam, R), from_solution = from,
       implied = rows_of(implied))
}

# `data` names the data set (in `datasets` of the JSON) that the test passes to
# hierarchical_omega(); without it the test works from the correlation matrix.
data_case <- function(name, X, k, R = NULL, kind = "pearson", with_tight = TRUE, data = NULL) {
  if (is.null(R)) R <- cor(X, use = "pairwise")
  dimnames(R) <- list(colnames(X), colnames(X))
  om <- quiet(psych::omega(R, nfactors = k, fm = "minres", rotate = "oblimin", n.rotations = 1,
                           plot = FALSE))
  out <- list(name = name, n_factors = k, correlation_kind = kind, data = data,
              n = nrow(X), correlation = rows_of(R), psych = omega_out(om, k))
  if (with_tight) out$tight <- tight_case(R, k)
  out
}

# ------------------------------------------------------------------ simulated data
# Higher-order structure: item j loads lam_j on its group factor; the group factors load gam on
# a general factor.
simulate <- function(n, per_group, k, gam, lam_range, seed, cuts = NULL) {
  set.seed(seed)
  p <- per_group * k
  g <- rnorm(n)
  factors <- sapply(seq_len(k), function(r) gam[r] * g + sqrt(1 - gam[r]^2) * rnorm(n))
  lam <- runif(p, lam_range[1], lam_range[2])
  X <- sapply(seq_len(p), function(j) {
    lam[j] * factors[, (j - 1) %/% per_group + 1] + sqrt(1 - lam[j]^2) * rnorm(n)
  })
  # Continuous scores are rounded so that the JSON holds exactly the data analysed.
  X <- if (is.null(cuts)) round(X, 3)
       else apply(X, 2, function(x) as.numeric(cut(x, c(-Inf, cuts, Inf))) - 1)
  colnames(X) <- paste0("x", seq_len(p))
  X
}

cont3 <- simulate(600, 4, 3, c(0.7, 0.75, 0.65), c(0.5, 0.8), 7101)
ord3 <- simulate(500, 3, 3, c(0.7, 0.6, 0.75), c(0.55, 0.85), 7102, cuts = c(-1, -0.2, 0.5, 1.2))
cont4 <- simulate(800, 4, 4, c(0.7, 0.6, 0.65, 0.75), c(0.5, 0.8), 7103)
cont5 <- simulate(900, 4, 5, c(0.6, 0.7, 0.65, 0.55, 0.75), c(0.5, 0.8), 7104)
weak3 <- simulate(500, 4, 3, c(0.3, 0.25, 0.35), c(0.5, 0.8), 7105)
reversed3 <- cont3
reversed3[, c(3, 10)] <- -reversed3[, c(3, 10)]
set.seed(7106)
missing_cells <- which(matrix(runif(length(cont3)) < 0.05, nrow(cont3)), arr.ind = TRUE)
missing3 <- cont3
missing3[missing_cells] <- NA
bin4 <- simulate(700, 4, 4, c(0.7, 0.65, 0.7, 0.6), c(0.6, 0.85), 7107, cuts = 0.2)

ord_frame <- as.data.frame(ord3)
poly3 <- unclass(lavaan::lavCor(ord_frame, ordered = names(ord_frame)))
bin_frame <- as.data.frame(bin4)
tetra4 <- unclass(lavaan::lavCor(bin_frame, ordered = names(bin_frame)))

cases <- list(
  data_case("cont_3g", cont3, 3, data = "cont3"),
  data_case("ord_3g_pearson", ord3, 3, data = "ord3"),
  data_case("ord_3g_polychoric", ord3, 3, R = poly3, kind = "polychoric", data = "ord3"),
  data_case("cont_4g", cont4, 4),
  data_case("cont_5g", cont5, 5),
  data_case("weak_3g", weak3, 3),
  data_case("reversed_3g", reversed3, 3, data = "reversed3"),
  data_case("missing_3g", missing3, 3, data = "missing3"),
  data_case("bin_4g_tetrachoric", bin4, 4, R = tetra4, kind = "polychoric", data = "bin4"),
  data_case("cont_3g_two_factors", cont3, 2, data = "cont3"),
  data_case("cont_3g_one_factor", cont3, 1, with_tight = FALSE, data = "cont3")
)

# Other rotations and the ML estimator, end to end, on the first data set.
R3 <- cor(cont3)
variants <- list(
  list(name = "geomin", rotation = "geomin", method = "uls", normalize = FALSE,
       psych = omega_out(quiet(psych::omega(R3, 3, rotate = "geominQ", n.rotations = 1,
                                            plot = FALSE)), 3)),
  list(name = "promax_psych", rotation = "promax", method = "uls", normalize = FALSE,
       psych = omega_out(quiet(psych::omega(R3, 3, rotate = "Promax", plot = FALSE)), 3)),
  list(name = "promax_stats", rotation = "promax", method = "uls", normalize = TRUE,
       psych = omega_out(quiet(psych::omega(R3, 3, rotate = "promax", plot = FALSE)), 3)),
  list(name = "ml", rotation = "oblimin", method = "ml", normalize = FALSE,
       psych = omega_out(quiet(psych::omega(R3, 3, fm = "ml", n.rotations = 1,
                                            plot = FALSE)), 3))
)

# ------------------------------------------------------------------ given solutions
solution_case <- function(name, Fo, Phi) {
  k <- ncol(Fo)
  dimnames(Fo) <- list(paste0("v", seq_len(nrow(Fo))), paste0("F", seq_len(k)))
  dimnames(Phi) <- list(colnames(Fo), colnames(Fo))
  implied <- Fo %*% Phi %*% t(Fo)
  diag(implied) <- 1
  list(name = name, pattern = rows_of(Fo), phi = rows_of(Phi), implied = rows_of(implied),
       psych = omega_out(quiet(psych::omega(Fo, Phi = Phi, nfactors = k, plot = FALSE)), k))
}
two <- cbind(c(0.7, 0.6, 0.5, 0.6, 0, 0, 0, 0), c(0, 0, 0, 0, 0.6, 0.7, 0.5, 0.6))
three <- cbind(c(0.7, 0.6, 0.5, 0.1, 0, 0, 0, 0.1, 0), c(0, 0.1, 0, 0.6, 0.7, 0.5, 0, 0, 0.1),
               c(0.1, 0, 0, 0, 0, 0.1, 0.6, 0.5, 0.7))
solutions <- list(
  solution_case("two_positive", two, matrix(c(1, 0.4, 0.4, 1), 2)),
  solution_case("two_negative", two, matrix(c(1, -0.4, -0.4, 1), 2)),
  # phi12 * phi13 / phi23 = 1.28: the second-order loading of the first factor is at its bound.
  solution_case("heywood", three, matrix(c(1, 0.8, 0.8, 0.8, 1, 0.5, 0.8, 0.5, 1), 3)),
  solution_case("three", three, matrix(c(1, 0.5, 0.4, 0.5, 1, 0.3, 0.4, 0.3, 1), 3))
)

out <- list(
  meta = list(case = "V71", converged = TRUE, r = R.version.string,
              psych = as.character(packageVersion("psych")),
              gparotation = as.character(packageVersion("GPArotation")),
              lavaan = as.character(packageVersion("lavaan"))),
  # reversed3 is cont3 with columns 3 and 10 negated; missing3 is cont3 without missing_cells
  # (1-based row and column).
  datasets = list(cont3 = rows_of(cont3), ord3 = rows_of(ord3), bin4 = rows_of(bin4)),
  reversed_columns = c(3, 10), missing_cells = rows_of(unname(missing_cells)),
  cases = cases, variants = variants, solutions = solutions
)
write_json(out, file.path("tests", "reference", "v71_hierarchical_omega.json"), digits = NA,
           auto_unbox = TRUE, na = "null")
for (cs in cases) {
  cat(sprintf("%-22s omega_h %.6f omega_t %.6f ecv %.6f%s\n", cs$name, cs$psych$omega_h,
              cs$psych$omega_total, cs$psych$ecv,
              if (is.null(cs$tight)) "" else sprintf("  tight omega_h %.6f (eps %g)",
                                                     cs$tight$direct$omega_h, cs$tight$eps)))
}
cat("wrote tests/reference/v71_hierarchical_omega.json\n")
