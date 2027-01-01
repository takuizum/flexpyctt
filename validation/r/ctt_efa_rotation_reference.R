# Factor rotations (DESIGN.md §5 and §10, V70).
# Run from the repository root:
#   Rscript validation/r/ctt_efa_rotation_reference.R
# Writes tests/reference/v70_efa_rotation.json. CI does not run R; the JSON is committed.
#
# Part 1, loading matrices (2-4 factors, 8-20 items, simple and cross-loaded):
#   GPArotation Varimax(), quartimax(), oblimin(gam = ), geominQ(delta = ), each with
#   normalize = FALSE / TRUE, from the identity start and the best of 20 random starts;
#   stats::varimax(eps = 1e-15); psych::Promax() and psych::kaiser(rotate = "Promax"); promax
#   written out in base R from a tightly converged varimax (psych's functions run varimax at its
#   default eps = 1e-5, which limits them to about 1e-5); stats::promax(), which normalizes in
#   its varimax step only and is recorded to show that it differs.
# Part 2, from data: psych::fa(fm = "minres", rotate = , n.rotations = 1) on three simulated
#   data sets.
#
# GPArotation's defaults (eps = 1e-5, maxit = 1000) are loose. Its line search compares
# criterion values, so it stalls near a projected gradient of 1e-8; each call below uses the
# smallest eps of 1e-9, ..., 1e-6 at which GPArotation reports convergence, and records it.
suppressMessages({
  library(GPArotation)
  library(psych)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))

tight <- function(fun, A, ..., maxit = 3000) {
  for (eps in c(1e-9, 1e-8, 1e-7, 1e-6)) {
    r <- suppressWarnings(fun(A, ..., eps = eps, maxit = maxit))
    if (isTRUE(r$convergence)) break
  }
  list(r = r, eps = eps)
}

gpa_case <- function(A, fun_name, normalize, extra = list(), label = list()) {
  fun <- get(fun_name, envir = asNamespace("GPArotation"))
  t <- do.call(tight, c(list(fun, A, normalize = normalize), extra))
  r <- t$r
  set.seed(7001)
  rs <- suppressWarnings(do.call(fun, c(list(A, normalize = normalize, eps = 1e-6,
                                              maxit = 2000, randomStarts = 20), extra)))
  phi <- if (is.null(r$Phi)) diag(ncol(A)) else r$Phi
  phi_rs <- if (is.null(rs$Phi)) diag(ncol(A)) else rs$Phi
  c(label, list(fun = fun_name, normalize = normalize, eps = t$eps,
                converged = isTRUE(r$convergence),
                loadings = rows_of(unclass(r$loadings)), phi = rows_of(phi),
                value = tail(r$Table[, 2], 1),
                random = list(loadings = rows_of(unclass(rs$loadings)), phi = rows_of(phi_rs),
                              value = tail(rs$Table[, 2], 1),
                              converged = isTRUE(rs$convergence))))
}

# Promax from its definition (Hendrickson & White, 1964): varimax, target V * |V|^(m - 1), least
# squares, columns scaled to unit factor variances. With normalize, both steps work on the rows
# divided by the root of their communality (Kaiser, 1958) and the rotation is applied to A.
promax_formula <- function(A, m, normalize) {
  W <- if (normalize) sqrt(rowSums(A^2)) else rep(1, nrow(A))
  An <- A / W
  v <- stats::varimax(An, normalize = FALSE, eps = 1e-15)
  V <- unclass(v$loadings)
  P <- V * abs(V)^(m - 1)
  U <- solve(crossprod(V), crossprod(V, P))
  d <- diag(solve(crossprod(U)))
  U <- U %*% diag(sqrt(d))
  M <- v$rotmat %*% U
  list(loadings = A %*% M, phi = solve(crossprod(M)))
}

matrix_case <- function(name, A) {
  out <- list(name = name, loadings = rows_of(A), gpa = list(), varimax = list(),
              promax = list())
  for (nz in c(FALSE, TRUE)) {
    add <- function(x) out$gpa[[length(out$gpa) + 1]] <<- x
    add(gpa_case(A, "Varimax", nz, label = list(method = "varimax")))
    add(gpa_case(A, "quartimax", nz, label = list(method = "quartimax")))
    add(gpa_case(A, "oblimin", nz, list(gam = 0), list(method = "oblimin", gamma = 0)))
    add(gpa_case(A, "oblimin", nz, list(gam = -0.5), list(method = "oblimin", gamma = -0.5)))
    add(gpa_case(A, "geominQ", nz, list(delta = 0.01), list(method = "geomin", epsilon = 0.01)))
    add(gpa_case(A, "geominQ", nz, list(delta = 0.05), list(method = "geomin", epsilon = 0.05)))
    v <- stats::varimax(A, normalize = nz, eps = 1e-15)
    out$varimax[[length(out$varimax) + 1]] <-
      list(normalize = nz, loadings = rows_of(unclass(v$loadings)), rotmat = rows_of(v$rotmat))
    for (m in c(4, 3)) {
      f <- promax_formula(A, m, nz)
      out$promax[[length(out$promax) + 1]] <-
        list(source = "formula", normalize = nz, power = m, loadings = rows_of(f$loadings),
             phi = rows_of(f$phi))
    }
  }
  for (m in c(4, 3)) {
    # psych's Promax() and kaiser() run varimax at its default eps = 1e-5.
    q <- psych::Promax(A, m = m)
    out$promax[[length(out$promax) + 1]] <-
      list(source = "psych::Promax", normalize = FALSE, power = m,
           loadings = rows_of(unclass(q$loadings)), phi = rows_of(q$Phi))
    kz <- psych::kaiser(A, rotate = "Promax", m = m, pro.m = m)
    out$promax[[length(out$promax) + 1]] <-
      list(source = "psych::kaiser", normalize = TRUE, power = m,
           loadings = rows_of(unclass(kz$loadings)), phi = rows_of(kz$Phi))
    # stats::promax() normalizes in its varimax step only: recorded to show the difference.
    s <- stats::promax(A, m = m)
    out$promax[[length(out$promax) + 1]] <-
      list(source = "stats::promax", normalize = TRUE, power = m,
           loadings = rows_of(unclass(s$loadings)), phi = rows_of(solve(crossprod(s$rotmat))))
  }
  out
}

# ------------------------------------------------------------------ loading matrices
set.seed(7000)
random_orthogonal <- function(k) qr.Q(qr(matrix(rnorm(k * k), k, k)))
simple <- function(p, k, lo, hi, noise) {
  A <- matrix(0, p, k)
  A[cbind(seq_len(p), (seq_len(p) - 1) %% k + 1)] <- runif(p, lo, hi)
  A + matrix(rnorm(p * k, 0, noise), p, k)
}
mats <- list()
mats$simple3 <- simple(12, 3, 0.5, 0.8, 0.04) %*% random_orthogonal(3)
A <- simple(8, 2, 0.5, 0.8, 0.03); A[c(3, 6), ] <- A[c(3, 6), ] + c(0.35, 0.3)
mats$cross2 <- A %*% random_orthogonal(2)
A <- simple(20, 4, 0.4, 0.8, 0.05)
A[c(2, 7, 11, 16, 19), ] <- A[c(2, 7, 11, 16, 19), ] + matrix(runif(20, 0.15, 0.4), 5, 4)
mats$cross4 <- A %*% random_orthogonal(4)
mats$simple4 <- simple(16, 4, 0.45, 0.85, 0.03) %*% random_orthogonal(4)
# A general factor plus two group factors: complex rows, strongly correlated oblique factors.
A <- cbind(runif(10, 0.4, 0.7), c(runif(5, 0.3, 0.6), rep(0, 5)), c(rep(0, 5), runif(5, 0.3, 0.6)))
mats$general3 <- A + matrix(rnorm(30, 0, 0.04), 10, 3)
mats$complex3 <- matrix(runif(27, -0.2, 0.7), 9, 3)
# A matrix whose geomin criterion has local minima: the identity start ends at 0.4332, the best
# of many random starts at 0.4228 (found by a search over random matrices).
mats$local3 <- matrix(c(
  0, -0.18, 0,
  0.57, 0, 0,
  0.19, 0.24, 0.65,
  0.13, 0, 0,
  0, 0.27, 0,
  0, 0, 0.62,
  0.76, 0.56, 0,
  0.73, 0.12, 0.08,
  -0.27, 0.2, -0.24,
  -0.06, 0.15, 0), 10, 3, byrow = TRUE)

matrix_cases <- lapply(names(mats), function(n) matrix_case(n, mats[[n]]))

# ------------------------------------------------------------------ from data (psych::fa)
sim_data <- function(L, Phi, n, seed, cuts = NULL) {
  set.seed(seed)
  S <- L %*% Phi %*% t(L)
  diag(S) <- 1
  X <- MASS::mvrnorm(n, rep(0, nrow(L)), S)
  if (!is.null(cuts)) X <- apply(X, 2, function(x) as.numeric(cut(x, c(-Inf, cuts, Inf))) - 1)
  colnames(X) <- paste0("x", seq_len(ncol(X)))
  X
}
phi_of <- function(k, r) { P <- matrix(r, k, k); diag(P) <- 1; P }
set.seed(7002)
datasets <- list(
  list(name = "cont_3f", k = 3,
       X = sim_data(simple(12, 3, 0.5, 0.8, 0.05), phi_of(3, 0.35), 500, 7003)),
  list(name = "ord_2f", k = 2,
       X = sim_data(simple(8, 2, 0.5, 0.8, 0.05), phi_of(2, 0.45), 400, 7004,
                    cuts = c(-0.8, 0, 0.9))),
  list(name = "cont_4f", k = 4,
       X = sim_data(simple(16, 4, 0.45, 0.8, 0.08), phi_of(4, 0.3), 700, 7005))
)
fa_rotations <- c("varimax", "quartimax", "oblimin", "geominQ", "promax", "Promax")
fa_cases <- lapply(datasets, function(d) {
  R <- cor(d$X)
  fits <- lapply(fa_rotations, function(rot) {
    # psych passes eps and maxit on to GPArotation and stats::varimax(); its Promax ("Promax",
    # and "promax", which is Promax with Kaiser normalization) does not take them.
    f <- if (rot %in% c("promax", "Promax")) {
      suppressWarnings(psych::fa(R, d$k, fm = "minres", rotate = rot, n.rotations = 1))
    } else {
      suppressWarnings(psych::fa(R, d$k, fm = "minres", rotate = rot, n.rotations = 1,
                                 eps = 1e-8, maxit = 5000))
    }
    phi <- if (is.null(f$Phi)) diag(d$k) else f$Phi
    list(rotate = rot, loadings = rows_of(unclass(f$loadings)), phi = rows_of(phi))
  })
  # The rotations again with every step converged, from psych's unrotated solution: psych's
  # rotate = "varimax" calls stats::varimax() at its default eps = 1e-5, which leaves errors
  # of up to 4e-3 in a loading.
  A <- unclass(psych::fa(R, d$k, fm = "minres", rotate = "none")$loadings)
  v <- stats::varimax(A, normalize = TRUE, eps = 1e-15)
  o <- tight(GPArotation::oblimin, A)
  list(name = d$name, n_factors = d$k, n = nrow(d$X),
       correlation = rows_of(R), fits = fits, unrotated = rows_of(A),
       varimax_tight = rows_of(unclass(v$loadings)),
       oblimin_tight = list(eps = o$eps, loadings = rows_of(unclass(o$r$loadings)),
                            phi = rows_of(o$r$Phi)))
})

out <- list(
  meta = list(case = "V70", converged = TRUE, r = R.version.string,
              gparotation = as.character(packageVersion("GPArotation")),
              psych = as.character(packageVersion("psych"))),
  matrices = matrix_cases,
  fa = fa_cases
)
dir.create(file.path("tests", "reference"), showWarnings = FALSE, recursive = TRUE)
write_json(out, file.path("tests", "reference", "v70_efa_rotation.json"), digits = NA,
           auto_unbox = TRUE)
for (m in matrix_cases) {
  eps <- sapply(m$gpa, function(g) g$eps)
  cat(sprintf("%-10s eps: %s\n", m$name, paste(format(eps, scientific = TRUE), collapse = " ")))
}
cat("wrote tests/reference/v70_efa_rotation.json\n")
