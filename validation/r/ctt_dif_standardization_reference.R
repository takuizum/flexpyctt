# Standardization DIF (V49): STD P-DIF (Dorans & Kulick, 1986) and the standardized odds ratio.
# Run from the repository root:  Rscript validation/r/ctt_dif_standardization_reference.R
# Writes tests/reference/v49_dif_standardization.json. CI does not run R; the JSON is committed.
#
# Reference: difR (difStd / stdPDIF): focal, reference and total weights, purification, user
# anchors and an external matching variable.
#
# Known differences, recorded rather than hidden:
# - With anchor = ..., difStd() reports NA for the anchor items; flexpyctt tests the items given
#   as items=, so the tests pass the non-anchor items there.
suppressMessages({
  library(difR)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_null <- function(x) lapply(unname(as.numeric(x)), function(v) if (is.na(v)) NULL else v)
flags_of <- function(difitems, n) {
  out <- rep(FALSE, n)
  if (!is.character(difitems)) out[difitems] <- TRUE
  out
}

data(verbal)
verbal_items <- as.matrix(verbal[, 1:24])
verbal_group <- verbal$Gender  # focal = 1

simulate_2pl <- function(n_by_group, mu, a, b, b_shift, seed) {
  set.seed(seed)
  out <- NULL
  grp <- NULL
  for (g in seq_along(n_by_group)) {
    n <- n_by_group[g]
    theta <- rnorm(n, mu[g], 1)
    bg <- b + b_shift[[g]]
    p <- plogis(outer(theta, bg, "-") * matrix(a, n, length(a), byrow = TRUE))
    out <- rbind(out, (matrix(runif(n * length(a)), n) < p) * 1L)
    grp <- c(grp, rep(g - 1L, n))
  }
  colnames(out) <- paste0("i", seq_along(a))
  list(y = out, group = grp)
}
J <- 20
a <- rep(c(1.0, 1.4, 0.8, 1.2, 1.6), 4)
b <- seq(-1.6, 1.6, length.out = J)
shift <- rep(0, J)
shift[c(3, 7, 15)] <- c(1.0, -0.9, 0.8)
sim <- simulate_2pl(c(900, 600), c(0, -0.5), a, b, list(rep(0, J), shift), 4901)
set.seed(4902)
external <- round(rowSums(sim$y) / 2) + rbinom(nrow(sim$y), 1, 0.3)

run <- function(name, y, group, ...) {
  fit <- difStd(y, group, focal.name = 1, ...)
  args <- list(...)
  out <- list(
    name = name,
    weights = fit$stdWeight,
    threshold = fit$thr,
    std_p_dif = na_null(fit$PDIF),
    odds_ratio = na_null(fit$stdAlpha),
    flagged = flags_of(fit$DIFitems, ncol(y)),
    purify = fit$purification
  )
  if (!is.null(args$anchor)) out$anchor <- as.list(colnames(y)[args$anchor])
  if (isTRUE(fit$purification)) {
    out$n_iter <- fit$nrPur
    out$converged <- fit$convergence
    if (!is.null(fit$difPur)) out$flag_history <- rows_of(fit$difPur == 1)
  }
  out
}

datasets <- list(
  list(
    name = "verbal", items = colnames(verbal_items), data = rows_of(verbal_items),
    group = verbal_group,
    cases = list(
      run("focal", verbal_items, verbal_group),
      run("reference", verbal_items, verbal_group, stdWeight = "reference"),
      run("total", verbal_items, verbal_group, stdWeight = "total"),
      run("purify", verbal_items, verbal_group, purify = TRUE),
      run("threshold", verbal_items, verbal_group, thrSTD = 0.05, purify = TRUE),
      run("anchor", verbal_items, verbal_group, anchor = 1:8)
    )
  ),
  list(
    name = "sim", items = colnames(sim$y), data = rows_of(sim$y), group = sim$group,
    matching = external,
    cases = list(
      run("focal", sim$y, sim$group),
      run("total", sim$y, sim$group, stdWeight = "total"),
      run("purify", sim$y, sim$group, purify = TRUE),
      run("purify_reference", sim$y, sim$group, purify = TRUE, stdWeight = "reference",
          thrSTD = 0.06),
      run("matching", sim$y, sim$group, match = external)
    )
  )
)

out <- list(
  meta = list(case = "v49_dif_standardization", converged = TRUE, r = R.version.string,
              difR = as.character(packageVersion("difR"))),
  datasets = datasets
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v49_dif_standardization.json")
