# SIBTEST (V60): uniform DIF with the regression correction (Shealy & Stout, 1993), for 0 / 1
# and ordered items.
# Run from the repository root:  Rscript validation/r/ctt_dif_sibtest_reference.R
# Writes tests/reference/v60_dif_sibtest.json. CI does not run R; the JSON is committed.
#
# References: mirt::SIBTEST (the "SIBTEST" row; pk_focal, correction, Jmin) and
# difR::difSIBTEST (type = "udif": purification, anchors, p-value adjustment), which calls it.
#
# Known differences, recorded rather than hidden:
# - For a valid stratum whose neighbouring score has no respondent of one group, mirt computes
#   the slope of the regression correction with a mean of 0 for that group. flexpyctt leaves
#   such a stratum out. `empty_neighbour` marks the items where this happens; the tests compare
#   the other items, and the script stops if it happens in a purification case.
# - With anchor = ..., difSIBTEST() reports NA for the anchor items; the tests pass the
#   non-anchor items as items=.
# - Crossing SIBTEST (the "CSIBTEST" row) is not implemented in flexpyctt.
suppressMessages({
  library(mirt)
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

# Does a valid stratum have a neighbouring score without respondents of one group?
empty_neighbour <- function(y, group, item, match_set, ...) {
  d <- SIBTEST(y, group, suspect_set = item, match_set = match_set, focal_name = 1,
               details = TRUE, ...)
  x <- rowSums(y[, match_set, drop = FALSE])
  lev <- rownames(d)
  nf <- as.numeric(table(factor(x[group == 1], levels = lev)))
  nr <- as.numeric(table(factor(x[group != 1], levels = lev)))
  valid <- which(d$pkstar > 0)
  any(nf[c(valid - 1, valid + 1)] == 0 | nr[c(valid - 1, valid + 1)] == 0)
}

direct <- function(name, y, group, anchor = seq_len(ncol(y)), ...) {
  res <- lapply(seq_len(ncol(y)), function(i) {
    m <- setdiff(anchor, i)
    s <- as.data.frame(SIBTEST(y, group, suspect_set = i, match_set = m, focal_name = 1, ...))[1, ]
    c(s$beta, s$SE, s$X2, s$p, empty_neighbour(y, group, i, m, ...))
  })
  res <- do.call(rbind, res)
  list(name = name, beta = na_null(res[, 1]), se = na_null(res[, 2]), chi2 = na_null(res[, 3]),
       p = na_null(res[, 4]), empty_neighbour = res[, 5] == 1, options = list(...))
}

via_difr <- function(name, y, group, ...) {
  fit <- difSIBTEST(y, group, focal.name = 1, type = "udif", ...)
  args <- list(...)
  anchor <- if (is.null(args$anchor)) seq_len(ncol(y)) else args$anchor
  final <- if (isTRUE(fit$purification)) setdiff(seq_len(ncol(y)), which(flags_of(fit$DIFitems, ncol(y)))) else anchor
  for (a in list(anchor, final)) for (i in seq_len(ncol(y))) {
    if (empty_neighbour(y, group, i, setdiff(a, i))) stop("empty neighbour in ", name)
  }
  out <- list(
    name = name, beta = na_null(fit$Beta), se = na_null(fit$SE), chi2 = na_null(fit$X2),
    p = na_null(fit$p.value), flagged = flags_of(fit$DIFitems, ncol(y)),
    purify = fit$purification,
    p_adjust = if (is.null(args$p.adjust.method)) "none" else args$p.adjust.method
  )
  if (!is.null(fit$adjusted.p)) out$adj_p <- na_null(fit$adjusted.p)
  if (!is.null(args$anchor)) out$anchor <- as.list(colnames(y)[args$anchor])
  if (isTRUE(fit$purification)) {
    out$n_iter <- fit$nrPur
    out$converged <- fit$convergence
    if (!is.null(fit$difPur)) out$flag_history <- rows_of(fit$difPur == 1)
  }
  out
}

data(verbal)
verbal_items <- as.matrix(verbal[, 1:24])
verbal_group <- verbal$Gender  # focal = 1

simulate <- function(n_by_group, mu, a, b, b_shift, seed, ordinal = FALSE) {
  set.seed(seed)
  out <- NULL
  grp <- NULL
  for (g in seq_along(n_by_group)) {
    n <- n_by_group[g]
    theta <- rnorm(n, mu[g], 1)
    bg <- b + b_shift[[g]]
    eta <- outer(theta, bg, "-") * matrix(a, n, length(a), byrow = TRUE)
    if (ordinal) {
      u <- matrix(runif(n * length(a)), n)
      y <- (u < plogis(eta + 1)) + (u < plogis(eta)) + (u < plogis(eta - 1))
    } else {
      y <- (matrix(runif(n * length(a)), n) < plogis(eta)) * 1L
    }
    out <- rbind(out, y)
    grp <- c(grp, rep(g - 1L, n))
  }
  colnames(out) <- paste0("i", seq_along(a))
  list(y = out, group = grp)
}
J <- 20
a <- rep(c(1.0, 1.4, 0.8, 1.2, 1.6), 4)
b <- seq(-1.6, 1.6, length.out = J)
shift <- rep(0, J)
shift[c(3, 7, 15)] <- c(0.8, -0.7, 0.6)
sim <- simulate(c(2500, 2000), c(0, -0.5), a, b, list(rep(0, J), shift), 5001)
# Two respondents per group with every item wrong and two with every item right, so that the
# lowest and highest matching score hold both groups whatever the matching items are (see the
# first known difference).
with_ends <- function(d) {
  j <- ncol(d$y)
  ends <- rbind(matrix(0L, 4, j), matrix(max(d$y), 4, j))
  list(y = rbind(d$y, ends), group = c(d$group, rep(c(0L, 0L, 1L, 1L), 2)))
}
sim <- with_ends(sim)
J2 <- 10
shift2 <- rep(0, J2)
shift2[4] <- 0.6
ord <- simulate(c(1500, 1500), c(0, -0.4), rep(c(1.0, 1.3), 5), seq(-1, 1, length.out = J2),
                list(rep(0, J2), shift2), 5002, ordinal = TRUE)
ord <- with_ends(ord)

datasets <- list(
  list(name = "verbal", items = colnames(verbal_items), data = rows_of(verbal_items),
       group = verbal_group,
       direct = list(direct("default", verbal_items, verbal_group)), difr = list()),
  list(name = "sim", items = colnames(sim$y), data = rows_of(sim$y), group = sim$group,
       direct = list(
         direct("default", sim$y, sim$group),
         direct("focal_weights", sim$y, sim$group, pk_focal = TRUE),
         direct("no_correction", sim$y, sim$group, correction = FALSE),
         direct("min_count", sim$y, sim$group, Jmin = 20)
       ),
       difr = list(
         via_difr("default", sim$y, sim$group),
         via_difr("purify", sim$y, sim$group, purify = TRUE),
         via_difr("purify_holm", sim$y, sim$group, purify = TRUE, p.adjust.method = "holm"),
         via_difr("bh", sim$y, sim$group, p.adjust.method = "BH"),
         via_difr("anchor", sim$y, sim$group, anchor = c(1, 2, 4:6, 8:14))
       )),
  list(name = "ordinal", items = colnames(ord$y), data = rows_of(ord$y), group = ord$group,
       direct = list(
         direct("default", ord$y, ord$group),
         direct("focal_weights", ord$y, ord$group, pk_focal = TRUE)
       ), difr = list())
)

out <- list(
  meta = list(case = "v60_dif_sibtest", converged = TRUE, r = R.version.string,
              mirt = as.character(packageVersion("mirt")),
              difR = as.character(packageVersion("difR"))),
  datasets = datasets
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v60_dif_sibtest.json")
