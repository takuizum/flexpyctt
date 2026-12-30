# Angoff's delta plot (V61): delta scores, the major axis, perpendicular distances, fixed and
# normal thresholds, and purification (IPP1, IPP2, IPP3).
# Run from the repository root:  Rscript validation/r/ctt_dif_delta_plot_reference.R
# Writes tests/reference/v61_dif_delta_plot.json. CI does not run R; the JSON is committed.
#
# Reference: deltaPlotR::deltaPlot (which difR::difTID calls), with extreme = "constraint".
#
# Known differences, recorded rather than hidden:
# - deltaPlot() counts the first fit in nrIter and stops when the count would exceed maxIter;
#   flexpyctt counts purification iterations only, so nrIter = n_iter + 1 and
#   maxIter = max_iter + 1.
suppressMessages({
  library(deltaPlotR)
  library(difR)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))
na_rows <- function(m) lapply(seq_len(nrow(m)), function(i) {
  lapply(unname(m[i, ]), function(v) if (is.na(v)) NULL else v)
})
flags_of <- function(difitems, n) {
  out <- rep(FALSE, n)
  if (!is.character(difitems)) out[difitems] <- TRUE
  out
}

run <- function(name, y, group, ...) {
  fit <- deltaPlot(cbind(Group = group, y), type = "response", group = 1, focal.name = 1, ...)
  pars <- matrix(fit$axis.par, ncol = 2)
  dist <- as.matrix(fit$Dist)
  out <- list(
    name = name, options = list(...),
    p_reference = fit$Props[, 1], p_focal = fit$Props[, 2],
    delta_reference = fit$Deltas[, 1], delta_focal = fit$Deltas[, 2],
    distance = dist[, ncol(dist)],
    intercept = pars[nrow(pars), 1], slope = pars[nrow(pars), 2],
    threshold = fit$thr[length(fit$thr)],
    flagged = flags_of(fit$DIFitems, ncol(y))
  )
  if (isTRUE(fit$purify)) {
    out$n_steps <- fit$nrIter
    out$converged <- fit$convergence
    if (!is.null(fit$difPur)) {
      out$flag_history <- rows_of(matrix(fit$difPur == 1, ncol = ncol(y)))
      out$thresholds <- fit$thr
    }
  }
  out
}

data(verbal)
verbal_items <- as.matrix(verbal[, 1:24])
verbal_group <- verbal$Gender

set.seed(6101)
J <- 30
n <- c(700, 500)
b <- seq(-2, 2, length.out = J)
shift <- rep(0, J)
shift[c(4, 11, 19, 26)] <- c(1.0, -0.9, 0.8, 1.1)
sim <- NULL
grp <- NULL
for (g in 1:2) {
  theta <- rnorm(n[g], c(0, -0.4)[g], 1)
  bg <- b + (g == 2) * shift
  sim <- rbind(sim, (matrix(runif(n[g] * J), n[g]) < plogis(outer(theta, bg, "-"))) * 1L)
  grp <- c(grp, rep(g - 1L, n[g]))
}
colnames(sim) <- paste0("i", seq_len(J))
holed <- sim
holed[sample(length(holed), 0.05 * length(holed))] <- NA
extreme <- sim
extreme[grp == 1, 1] <- 1L   # a proportion of 1 in the focal group

datasets <- list(
  list(name = "verbal", items = colnames(verbal_items), data = rows_of(verbal_items),
       group = verbal_group,
       cases = list(
         run("normal", verbal_items, verbal_group),
         run("fixed", verbal_items, verbal_group, thr = 1.5),
         run("purify_ipp1", verbal_items, verbal_group, purify = TRUE),
         run("purify_ipp2", verbal_items, verbal_group, purify = TRUE, purType = "IPP2"),
         run("purify_ipp3", verbal_items, verbal_group, purify = TRUE, purType = "IPP3"),
         run("alpha", verbal_items, verbal_group, alpha = 0.2, purify = TRUE, purType = "IPP3")
       )),
  list(name = "sim", items = colnames(sim), data = rows_of(sim), group = grp,
       cases = list(
         run("normal", sim, grp),
         run("fixed", sim, grp, thr = 1.0, purify = TRUE),
         run("purify_ipp1", sim, grp, purify = TRUE),
         run("purify_ipp2", sim, grp, purify = TRUE, purType = "IPP2"),
         run("purify_ipp3", sim, grp, purify = TRUE, purType = "IPP3")
       )),
  list(name = "missing", items = colnames(holed), data = na_rows(holed), group = grp,
       cases = list(run("purify_ipp2", holed, grp, purify = TRUE, purType = "IPP2"))),
  list(name = "extreme", items = colnames(extreme), data = rows_of(extreme), group = grp,
       cases = list(
         run("normal", extreme, grp),
         run("range", extreme, grp, const.range = c(0.01, 0.99))
       ))
)

out <- list(
  meta = list(case = "v61_dif_delta_plot", converged = TRUE, r = R.version.string,
              deltaPlotR = as.character(packageVersion("deltaPlotR"))),
  datasets = datasets
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v61_dif_delta_plot.json")
