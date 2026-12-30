# Standardized mean difference for ordered items (V62): SMD (Dorans & Schmitt, 1991) and its
# hypergeometric standard error (Zwick & Thayer, 1996).
# Run from the repository root:  Rscript validation/r/ctt_dif_smd_reference.R
# Writes tests/reference/v62_dif_smd.json. CI does not run R; the JSON is committed.
#
# References: no R package on hand implements the polytomous SMD, so it is computed here in
# base R from its definition, stratum by stratum (smd_direct). Two independent checks:
# - on 0 / 1 items the SMD is STD P-DIF with focal weights: difR::stdPDIF;
# - with a single stratum, (SMD / SE)^2 is Mantel's statistic, which is (N - 1) r^2 with r the
#   correlation between the item score and group membership (mantelhaen.test's linear-by-linear
#   case); the script stops if its own SE does not satisfy this.
suppressMessages({
  library(difR)
  library(jsonlite)
})

rows_of <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.list(m[i, ])))

smd_direct <- function(x, focal, score) {
  nf_all <- 0
  terms <- NULL
  for (s in sort(unique(score))) {
    at <- score == s
    xf <- x[at & focal]
    xr <- x[at & !focal]
    if (length(xf) == 0 || length(xr) == 0) next
    tot <- length(xf) + length(xr)
    xs <- c(xf, xr)
    var_f <- length(xf) * length(xr) / (tot^2 * (tot - 1)) * (tot * sum(xs^2) - sum(xs)^2)
    terms <- rbind(terms, c(length(xf), mean(xf) - mean(xr),
                            (1 / length(xf) + 1 / length(xr))^2 * var_f))
    nf_all <- nf_all + length(xf)
  }
  w <- terms[, 1] / nf_all
  c(smd = sum(w * terms[, 2]), se = sqrt(sum(w^2 * terms[, 3])))
}

table_for <- function(y, focal, anchor = seq_len(ncol(y)), tested = seq_len(ncol(y)),
                      matching = NULL) {
  res <- t(sapply(tested, function(j) {
    score <- if (is.null(matching)) rowSums(y[, union(anchor, j), drop = FALSE]) else matching
    smd_direct(y[, j], focal, score)
  }))
  z <- res[, "smd"] / res[, "se"]
  list(smd = unname(res[, "smd"]), se = unname(res[, "se"]), z = unname(z),
       p = unname(2 * pnorm(-abs(z))),
       effect_size = unname(res[, "smd"] / apply(y[, tested, drop = FALSE], 2, sd)))
}

# difR's rule: items with p < alpha leave the anchors until the flagged set repeats.
purify <- function(y, focal, alpha = 0.05, max_iter = 10) {
  j <- ncol(y)
  tab <- table_for(y, focal)
  flags <- tab$p < alpha
  history <- list(flags)
  n_iter <- 0
  converged <- TRUE
  anchors <- seq_len(j)
  if (any(flags)) {
    converged <- FALSE
    while (n_iter < max_iter) {
      n_iter <- n_iter + 1
      anchors <- which(!flags)
      tab <- table_for(y, focal, anchor = anchors)
      new <- tab$p < alpha
      history[[length(history) + 1]] <- new
      if (identical(new, flags)) {
        converged <- TRUE
        break
      }
      flags <- new
    }
  }
  c(tab, list(n_iter = n_iter, converged = converged, flag_history = history,
              anchor = as.list(colnames(y)[anchors])))
}

simulate_grm <- function(n_by_group, mu, shift, seed, n_items = 10) {
  set.seed(seed)
  out <- NULL
  grp <- NULL
  b <- seq(-1, 1, length.out = n_items)
  for (g in seq_along(n_by_group)) {
    n <- n_by_group[g]
    theta <- rnorm(n, mu[g], 1)
    eta <- 1.2 * outer(theta, b + (g == 2) * shift, "-")
    u <- matrix(runif(n * n_items), n)
    out <- rbind(out, (u < plogis(eta + 1.2)) + (u < plogis(eta)) + (u < plogis(eta - 1.2)))
    grp <- c(grp, rep(g - 1L, n))
  }
  colnames(out) <- paste0("q", seq_len(n_items))
  list(y = out, group = grp)
}
shift <- rep(0, 10)
shift[c(2, 7)] <- c(0.6, -0.5)
poly <- simulate_grm(c(900, 600), c(0, -0.4), shift, 6201)
focal <- poly$group == 1
set.seed(6202)
external <- round(rowSums(poly$y) / 3) + rbinom(nrow(poly$y), 1, 0.4)

# Single stratum: (SMD / SE)^2 = (N - 1) r^2.
one <- smd_direct(poly$y[, 2], focal, rep(0, nrow(poly$y)))
mantel_one <- (nrow(poly$y) - 1) * cor(poly$y[, 2], focal)^2
stopifnot(abs((one["smd"] / one["se"])^2 - mantel_one) < 1e-9 * mantel_one)

data(verbal)
verbal_items <- as.matrix(verbal[, 1:24])
verbal_std <- stdPDIF(verbal_items, verbal$Gender, stdWeight = "focal")$resStd
verbal_smd <- table_for(verbal_items, verbal$Gender == 1)
stopifnot(max(abs(verbal_smd$smd - verbal_std)) < 1e-12)

out <- list(
  meta = list(case = "v62_dif_smd", converged = TRUE, r = R.version.string,
              difR = as.character(packageVersion("difR"))),
  ordinal = list(
    items = colnames(poly$y), data = rows_of(poly$y), group = poly$group, matching = external,
    total = table_for(poly$y, focal),
    anchor = c(list(anchor = as.list(colnames(poly$y)[c(1, 3:6, 8:10)]),
                    tested = list("q2", "q7")),
               table_for(poly$y, focal, anchor = c(1, 3:6, 8:10), tested = c(2, 7))),
    external = table_for(poly$y, focal, matching = external),
    purify = purify(poly$y, focal),
    single_stratum = list(item = "q2", smd = unname(one["smd"]), se = unname(one["se"]),
                          mantel = mantel_one)
  ),
  verbal = list(
    items = colnames(verbal_items), data = rows_of(verbal_items), group = verbal$Gender,
    smd = verbal_smd$smd, se = verbal_smd$se, std_p_dif = verbal_std
  )
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v62_dif_smd.json")
