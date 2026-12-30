# Conditional standard errors of measurement (V48): Lord, Keats, ANOVA (Feldt, Steffen & Gupta),
# Feldt-Qualls, Mollenkopf-Feldt and Thorndike, and the score +/- z CSEM band.
# Run from the repository root:
#   Rscript validation/r/ctt_conditional_sem_reference.R
# Writes tests/reference/v48_conditional_sem.json. CI does not run R; the JSON is committed.
#
# Reference: csemTools 0.2.1 (csemBinom, csemFSG, csemFeldtQualls, csemMF, csemThorndike,
# kr20, kr21), with
# digits = 12 so its rounding does not limit the comparison.
#
# Known differences, recorded rather than hidden:
# - csemFSG and csemFeldtQualls omit total scores with a single respondent. flexpyctt reports
#   NaN ("anova") or the single respondent's estimate ("feldt_qualls") there; the tests compare
#   the scores csemTools reports, and the Feldt-Qualls estimate at the other scores is computed
#   below in base R from its definition.
# - csemTools cuts its band off at the lowest and highest observed total score; flexpyctt does
#   not, and the tests cut flexpyctt's band off the same way before comparing.
# - csemTools warns when a part has one item or the parts are given by hand; the warnings are
#   about stability, not the formula, and are suppressed.
suppressMessages({
  library(csemTools)
  library(jsonlite)
})

DIGITS <- 12

simulate_binary <- function(n, n_items, seed) {
  set.seed(seed)
  theta <- rnorm(n)
  a <- runif(n_items, 0.6, 1.8)
  b <- seq(-1.5, 1.5, length.out = n_items)
  x <- sapply(seq_len(n_items), function(j) as.integer(runif(n) < plogis(a[j] * (theta - b[j]))))
  colnames(x) <- paste0("i", seq_len(n_items))
  x
}

simulate_ordinal <- function(n, n_items, seed) {
  set.seed(seed)
  theta <- rnorm(n)
  x <- sapply(seq_len(n_items), function(j) {
    y <- 1.2 * theta + rnorm(n) + (j - n_items / 2) / n_items
    as.integer(cut(y, c(-Inf, -1, 0, 1, Inf))) - 1L
  })
  colnames(x) <- paste0("i", seq_len(n_items))
  x
}

rows <- function(m) lapply(seq_len(nrow(m)), function(i) as.list(unname(m[i, ])))
table_of <- function(df, col) {
  out <- list(score = df$score, n = df$n, csem = df[[col]])
  if (!is.null(df$lwr.ci)) {
    out$lower <- df$lwr.ci
    out$upper <- df$upr.ci
  }
  out
}

# Feldt-Qualls estimate at every observed score, from its definition.
feldt_qualls_base <- function(x, parts) {
  ps <- sapply(parts, function(cols) rowSums(x[, cols, drop = FALSE]))
  k <- ncol(ps)
  dev <- sweep(ps, 2, colMeans(ps))
  dev <- dev - rowMeans(dev)
  y <- k / (k - 1) * rowSums(dev^2)
  total <- rowSums(x)
  s <- sort(unique(total))
  list(score = s, n = as.integer(table(total)), csem = sqrt(as.numeric(tapply(y, total, mean))))
}

part_case <- function(x, parts, degrees) {
  fq <- suppressWarnings(csemFeldtQualls(x, part_items = parts, digits = DIGITS))$CSEM
  thorndike <- NULL
  if (length(parts) == 2) {
    th <- csemThorndike(x[, parts[[1]]], x[, parts[[2]]], ci = TRUE, conf.level = 0.9,
                        digits = DIGITS)$CSEM
    thorndike <- table_of(th, "CSEM")
  }
  list(
    parts = lapply(parts, function(p) as.list(p - 1L)),
    thorndike = thorndike,
    feldt_qualls = table_of(fq, "CSEM"),
    feldt_qualls_base = feldt_qualls_base(x, parts),
    mollenkopf = lapply(degrees, function(d) {
      mf <- suppressWarnings(csemMF(x, part_items = parts, degree = d, digits = DIGITS))$CSEM
      list(degree = d, table = table_of(mf, "CSEM.smooth"))
    })
  )
}

build_case <- function(name, x, binary, part_sets) {
  out <- list(
    name = name, items = colnames(x), scores = rows(x),
    anova = table_of(csemFSG(x, ci = TRUE, conf.level = 0.9, digits = DIGITS)$CSEM, "CSEM"),
    total_range = range(rowSums(x)),
    parts = lapply(part_sets, function(p) part_case(x, p, c(2, 3)))
  )
  if (binary) {
    j <- ncol(x)
    lord <- suppressMessages(csemBinom("dich", nitems = j, csem.method = "Lord", digits = DIGITS))
    keats <- suppressMessages(csemBinom("dich", nitems = j, csem.method = "LordKeats", data = x,
                                        digits = DIGITS, rho.report = TRUE))
    out$lord <- list(score = lord$raw.score, csem = lord$binom.CSEM)
    out$keats <- list(score = keats$csem_table$raw.score, csem = keats$csem_table$binom.CSEM,
                      kr20 = keats$rho$KR20, kr21 = keats$rho$KR21)
  }
  out
}

singles <- function(j) as.list(seq_len(j))
bin <- simulate_binary(400, 12, 20261230)
ord <- simulate_ordinal(300, 8, 20261231)
cases <- list(
  build_case("binary", bin, TRUE, list(
    singles(12), list(seq(1, 12, 2), seq(2, 12, 2)), list(1:4, 5:8, 9:12)
  )),
  build_case("ordinal", ord, FALSE, list(singles(8), list(c(1, 4, 5, 8), c(2, 3, 6, 7))))
)

out <- list(
  meta = list(case = "v48_conditional_sem", converged = TRUE,
              r = R.version.string, csemTools = as.character(packageVersion("csemTools"))),
  cases = cases
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           "tests/reference/v48_conditional_sem.json")
