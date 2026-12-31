# Conditional standard errors of measurement, additions (V68): Lord's compound binomial
# (strong true score) model, the bootstrap over items, and the CSEM of scale scores.
# Run from the repository root:
#   Rscript validation/r/ctt_conditional_sem_extra_reference.R
# Writes tests/reference/v68_conditional_sem_extra.json. CI does not run R; the JSON is committed.
#
# References
# - Base R, written from the formulas of docs/DESIGN.md section 11 and independent of the Python
#   code: the two-term compound binomial distribution by enumeration, Lord's k as the root of
#   the condition that defines it, the closed-form limit of the bootstrap, a stratified
#   bootstrap, the binomial scale-score procedure by enumeration, the slope of a conversion.
# - csemTools 0.2.1 (CRAN): csemBoots() and scaleCSEM(method = "approx"); csemStrong() is
#   recorded only to document that it differs.
# - betafunctions 2.0.0 (CRAN): Lords.k() and dcBinom(), for the compound binomial model.
#   Lords.k() uses the variance of the total with divisor N - 1 and flexpyctt the divisor N
#   (for which the KR-20 property is exact); both values are recorded.
# Neither package is in the system library: install them into a private library and point
# R_LIBS at it, e.g.
#     R_LIBS=~/.local/share/flexpyctt/rlib Rscript validation/r/ctt_conditional_sem_extra_reference.R
#   Without a package the script keeps its values of the existing JSON (or writes null, and
#   the tests that need them are skipped) and regenerates everything else.
suppressMessages(library(jsonlite))

OUT <- "tests/reference/v68_conditional_sem_extra.json"
HAVE <- requireNamespace("csemTools", quietly = TRUE)
if (HAVE) suppressMessages(library(csemTools))
HAVE_BETA <- requireNamespace("betafunctions", quietly = TRUE)
OLD <- if (file.exists(OUT)) fromJSON(OUT, simplifyVector = FALSE) else NULL
DIGITS <- 12
N_BOOT <- 20000

# A package's value, or the one already in the JSON when the package is absent.
from_package <- function(have, path, expr) {
  if (have) return(suppressWarnings(suppressMessages(expr)))
  value <- OLD
  for (key in path) value <- if (is.null(value)) NULL else value[[key]]
  value
}
from_csemtools <- function(path, expr) from_package(HAVE, path, expr)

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
by_score <- function(y, total) as.numeric(tapply(y, total, mean))
named <- function(keys, f) setNames(lapply(keys, f), sapply(keys, function(k) {
  if (is.null(k)) "default" else as.character(k)
}))

# ---------------------------------------------------------------- compound binomial
# Lord's two-term approximation of the compound binomial distribution at true proportion zeta.
two_term <- function(n_items, zeta, k) {
  x <- 0:n_items
  b2 <- function(v) ifelse(v >= 0 & v <= n_items - 2, dbinom(v, n_items - 2, zeta), 0)
  dbinom(x, n_items, zeta) - k * zeta * (1 - zeta) * (b2(x) - 2 * b2(x - 1) + b2(x - 2))
}

compound_binomial <- function(x) {
  n_items <- ncol(x)
  total <- rowSums(x)
  scores <- 0:n_items
  zeta <- 0.37  # any value in (0, 1): the two ratios below do not depend on it
  # Enumerated moments of the model, per unit of zeta (1 - zeta).
  error_variance <- function(k) {
    h <- two_term(n_items, zeta, k)
    (sum(scores^2 * h) - sum(scores * h)^2) / (zeta * (1 - zeta))
  }
  mean_x_jx <- function(k) {
    sum(scores * (n_items - scores) * two_term(n_items, zeta, k)) / (zeta * (1 - zeta))
  }
  # KR-20 from the item variances (any common divisor).
  item_var <- apply(x, 2, var)
  kr20 <- n_items / (n_items - 1) * (1 - sum(item_var) / var(total))
  target <- mean((total - mean(total))^2) * (1 - kr20)
  # Mean error variance of the model: E[zeta (1 - zeta)] is identified by E[X (J - X)].
  model_error <- function(k) error_variance(k) * mean(total * (n_items - total)) / mean_x_jx(k)
  k <- uniroot(function(k) model_error(k) - target, c(0, n_items / 2 - 1e-9), tol = 1e-15)$root
  factor <- error_variance(k) / n_items
  out <- list(
    k = k, kr20 = kr20, factor = factor, model_mean_error_variance = model_error(k),
    kr20_error_variance = target,
    score = scores, n = as.integer(table(factor(total, levels = scores))),
    csem = sqrt(scores * (n_items - scores) / (n_items - 1) * factor),
    # The distribution at two true scores, and its mean and variance there.
    distribution = lapply(c(0.2, 0.65), function(z) {
      h <- two_term(n_items, z, k)
      list(zeta = z, probability = h, mean = sum(scores * h),
           variance = sum(scores^2 * h) - sum(scores * h)^2)
    })
  )
  out$betafunctions <- from_package(HAVE_BETA, c("compound_binomial", "betafunctions"), {
    n <- length(total)
    # The same mean, and a sample variance equal to the variance of the total with divisor N.
    rescaled <- mean(total) + (total - mean(total)) * sqrt((n - 1) / n)
    list(
      k_sample_variance = betafunctions::Lords.k(total, n_items, kr20),
      k = betafunctions::Lords.k(rescaled, n_items, kr20),
      distribution = lapply(c(0.2, 0.65), function(z) {
        list(zeta = z, probability = betafunctions::dcBinom(scores, n_items, k, z))
      })
    )
  })
  out$csemtools <- from_csemtools(c("compound_binomial", "csemtools"), {
    r <- csemStrong(x, score.type = "dich", digits = DIGITS, summary = TRUE)
    p <- colMeans(x)
    list(score = r$CSEM$raw.score, csem = r$CSEM$csem.strong,
         # the factor csemTools' output implies, written out (see DESIGN section 11)
         factor = 1 - n_items * (n_items - 1) * var(p) /
           (mean(total) * (n_items - mean(total)) - var(total) - sum(p * (1 - p))))
  })
  out
}

# ---------------------------------------------------------------- bootstrap
# Limit of the bootstrap variance of a respondent's total, with and without J_h / (J_h - 1).
bootstrap_limit <- function(x, strata) {
  total <- rowSums(x)
  raw <- corrected <- numeric(nrow(x))
  for (cols in strata) {
    sub <- x[, cols, drop = FALSE]
    ss <- rowSums((sub - rowMeans(sub))^2)
    raw <- raw + ss
    corrected <- corrected + length(cols) / (length(cols) - 1) * ss
  }
  list(score = sort(unique(total)), n = as.integer(table(total)),
       csem = sqrt(by_score(corrected, total)), csem_uncorrected = sqrt(by_score(raw, total)))
}

# A bootstrap in base R: one draw of items per replication and stratum, shared by respondents.
bootstrap_base <- function(x, strata, n_boot, seed) {
  set.seed(seed)
  total <- rowSums(x)
  variance <- numeric(nrow(x))
  for (cols in strata) {
    boot <- sapply(seq_len(n_boot), function(b) {
      rowSums(x[, sample(cols, length(cols), replace = TRUE), drop = FALSE])
    })
    variance <- variance + length(cols) / (length(cols) - 1) * apply(boot, 1, var)
  }
  list(score = sort(unique(total)), n = as.integer(table(total)), n_boot = n_boot,
       csem = sqrt(by_score(variance, total)))
}

bootstrap_case <- function(name, x, strata, seed) {
  whole <- list(seq_len(ncol(x)))
  list(
    limit = bootstrap_limit(x, whole),
    strata = lapply(strata, function(s) as.list(s - 1L)),
    strata_limit = bootstrap_limit(x, strata),
    strata_base = bootstrap_base(x, strata, 4000, seed),
    # csemBoots: no bias factor, and NA at scores with one respondent.
    csemtools = from_csemtools(c("bootstrap", name, "csemtools"), {
      set.seed(seed + 1)
      r <- csemBoots(x, B = N_BOOT, digits = DIGITS)$CSEM
      r <- r[!is.na(r$CSEM), ]
      list(score = r$score, n = r$n, csem = r$CSEM, n_boot = N_BOOT)
    })
  )
}

# ---------------------------------------------------------------- scale scores
# Binomial procedure: the raw score is Binomial(J, x / J), mapped through the conversion.
scale_binomial <- function(x, conversion) {
  n_items <- ncol(x)
  total <- rowSums(x)
  scores <- 0:n_items
  variance <- sapply(scores, function(s) {
    p <- dbinom(scores, n_items, s / n_items)
    n_items / (n_items - 1) * (sum(conversion^2 * p) - sum(conversion * p)^2)
  })
  n <- as.integer(table(factor(total, levels = scores)))
  mean_variance <- sum(n * variance) / sum(n)
  observed <- conversion[total + 1]
  list(scale_csem = sqrt(pmax(variance, 0)), scale_sem = sqrt(mean_variance),
       scale_reliability = 1 - mean_variance / mean((observed - mean(observed))^2))
}

# Slope of the conversion over raw +/- half_width, cut off at the ends of the conversion.
scale_slope <- function(raw, conversion, csem, half_width) {
  slope <- sapply(raw, function(s) {
    upper <- min(s + half_width, max(raw))
    lower <- max(s - half_width, min(raw))
    (conversion[raw == upper] - conversion[raw == lower]) / (upper - lower)
  })
  abs(slope) * csem
}

slope_case <- function(path, raw, n, conversion, csem, widths) {
  observed <- rep(conversion, n)
  named(widths, function(w) {
    key <- if (is.null(w)) "default" else as.character(w)
    used <- if (is.null(w)) max(round(1.5 * mean(csem)), 1) else w
    base <- scale_slope(raw, conversion, csem, used)
    mean_variance <- sum(n * base^2) / sum(n)
    list(
      half_width_used = used, scale_csem = base, scale_sem = sqrt(mean_variance),
      scale_reliability = 1 - mean_variance / mean((observed - mean(observed))^2),
      csemtools = from_csemtools(c(path, key, "csemtools"),
                                 scaleCSEM(raw, conversion, csem, method = "approx",
                                           C = w)$scale_csem)
    )
  })
}

scale_case <- function(x) {
  n_items <- ncol(x)
  total <- rowSums(x)
  raw <- 0:n_items
  n <- as.integer(table(factor(total, levels = raw)))
  lord <- sqrt(raw * (n_items - raw) / (n_items - 1))
  conversions <- list(
    linear = 100 + 5 * raw,
    curved = 10 + 40 * sqrt(raw / n_items),
    rounded = round(10 + 40 * sqrt(raw / n_items)),
    s_shaped = 50 + 10 * qnorm((raw + 0.5) / (n_items + 1))
  )
  named(names(conversions), function(name) {
    conversion <- conversions[[name]]
    list(
      conversion = conversion,
      binomial = scale_binomial(x, conversion),
      slope = slope_case(c("scale", "binary", name, "slope"), raw, n, conversion, lord,
                         list(NULL, 1, 2, 3))
    )
  })
}

# Ordered items: the raw-score CSEM is the Feldt-Qualls estimate with items as parts, from its
# definition; the conversion covers the possible range 0..24.
scale_ordinal <- function(x) {
  k <- ncol(x)
  total <- rowSums(x)
  dev <- sweep(x, 2, colMeans(x))
  dev <- dev - rowMeans(dev)
  raw <- sort(unique(total))
  n <- as.integer(table(total))
  csem <- sqrt(by_score(k / (k - 1) * rowSums(dev^2), total))
  full <- 0:(3 * k)
  conversion <- 200 + 100 * (full / (3 * k))^1.5
  consecutive <- all(diff(raw) == 1)
  observed <- conversion[total + 1]
  slope_at <- function(w, table_raw, table_conversion) {
    sapply(raw, function(s) {
      upper <- min(s + w, max(table_raw))
      lower <- max(s - w, min(table_raw))
      abs(table_conversion[table_raw == upper] - table_conversion[table_raw == lower]) /
        (upper - lower)
    }) * csem
  }
  out <- named(list(2, 4), function(w) {
    base <- slope_at(w, full, conversion)
    mean_variance <- sum(n * base^2) / sum(n)
    list(scale_csem = base, scale_sem = sqrt(mean_variance),
         scale_reliability = 1 - mean_variance / mean((observed - mean(observed))^2),
         # scaleCSEM takes the ends of the table as the ends of the conversion: give it the
         # conversion over the observed range and compare with the same conversion in Python.
         csemtools_observed_range = if (consecutive) {
           from_csemtools(c("scale", "ordinal", "slope", as.character(w),
                            "csemtools_observed_range"),
                          scaleCSEM(raw, conversion[raw + 1], csem, method = "approx",
                                    C = w)$scale_csem)
         } else {
           NULL
         })
  })
  list(raw = raw, n = n, csem = csem, conversion = conversion, consecutive = consecutive,
       slope = out)
}

bin <- simulate_binary(400, 12, 20270101)
ord <- simulate_ordinal(300, 8, 20270102)

out <- list(
  meta = list(
    case = "v68_conditional_sem_extra", converged = TRUE, r = R.version.string,
    csemTools = if (HAVE) as.character(packageVersion("csemTools")) else OLD$meta$csemTools,
    csemTools_regenerated = HAVE,
    betafunctions = if (HAVE_BETA) {
      as.character(packageVersion("betafunctions"))
    } else {
      OLD$meta$betafunctions
    },
    betafunctions_regenerated = HAVE_BETA
  ),
  data = list(
    binary = list(items = colnames(bin), scores = rows(bin)),
    ordinal = list(items = colnames(ord), scores = rows(ord))
  ),
  compound_binomial = compound_binomial(bin),
  bootstrap = list(
    binary = bootstrap_case("binary", bin, list(1:4, 5:12), 11),
    ordinal = bootstrap_case("ordinal", ord, list(c(1, 2, 3), c(4, 5), c(6, 7, 8)), 21)
  ),
  scale = list(binary = scale_case(bin), ordinal = scale_ordinal(ord))
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), OUT)
