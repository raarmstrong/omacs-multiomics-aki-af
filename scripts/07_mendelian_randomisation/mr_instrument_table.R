# scripts/07_mendelian_randomisation/mr_instrument_table.R
# Supplementary Table 22: genetic instruments for the protein exposures in the Mendelian randomisation analyses.
# One row per protein: source GWAS, protein GWAS sample size (range over the instruments where it differs),
# number of instruments, and the F-statistic (beta^2 / SE^2 per instrument; median (range) where more than one).
# Proteins in the MR set without an instrument are listed with "none".
#
# Reads:  <results_dir>/exposure_instruments_used.csv (written by mr_analysis.R)
# Writes: <results_dir>/supp_table22_instruments.csv

results_dir <- file.path(Sys.getenv("MR_RESULTS_DIR", "results_mr"), "filtered")  # as mr_analysis.R
mr_set      <- c("CCL20", "CCL25", "CCL3", "CD40", "CST5", "CXCL9", "FGF-21", "FGF-23", "IL-17C", "IL8", "MMP-10",
                 "TNF", "TNFRSF9", "VEGFA")   # as mr_proteins in mr_analysis.R

d <- read.csv(file.path(results_dir, "exposure_instruments_used.csv"), check.names = FALSE)
d$F <- (d$beta.exposure / d$se.exposure)^2

fmt_n <- function(x) formatC(x, format = "d", big.mark = ",")
fmt_f <- function(x) formatC(round(x), format = "d", big.mark = ",")

rows <- lapply(sort(mr_set), function(p) {
  x <- d[d$exposure == p, ]
  if (!nrow(x)) {
    return(data.frame(Protein = p, Source = "SCALLOP", `Sample size` = "", `N SNPs` = "0",
                      `Median (range) F-statistic` = "none (no cis variant at p < 5e-8)", check.names = FALSE))
  }
  n <- range(x$samplesize.exposure)
  f <- if (nrow(x) == 1) fmt_f(x$F) else
    sprintf("%s (%s–%s)", fmt_f(median(x$F)), fmt_f(min(x$F)), fmt_f(max(x$F)))
  data.frame(Protein = p, Source = x$source[1],
             `Sample size` = if (n[1] == n[2]) fmt_n(n[1]) else sprintf("%s–%s", fmt_n(n[1]), fmt_n(n[2])),
             `N SNPs` = as.character(nrow(x)), `Median (range) F-statistic` = f, check.names = FALSE)
})
out <- do.call(rbind, rows)
write.csv(out, file.path(results_dir, "supp_table22_instruments.csv"), row.names = FALSE, fileEncoding = "UTF-8")
print(out, row.names = FALSE)
