# --------------------------------------------------------------------------------------------------
# scripts/07_mendelian_randomisation/mr_analysis.R
#
# Two-sample MR of the 14 AKI proteins (differing in perioperative change, or in a best model): protein -> AKI and eGFR (cis
# instruments), and AKI/eGFR -> protein (reverse). Details and settings below.
#
# Reads:  MR_AKI_GWAS, SCALLOP_DIR, DECODE_DIR, CKDGEN_DIR, data/mr/shortlist_gene_windows.csv
# Writes: results_mr/filtered/
# Step:   run by hand: Rscript scripts/07_mendelian_randomisation/mr_analysis.R
# --------------------------------------------------------------------------------------------------

#
# Cis-MR of the OMACS AKI proteins on the UK Biobank postoperative AKI GWAS (REGENIE).
#
#   Exposures (no UK Biobank overlap), cis instruments derived from the full summary statistics:
#     - SCALLOP (Zhao 2023 Nat Immunol; Olink Target 96 Inflammation, 11 non-UKB European cohorts): 13 proteins
#     - deCODE (Ferkingstad 2021 Nat Genet; SomaScan, Icelandic): FGF-23 (decode_files)
#
# Methods: TwoSampleMR; REGENIE columns; exposure betas oriented positive; per-analysis _mr / _hetero / _pleio
# CSVs + RDS.
#   1. The outcome GWAS is read once (data.table::fread) and matched by rsID, then by GRCh37 chr:pos.
#   2. LDlinkR proxies (r2 >= 0.8, EUR, GRCh37) for instruments missing from the outcome; proxy alleles are mapped
#      back to the target SNP's alleles using LDproxy 'Correlated_Alleles'.
#   3. Power (minimum detectable OR), Steiger, BH-FDR, a direction check against OMACS, a forest plot and
#      optional coloc.abf.
#   4. Cis instruments: all independent cis variants within the gene window, for SCALLOP and deCODE alike, with an
#      optional LD-aware (r2 < 0.1) multi-variant sensitivity.
#   5. Optional reverse MR (section 7): genetic liability to AKI -> protein levels. AKI instruments come from the
#      outcome GWAS (one run per p threshold, clumped, MAF filtered, SNPs near the protein's own gene removed);
#      they are looked up in the full SCALLOP (GWAS Catalog) and deCODE summary statistics.
#      Results go to <results_dir>/reverse/. Estimates are SD change in protein per unit increase in log-odds of
#      AKI (b_per_doubling_odds = b * log(2) is per doubling of the odds).
#   6. Optional eGFR analyses (section 7, RUN_EGFR): protein -> eGFRcrea using the same cis instruments, and
#      eGFRcrea -> protein (all genome-wide eGFRcrea instruments, plus a subset supported by eGFRcys/BUN).
#      Outputs in <results_dir>/egfr/forward and <results_dir>/egfr/reverse. Reverse effects are reported per
#      10% lower eGFR (b * log(0.9)); a positive value means reduced filtration -> higher protein.
#
# Logging: every line goes to the console (RStudio) and to <results_dir>/run_log.txt as
#   HH:MM:SS [+elapsed] LEVEL message
# LEVEL is INFO / DEBUG / WARN / ERROR. Set VERBOSE <- FALSE below to hide the DEBUG lines (per-SNP tables,
# per-proxy detail, timings of sub-steps). R warnings and errors raised during the MR and coloc loops are
# also written to the log, tagged with the exposure and step they came from.
#
# Requires: tidyverse, data.table, TwoSampleMR, ieugwasr, LDlinkR (+ coloc if RUN_COLOC = TRUE).
# Environment variables: LDPROXY_TOKEN (LDlink); OPENGWAS_JWT (only needed to clump deCODE via the API).

suppressPackageStartupMessages({
  library(tidyverse)
  library(data.table)
  library(TwoSampleMR)
  library(ieugwasr)
  library(LDlinkR)
})

# =============================================================================
# Settings
# =============================================================================
# Paths come from environment variables (set them in ~/.Renviron or before calling Rscript; see .env.example):
#   MR_AKI_GWAS     UK Biobank postoperative AKI GWAS, REGENIE output (filtered_aki_test_all_p.txt.gz)
#   SCALLOP_DIR     folder of SCALLOP harmonised summary statistics (GWAS Catalog GCST90274758-GCST90274848)
#   DECODE_DIR      folder of deCODE summary statistics (3807_1_FGF23_FGF23.txt)
#   CKDGEN_DIR      folder of CKDGen eGFR summary statistics (Stanzick et al. 2021)
#   MR_INPUT_DIR    folder holding shortlist_gene_windows.csv (default: data/mr)
#   MR_RESULTS_DIR  output folder (default: results_mr)
need_env <- function(v) {
  x <- Sys.getenv(v)
  if (x == "") stop("Set the environment variable ", v, " (see the comments at the top of this script)")
  x
}

gwas         <- "filtered"   # label for the results folder: the paper used the filtered postoperative AKI GWAS
outcome_name <- "aki"

outcome_file <- need_env("MR_AKI_GWAS")

# Proteins analysed (14; protein_patterns_kidneyinj.csv, column mr_set): those whose perioperative change differed
# between AKI cases and controls (FDR < 0.05; 13) or selected in more than half the folds of a best-performing AKI
# model (24hr elastic net k=5, delta random forest k=10; adds VEGFA).
# source = where cis instruments come from; scallop_gcst = SCALLOP GWAS Catalog accession (full summary statistics).
# Proteins missing from shortlist_gene_windows.csv get their gene position (GRCh38) from Ensembl automatically.
mr_proteins <- tibble::tribble(
  ~protein,  ~gene,     ~source,   ~scallop_gcst,
  "CCL25",   "CCL25",   "SCALLOP", "GCST90274768",
  "FGF-23",  "FGF23",   "deCODE",  NA,
  "IL-17C",  "IL17C",   "SCALLOP", "GCST90274802",
  "CST5",    "CST5",    "SCALLOP", "GCST90274777",
  "CD40",    "CD40",    "SCALLOP", "GCST90274772",
  "FGF-21",  "FGF21",   "SCALLOP", "GCST90274788",
  "MMP-10",  "MMP10",   "SCALLOP", "GCST90274827",
  "CCL3",    "CCL3",    "SCALLOP", "GCST90274825",
  "CXCL9",   "CXCL9",   "SCALLOP", "GCST90274784",
  "TNF",     "TNF",     "SCALLOP", "GCST90274839",   # Olink, same platform as OMACS
  "CCL20",   "CCL20",   "SCALLOP", "GCST90274766",
  "TNFRSF9", "TNFRSF9", "SCALLOP", "GCST90274841",
  "VEGFA",   "VEGFA",   "SCALLOP", "GCST90274848",
  "IL8",     "CXCL8",   "SCALLOP", "GCST90274817"
)

pkg_dir      <- Sys.getenv("MR_INPUT_DIR", "data/mr")      # folder holding the gene-window table below
windows_file <- file.path(pkg_dir, "shortlist_gene_windows.csv")
results_dir  <- file.path(Sys.getenv("MR_RESULTS_DIR", "results_mr"), gwas)

# deCODE full summary statistics (Ferkingstad 2021; SomaScan, GRCh38): one file per protein, named exactly as in
# shortlist_gene_windows.csv. Download from https://www.decode.com/summarydata/ (form). NA = skip that protein.
# Each protein gets cis instruments (p < decode_p_thresh within its window, clumped) and is a reverse-MR target.
decode_files <- c(
  "FGF-23" = file.path(need_env("DECODE_DIR"), "3807_1_FGF23_FGF23.txt"),
  "TNF"    = NA_character_     # e.g. file.path(Sys.getenv("DECODE_DIR"), "<SeqId>_TNF_<name>.txt.gz")
)
decode_n          <- 35559
# TNF lies in the MHC (long-range LD, many pleiotropic variants): narrow cis window and lead variant only, from any source.
cis_window_kb_override <- c(TNF = 100)   # per-protein window (kb either side of the gene); others use scallop_cis_kb / decode_cis_kb
lead_only_proteins     <- c("TNF")       # proteins instrumented by their single lead cis variant (no clumping)
decode_p_thresh   <- 5e-8       # deCODE paper used 1.8e-9; 5e-8 shown as default, report both if they differ
decode_cis_kb     <- 1000       # default +/- window around the gene (GRCh38 coordinates from shortlist_gene_windows.csv)
clump_r2          <- 0.001
clump_kb          <- 10000
plink_bfile       <- NULL       # e.g. "/path/1kg_EUR/EUR" for local clumping; NULL -> OpenGWAS API (needs OPENGWAS_JWT)
plink_bin         <- NULL

# Palindromic SNPs (A/T, C/G). SCALLOP (GWAS Catalog harmonised), deCODE and UKB imputed REGENIE output are all
# reported on the forward strand, so palindromes can be aligned directly (TwoSampleMR action = 1), keeping
# palindromic instruments with intermediate allele frequencies that action = 2 would drop.
# Set FALSE for the conservative rule (action = 2; action = 3 where eaf is unavailable, i.e. deCODE). Report both.
assume_forward_strand <- TRUE

# Outcome case/control counts (for power, Steiger and coloc). From the REGENIE run.
n_cases    <- 2999
n_controls <- 134846

# LDlink proxies
LDproxytoken  <- Sys.getenv("LDPROXY_TOKEN")
proxy_r2_min  <- 0.8
proxy_cache   <- file.path(results_dir, "ldproxy_cache.csv")

# Full SCALLOP summary statistics (GWAS Catalog GCST90274758..848, harmonised *.h.tsv.gz, GRCh38, with rsid column).
# Used for the cis instruments, coloc (section 6) and reverse MR (section 7). Files are matched by the accession in the
# file name, using the scallop_gcst column of mr_proteins.
scallop_dir    <- need_env("SCALLOP_DIR")

# SCALLOP protein instruments: cis instruments from the full SCALLOP files in scallop_dir (variants within
# +/- scallop_cis_kb of the gene at p < scallop_p_thresh, clumped at r2 < clump_r2), the same rule as deCODE.
scallop_cis_kb      <- 1000
scallop_p_thresh    <- 5e-8
cis_min_maf         <- 0.01   # cis instruments: minimum minor allele frequency (where the protein GWAS reports a frequency).
# Rare variants are missing from the 1000 Genomes LD panel used for clumping and are more often
# coding changes that can alter assay binding. Set to 0 to allow them.
# LD-aware sensitivity: cis variants clumped at the looser r2 < ld_sens_r2, analysed with IVW and MR-Egger that account
# for the correlation between variants (MendelianRandomization package; LD matrix from the OpenGWAS API or plink_bfile)
RUN_LD_SENSITIVITY  <- FALSE
ld_sens_r2          <- 0.1

# Optional colocalisation against the full outcome GWAS
RUN_COLOC      <- FALSE
coloc_window_kb <- 1000

# Optional reverse MR: genetic liability to AKI -> protein
RUN_REVERSE_MR         <- TRUE
reverse_p_thresholds   <- c(5e-8, 5e-6)   # each run separately; 5e-6 is the usual relaxed threshold (weaker instruments)
reverse_min_maf        <- 0.01
reverse_exclude_cis    <- TRUE            # drop AKI instruments within +/- reverse_cis_exclude_kb of the protein's own gene
reverse_cis_exclude_kb <- 1000
reverse_use_proxies    <- TRUE            # LDlink proxies (cached) for AKI instruments missing from a protein GWAS
DOWNLOAD_SCALLOP       <- FALSE           # TRUE: download missing SCALLOP harmonised files from the GWAS Catalog FTP into scallop_dir

# Kidney function: eGFR (Stanzick et al. 2021 Nat Commun; CKDGen + UK Biobank, n = 1.2M, GRCh37, effect on ln(eGFR)).
# Runs protein -> eGFR (forward, cis instruments above) and eGFR -> protein (reverse, through the section-7 loop).
# eGFRcys and BUN are only used to keep "kidney-relevant" eGFRcrea instruments (second instrument set).
RUN_EGFR             <- TRUE
DOWNLOAD_EGFR        <- FALSE              # try egfr_urls, else links found on egfr_page; otherwise download by hand into egfr_dir
egfr_dir             <- need_env("CKDGEN_DIR")   # file/folder names must contain 'crea', 'cys', 'bun'
egfr_page            <- "https://ckdgen.imbi.uni-freiburg.de/datasets/Stanzick_2021"
egfr_urls            <- c(crea = NA_character_, cys = NA_character_, bun = NA_character_)  # optional direct download links
egfr_crea_link_pattern <- "eGFR_meta_ea1"  # CKDGen page files: metal_eGFR_meta_ea1 (European ancestry, matches SCALLOP / EUR LD panel)
# or metal_eGFR_meta1 (trans-ethnic). Check readme.txt on the page.
egfr_p_thresh        <- 5e-8
egfr_prune_kb        <- 1000              # distance-pruning window, only used if LD clumping fails
egfr_kidney_filter_p <- 0.05              # one-sided p for eGFRcys (same direction) or BUN (opposite direction) support
egfr_cache           <- file.path(results_dir, "egfr", "egfr_cache.rds")
use_gc_columns       <- TRUE              # CKDGen files: use genomic-control corrected StdErr.GC / P.value.GC (more conservative)

# Logging detail: TRUE = also show DEBUG lines (per-SNP tables, proxy candidates, sub-step timings)
VERBOSE <- TRUE

# Weighted median / mode SEs are bootstrapped: fix the seed so p-values are identical between runs
mr_seed <- 20261118

# Speed
dt_threads      <- 0L     # data.table threads for fread etc.: 0 = all logical cores; NULL = leave data.table's default (half)

# =============================================================================
# LOGGING HELPERS
# =============================================================================
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)
log_file <- file.path(results_dir, "run_log.txt")
.t0  <- Sys.time()
.ctx <- new.env()                       # current exposure / step, used to tag warnings and errors
.ctx$id <- "-"; .ctx$step <- "start"; .ctx$n_warn <- 0L; .ctx$n_err <- 0L

fmt_dur <- function(s) if (s < 60) sprintf("%.1fs", s) else sprintf("%dm %02ds", as.integer(s %/% 60), as.integer(floor(s %% 60)))
elapsed <- function(t) fmt_dur(as.numeric(difftime(Sys.time(), t, units = "secs")))

.log <- function(level, ...) {
  if (level == "DEBUG" && !VERBOSE) return(invisible(NULL))
  if (level == "WARN")  .ctx$n_warn <- .ctx$n_warn + 1L
  if (level == "ERROR") .ctx$n_err  <- .ctx$n_err + 1L
  el <- as.numeric(difftime(Sys.time(), .t0, units = "secs"))
  m  <- sprintf("%s [+%8s] %-5s %s", format(Sys.time(), "%H:%M:%S"), fmt_dur(el), level, paste0(...))
  message(m)
  cat(m, "\n", sep = "", file = log_file, append = TRUE)
  invisible(NULL)
}
logmsg  <- function(...) .log("INFO", ...)
logdbg  <- function(...) .log("DEBUG", ...)
logwarn <- function(...) .log("WARN", ...)
logerr  <- function(...) .log("ERROR", ...)

logsec <- function(title) {
  .ctx$step <- title
  .log("INFO", strrep("=", 72)); .log("INFO", title); .log("INFO", strrep("=", 72))
}
set_step <- function(s) { .ctx$step <- s; logdbg("> ", s) }

fmt_n  <- function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE)
fmt_p  <- function(p) ifelse(is.na(p), "NA", formatC(p, format = "e", digits = 2))
fmt_or <- function(b, se) sprintf("%.3f [%.3f, %.3f]", exp(b), exp(b - 1.96 * se), exp(b + 1.96 * se))
fmt_mb <- function(p) if (!is.na(p) && file.exists(p)) sprintf("%.1f MB", file.size(p) / 1e6) else "NOT FOUND"

# Print a data frame into the log, one line per row
log_table <- function(df, level = "INFO", max_rows = 50) {
  if (level == "DEBUG" && !VERBOSE) return(invisible(NULL))
  if (is.null(df) || !nrow(df)) { .log(level, "  (no rows)"); return(invisible(NULL)) }
  df <- as.data.frame(df)
  old_w <- options(width = 10000); on.exit(options(old_w))   # keep each row on one line
  for (l in capture.output(print(head(df, max_rows), row.names = FALSE))) .log(level, "  ", l)
  if (nrow(df) > max_rows) .log(level, "  ... ", nrow(df) - max_rows, " more rows")
  invisible(NULL)
}

# Log R warnings/errors with the exposure + step they happened in (warnings still print as usual,
# errors still stop the script)
with_context_logging <- function(expr) withCallingHandlers(expr,
                                                           warning = function(w) logwarn("R warning [", .ctx$id, " | ", .ctx$step, "]: ", conditionMessage(w)),
                                                           error   = function(e) logerr("FAILED [", .ctx$id, " | ", .ctx$step, "]: ", conditionMessage(e)))

# -----------------------------------------------------------------------------
cat("\n", file = log_file, append = TRUE)
logmsg(strrep("#", 72))
logmsg("Run started ", format(.t0, "%Y-%m-%d %H:%M:%S"), " | R ", as.character(getRversion()),
       " | TwoSampleMR ", as.character(packageVersion("TwoSampleMR")),
       " | LDlinkR ", as.character(packageVersion("LDlinkR")),
       " | data.table ", as.character(packageVersion("data.table")))
set.seed(mr_seed)
logmsg("Random seed: ", mr_seed, " (weighted median / mode bootstrap)")
logmsg("gwas = ", gwas, " | outcome = ", outcome_name)
logmsg("  outcome file : ", outcome_file, " (", fmt_mb(outcome_file), ")")
logmsg("  gene windows : ", windows_file, " (", fmt_mb(windows_file), ")")
for (dp in names(decode_files)) logmsg("  deCODE ", dp, " : ", decode_files[[dp]], " (", fmt_mb(decode_files[[dp]]), ")")
logmsg("  results dir  : ", results_dir)
logmsg("Settings: decode_p_thresh = ", decode_p_thresh, ", decode_cis_kb = ", decode_cis_kb,
       ", clump r2/kb = ", clump_r2, "/", clump_kb, ", proxy_r2_min = ", proxy_r2_min,
       ", assume_forward_strand = ", assume_forward_strand,
       ", RUN_COLOC = ", RUN_COLOC, ", RUN_REVERSE_MR = ", RUN_REVERSE_MR, ", RUN_EGFR = ", RUN_EGFR, ", VERBOSE = ", VERBOSE)
logmsg("Outcome N: ", fmt_n(n_cases), " cases / ", fmt_n(n_controls), " controls")
if (!is.null(dt_threads)) setDTthreads(dt_threads)
logmsg("data.table threads: ", getDTthreads(), " (of ", parallel::detectCores(), " logical cores)")
logmsg("Credentials: LDPROXY_TOKEN ", if (LDproxytoken == "") "NOT set" else "set",
       " | OPENGWAS_JWT ", if (Sys.getenv("OPENGWAS_JWT") == "") "NOT set" else "set",
       " | clumping via ", if (is.null(plink_bfile)) "OpenGWAS API" else paste0("local PLINK (", plink_bfile, ")"))
# Without the tokens, clumping silently falls back to single lead variants / distance pruning and proxies are skipped,
# which changes the results: stop instead.
if (LDproxytoken == "" || (is.null(plink_bfile) && Sys.getenv("OPENGWAS_JWT") == ""))
  stop("LDPROXY_TOKEN and OPENGWAS_JWT must be set (e.g. in ~/.Renviron); see the top of this script")


# fread for plain or gzipped files (uses R.utils if installed, else streams through gzip -dc)
fread_any <- function(path, ...) {
  if (grepl("\\.(gz|bgz)$", path) && !requireNamespace("R.utils", quietly = TRUE)) {
    logdbg("fread via 'gzip -dc' stream (R.utils not installed): ", basename(path))
    fread(cmd = paste("gzip -dc", shQuote(path)), ...)
  } else {
    logdbg("fread direct: ", basename(path))
    fread(path, ...)
  }
}

orient_positive <- function(d) {
  flip <- d$beta.exposure < 0
  if (any(flip, na.rm = TRUE)) {
    ea <- d$effect_allele.exposure; oa <- d$other_allele.exposure
    d$effect_allele.exposure[flip] <- oa[flip]; d$other_allele.exposure[flip] <- ea[flip]
    d$eaf.exposure[flip] <- 1 - d$eaf.exposure[flip]
    d$beta.exposure[flip] <- -d$beta.exposure[flip]
  }
  d
}

# ---------------------------------------------------------------------------
# Fast reader for full summary statistics (deCODE, SCALLOP)
#   get_sumstats(): reads ONLY the needed columns, trims multi-rsID entries (only the rows that have a comma),
#                   drops non-rsID rows and keys by SNP. No per-row string work on the other 30m rows.
#   std_rows():     converts the handful of rows actually used to outcome-style columns
#                   (SNP, CHROM, GENPOS, ALLELE1, ALLELE0, A1FREQ, BETA, SE, P, N).
#   With keep = TRUE the table stays in memory so a later section (reverse MR) does not read the file again.
# ---------------------------------------------------------------------------
.sumstats_cache <- new.env()

sumstats_columns <- function(path) {
  con <- gzfile(path, "r"); hdr_line <- readLines(con, n = 1); close(con)
  hdr <- strsplit(hdr_line, if (grepl("\t", hdr_line)) "\t" else "\\s+")[[1]]
  lc  <- tolower(hdr)
  pick <- function(opts) { i <- match(opts, lc); i <- i[!is.na(i)]; if (length(i)) hdr[i[1]] else NA_character_ }
  c(rs  = pick(c("hm_rsid", "rsid", "rsids", "variant_id", "snp", "markername")),
    chr = pick(c("hm_chrom", "chromosome", "chrom", "chr")),
    pos = pick(c("hm_pos", "base_pair_location", "pos", "position")),
    ea  = pick(c("hm_effect_allele", "effect_allele", "effectallele", "allele1")),
    oa  = pick(c("hm_other_allele", "other_allele", "otherallele", "allele2")),
    b   = pick(c("hm_beta", "beta", "effect")),
    se  = pick(c(if (use_gc_columns) "stderr.gc", "standard_error", "se", "stderr")),
    p   = pick(c(if (use_gc_columns) "p.value.gc", "p_value", "pval", "p", "p-value", "p.value", "pvalue", "p.val", "p_val")),
    mlp = pick(c("minus_log10_pval", "neg_log_10_p_value")),
    eaf = pick(c("hm_effect_allele_frequency", "effect_allele_frequency", "eaf", "freq1")),
    n   = pick(c("n", "n_total", "sample_size")))
}

get_sumstats <- function(path, label, keep = FALSE) {
  if (!is.null(.sumstats_cache[[path]])) {
    logmsg(label, ": using the copy already in memory (", fmt_n(nrow(.sumstats_cache[[path]])), " rows) -- no re-read")
    return(.sumstats_cache[[path]])
  }
  col <- sumstats_columns(path)
  if (is.na(col[["p"]]) && is.na(col[["mlp"]])) {          # fallback: any non-GC column that looks like a p-value
    con <- gzfile(path, "r"); hdr_line <- readLines(con, n = 1); close(con)
    hdr <- strsplit(hdr_line, if (grepl("\t", hdr_line)) "\t" else "\\s+")[[1]]
    hit <- hdr[grepl("^p([._ -]?val(ue)?)?$", hdr, ignore.case = TRUE)]
    if (length(hit)) { col[["p"]] <- hit[1]; logdbg(label, ": p-value column matched by pattern: '", hit[1], "'") }
  }
  logdbg(label, ": column mapping ", paste(names(col), col, sep = "=", collapse = ", "))
  need <- c("rs", "ea", "oa", "b", "se")
  if (any(is.na(col[need])) || (is.na(col[["p"]]) && is.na(col[["mlp"]])))
  { con <- gzfile(path, "r"); hdr_line <- readLines(con, n = 1); close(con)
  stop(label, ": required columns not found in ", basename(path), " (need rsID, alleles, beta, se, p). Header: ", hdr_line) }
  use <- col[!is.na(col)]
  if ("mlp" %in% names(use)) use <- use[names(use) != "p"]          # -log10 p is enough; skip the p column
  logdbg(label, ": p-values from '", if ("mlp" %in% names(use)) use[["mlp"]] else use[["p"]], "'",
         if ("mlp" %in% names(use)) " (-log10 p)" else "")
  if (!"eaf" %in% names(use)) logdbg(label, ": no effect-allele frequency column (eaf will be NA)")
  t <- Sys.time()
  logmsg(label, ": reading ", length(use), " columns (", paste(use, collapse = ", "), ") from ", basename(path),
         " (", fmt_mb(path), ") with ", getDTthreads(), " threads ...")
  d <- fread_any(path, select = unname(use), showProgress = VERBOSE)
  setnames(d, unname(use), names(use))
  logmsg(label, ": ", fmt_n(nrow(d)), " rows read in ", elapsed(t))
  t <- Sys.time()
  if (!is.character(d$rs)) d[, rs := as.character(rs)]
  multi <- which(grepl(",", d$rs, fixed = TRUE))
  if (length(multi)) set(d, multi, "rs", sub(",.*$", "", d$rs[multi]))
  n0 <- nrow(d)
  d <- d[startsWith(rs, "rs")]
  setnames(d, "rs", "SNP")
  setkey(d, SNP)
  logmsg(label, ": ", fmt_n(nrow(d)), " rows with an rsID (", fmt_n(n0 - nrow(d)), " dropped, ", fmt_n(length(multi)),
         " multi-rsID entries trimmed); indexed in ", elapsed(t), " | in memory ", format(object.size(d), units = "auto"))
  if (keep) { .sumstats_cache[[path]] <- d; logdbg(label, ": kept in memory for later sections") }
  d
}
drop_cached <- function(path) if (exists(path, envir = .sumstats_cache, inherits = FALSE)) rm(list = path, envir = .sumstats_cache)

std_rows <- function(r) {
  if (!nrow(r)) return(data.table(SNP = character(), CHROM = character(), GENPOS = numeric(), ALLELE1 = character(),
                                  ALLELE0 = character(), A1FREQ = numeric(), BETA = numeric(), SE = numeric(), P = numeric(), N = numeric()))
  num <- function(k) if (k %in% names(r)) suppressWarnings(as.numeric(r[[k]])) else NA_real_
  out <- data.table(SNP = r$SNP,
                    CHROM = if ("chr" %in% names(r)) sub("^chr", "", as.character(r$chr)) else NA_character_,
                    GENPOS = num("pos"), ALLELE1 = toupper(r$ea), ALLELE0 = toupper(r$oa),
                    A1FREQ = num("eaf"), BETA = num("b"), SE = num("se"),
                    P = if ("mlp" %in% names(r)) 10^(-num("mlp")) else num("p"),
                    N = num("n"))
  out[!is.na(BETA) & !is.na(SE) & SE > 0]
}

# Rows in a chr:pos window, compared on the raw columns (numeric chr, or "12"/"chr12" text) -- no per-row string edits
# Locate a SCALLOP file by GWAS Catalog accession in scallop_dir (prefers harmonised *.h.tsv.gz)
find_scallop_file <- function(acc) {
  if (is.na(acc) || !dir.exists(scallop_dir)) return(character())
  f <- list.files(scallop_dir, pattern = "\\.tsv(\\.gz)?$", full.names = TRUE, recursive = TRUE)
  f <- f[str_detect(basename(f), fixed(acc))]
  f[order(!grepl("\\.h\\.tsv", f))]
}

# Download one SCALLOP file from the GWAS Catalog FTP (harmonised folder first, then the submitted file)
download_scallop <- function(acc, dest_dir) {
  num <- as.numeric(sub("^GCST", "", acc)); lo <- floor((num - 1) / 1000) * 1000 + 1
  base <- sprintf("https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST%08.0f-GCST%08.0f/%s", lo, lo + 999, acc)
  list_links <- function(url) {
    html <- tryCatch(paste(readLines(url, warn = FALSE), collapse = " "),
                     error = function(e) { logdbg("    could not list ", url, ": ", conditionMessage(e)); "" })
    m <- regmatches(html, gregexpr('href="[^"?/][^"]*"', html))[[1]]
    sub('"$', "", sub('^href="', "", m))
  }
  logdbg("    listing ", base, "/harmonised/ ...")
  f <- grep("\\.h\\.tsv\\.gz$", list_links(paste0(base, "/harmonised/")), value = TRUE)
  src <- if (length(f)) paste0(base, "/harmonised/", f[1]) else {
    logdbg("    no harmonised file found; listing ", base, "/ ...")
    f <- grep("\\.tsv(\\.gz)?$", list_links(paste0(base, "/")), value = TRUE)
    if (length(f)) paste0(base, "/", f[1]) else NA_character_
  }
  if (is.na(src)) { logwarn(acc, ": no summary-statistics file found at ", base); return(character()) }
  dest <- file.path(dest_dir, basename(src))
  if (!grepl(acc, basename(dest), fixed = TRUE)) dest <- file.path(dest_dir, paste0(acc, "-", basename(src)))  # so find_scallop_file can match it
  old_to <- getOption("timeout"); options(timeout = max(3600, old_to)); on.exit(options(timeout = old_to))
  t <- Sys.time()
  logmsg(acc, ": downloading ", src, " ...")
  rc <- tryCatch(download.file(src, dest, mode = "wb", quiet = !VERBOSE),
                 error = function(e) { logwarn(acc, ": download failed: ", conditionMessage(e)); 1L })
  if (rc != 0) { unlink(dest); return(character()) }
  logmsg(acc, ": downloaded ", basename(dest), " (", fmt_mb(dest), ") in ", elapsed(t))
  dest
}

window_rows <- function(d, chrom, lo, hi) {
  if (!all(c("chr", "pos") %in% names(d))) stop("summary statistics have no chromosome/position columns")
  g <- as.character(chrom); cc <- d$chr
  sel <- if (is.numeric(cc)) cc == suppressWarnings(as.numeric(g)) else cc %in% c(g, paste0("chr", g))
  d[which(sel & d$pos >= lo & d$pos <= hi)]
}

# ---------------------------------------------------------------------------
# 1. Exposures
# ---------------------------------------------------------------------------
logsec("1. Exposures")
set_step("read gene-window table")
windows <- read_csv(windows_file, show_col_types = FALSE)
logmsg("Gene windows file: ", nrow(windows), " proteins (", paste(windows$protein, collapse = ", "), ")")
logmsg("Proteins analysed (", nrow(mr_proteins), "): ", paste0(mr_proteins$protein, " [", mr_proteins$source, "]", collapse = ", "))
dropped <- setdiff(windows$protein, mr_proteins$protein)
if (length(dropped)) logmsg("Not in mr_proteins, so not analysed: ", paste(dropped, collapse = ", "))

# GRCh38 gene coordinates from Ensembl for proteins missing from the windows file
ensembl_window <- function(prot, gene) {
  url <- paste0("https://rest.ensembl.org/lookup/symbol/homo_sapiens/", gene, "?content-type=application/json")
  j <- tryCatch(jsonlite::fromJSON(paste(readLines(url, warn = FALSE), collapse = "")),
                error = function(e) { logwarn(prot, ": Ensembl lookup for ", gene, " failed: ", conditionMessage(e)); NULL })
  if (is.null(j) || is.null(j$start)) return(NULL)
  logmsg(prot, ": gene window from Ensembl (GRCh38) ", gene, " chr", j$seq_region_name, ":", fmt_n(j$start), "-", fmt_n(j$end),
         " (", j$assembly_name, ")")
  tibble(protein = prot, chr_b38 = as.character(j$seq_region_name), start_b38 = as.numeric(j$start), end_b38 = as.numeric(j$end))
}
missing_w <- setdiff(mr_proteins$protein, windows$protein)
if (length(missing_w)) {
  logmsg("Gene windows missing for ", paste(missing_w, collapse = ", "), " -- looking up in Ensembl")
  add <- bind_rows(lapply(missing_w, function(pr) ensembl_window(pr, mr_proteins$gene[mr_proteins$protein == pr])))
  if (nrow(add)) windows <- bind_rows(mutate(windows, chr_b38 = as.character(chr_b38)), add)
  still <- setdiff(mr_proteins$protein, windows$protein)
  if (length(still)) logwarn("No gene window for ", paste(still, collapse = ", "), " -- add them to ", windows_file, " (protein, chr_b38, start_b38, end_b38)")
}
windows <- filter(windows, protein %in% mr_proteins$protein)
write_csv(windows, file.path(results_dir, "gene_windows_used.csv"))

# ---- cis-instrument helpers (SCALLOP full files and deCODE) ----
cis_cache_file <- function(src, prot) file.path(results_dir, paste0(tolower(src), "_", tolower(gsub("[^A-Za-z0-9]", "", prot)), "_cis_window_cache.rds"))

# All rsID variants within +/- kb of the gene (GRCh38), from a full summary-statistics file; cached between runs
cis_window_rows <- function(path, gene_row, prot, src, kb) {
  lab <- paste0(src, " ", prot)
  if (nrow(gene_row) != 1) stop("Expected exactly one '", prot, "' row in ", windows_file, ", found ", nrow(gene_row))
  lo <- gene_row$start_b38 - kb * 1000; hi <- gene_row$end_b38 + kb * 1000
  cache <- cis_cache_file(src, prot)
  key <- list(path = normalizePath(path), size = file.size(path), mtime = as.numeric(file.mtime(path)),
              chr = as.character(gene_row$chr_b38), lo = lo, hi = hi)
  cached <- if (file.exists(cache)) tryCatch(readRDS(cache), error = function(e) NULL) else NULL
  if (!is.null(cached) && identical(cached$key, key)) {
    d <- cached$rows
    logmsg(lab, ": using cached cis-window rows (", nrow(d), " variants) from ", basename(cache), " -- full file not read")
  } else {
    if (!is.null(cached)) logdbg(lab, ": cache exists but file or window changed -- re-reading")
    raw <- get_sumstats(path, lab, keep = FALSE)
    t <- Sys.time()
    d <- std_rows(window_rows(raw, gene_row$chr_b38, lo, hi))
    rm(raw); invisible(gc(verbose = FALSE))
    logdbg(lab, ": window extracted in ", elapsed(t))
    saveRDS(list(key = key, rows = d), cache)
    logdbg(lab, ": cis-window rows cached to ", cache)
  }
  attr(d, "window") <- c(chr = as.character(gene_row$chr_b38), lo = lo, hi = hi, kb = kb)
  logmsg(lab, ": ", nrow(d), " rsID variants in cis window (GRCh38 ", gene_row$chr_b38, ":", fmt_n(lo), "-", fmt_n(hi), ", +/- ", kb, " kb)")
  if (nrow(d)) logmsg(lab, ": smallest p in window = ", fmt_p(min(d$P, na.rm = TRUE)),
                      " (", d$SNP[which.min(d$P)], ", GRCh38 pos ", fmt_n(d$GENPOS[which.min(d$P)]), ")")
  d
}

# Instruments from cis-window rows: p < p_thresh, then the lead variant only, or LD clumping at r2
cis_instruments <- function(d, prot, src, p_thresh, r2, lead_only = FALSE, set_label = "") {
  lab <- paste0(src, " ", prot, set_label)
  win <- attr(d, "window")
  d <- d[P < p_thresh]
  logmsg(lab, ": ", nrow(d), " cis variant(s) at p < ", p_thresh)
  if (cis_min_maf > 0 && nrow(d) && any(!is.na(d$A1FREQ))) {
    maf <- pmin(d$A1FREQ, 1 - d$A1FREQ)
    rare <- !is.na(maf) & maf < cis_min_maf
    if (any(rare)) {
      top_rare <- d[rare][which.min(P)]
      logmsg(lab, ": ", sum(rare), " variant(s) with MAF < ", cis_min_maf, " removed (strongest: ", top_rare$SNP,
             ", MAF ", signif(min(top_rare$A1FREQ, 1 - top_rare$A1FREQ), 2), ", p = ", fmt_p(top_rare$P), ")")
      d <- d[!rare]
    }
  } else if (cis_min_maf > 0 && nrow(d)) logdbg(lab, ": no allele frequencies -- MAF filter not applied")
  if (!nrow(d)) return(NULL)
  logdbg(lab, ": top variants before clumping:")
  log_table(head(d[order(P), .(SNP, chr = CHROM, pos = GENPOS, EA = ALLELE1, OA = ALLELE0, eaf = round(A1FREQ, 3),
                               beta = signif(BETA, 3), se = signif(SE, 3), p = fmt_p(P), n = N)], 10), "DEBUG")
  ex <- format_data(as.data.frame(d), type = "exposure", snp_col = "SNP", beta_col = "BETA", se_col = "SE",
                    effect_allele_col = "ALLELE1", other_allele_col = "ALLELE0", eaf_col = "A1FREQ", pval_col = "P",
                    samplesize_col = "N", chr_col = "CHROM", pos_col = "GENPOS") %>%
    mutate(id.exposure = paste0(src, "_", prot), exposure = prot, source = src,
           # positions here are GRCh38; the outcome chr:pos fallback is GRCh37, so these match by rsID (and proxies) only
           pos_b38.exposure = suppressWarnings(as.numeric(pos.exposure)), pos.exposure = NA_real_)
  if (!"eaf.exposure" %in% names(ex)) ex$eaf.exposure <- NA_real_   # deCODE has no effect-allele frequency
  if (lead_only) {
    ex <- ex[which.max(abs(ex$beta.exposure / ex$se.exposure)), , drop = FALSE]
    logmsg(lab, ": lead cis variant only: ", ex$SNP, " p = ", fmt_p(ex$pval.exposure))
    if (!is.null(win) && win[["chr"]] == "6" && as.numeric(win[["hi"]]) > 28.5e6 && as.numeric(win[["lo"]]) < 33.5e6)
      logwarn(lab, ": instrument lies in the MHC -- check it is not a protein-altering variant and interpret with caution")
  } else if (nrow(ex) > 1) {
    logmsg(lab, ": clumping ", nrow(ex), " SNPs (r2 < ", r2, ", ", clump_kb, " kb) via ",
           if (is.null(plink_bfile)) "OpenGWAS API" else "local PLINK", " ...")
    t <- Sys.time()
    # Rank by |z| rather than p: very strong pQTLs have p reported as 0 (ties), which would make the index variant
    # arbitrary. A rank-based pseudo p-value gives clumping the right order; the real p-values are restored after.
    z <- abs(ex$beta.exposure / ex$se.exposure)
    lead_snp <- ex$SNP[which.max(z)]
    p_real <- setNames(ex$pval.exposure, ex$SNP)
    ex_c <- ex; ex_c$pval.exposure <- rank(-z, ties.method = "first") / (nrow(ex) + 1)
    msgs <- character()
    cl <- withCallingHandlers(
      tryCatch(clump_data(ex_c, clump_kb = clump_kb, clump_r2 = r2, bfile = plink_bfile, plink_bin = plink_bin),
               error = function(e) { logwarn(lab, ": clumping failed (", conditionMessage(e), ")"); NULL }),
      message = function(m) { msgs <<- c(msgs, trimws(conditionMessage(m))); invokeRestart("muffleMessage") })
    for (m in msgs[nzchar(msgs)]) logdbg(lab, ": [clump] ", m)
    logdbg(lab, ": clumping took ", elapsed(t))
    if (is.null(cl) || !nrow(cl)) {
      logwarn(lab, ": falling back to the single lead cis variant. Set OPENGWAS_JWT or plink_bfile to clump.")
      ex <- ex[ex$SNP == lead_snp, , drop = FALSE]
    } else if (!lead_snp %in% cl$SNP) {
      # The strongest variant is always the first index variant, so if it is missing it is absent from the LD reference
      # panel: independence of the other variants from it cannot be checked, so use the lead variant alone.
      logwarn(lab, ": lead variant ", lead_snp, " (F = ", round(max(z)^2, 1), ") is not in the LD reference panel -- ",
              "using it alone rather than ", nrow(cl), " clumped variant(s) whose independence from it cannot be checked")
      ex <- ex[ex$SNP == lead_snp, , drop = FALSE]
    } else {
      ex <- cl
      ex$pval.exposure <- unname(p_real[ex$SNP])
    }
  }
  f <- (ex$beta.exposure / ex$se.exposure)^2
  logmsg(lab, ": ", nrow(ex), " instrument(s): ", paste(ex$SNP, collapse = ", "), " | F = ", paste(round(f, 1), collapse = ", "))
  ex
}

exposures <- list(); exposure_ld_list <- list()

# ---- SCALLOP ----
set_step("SCALLOP instruments")
logmsg("SCALLOP instruments: derived from full summary statistics (+/- ", scallop_cis_kb, " kb, p < ", scallop_p_thresh,
       ", r2 < ", clump_r2, ")", if (RUN_LD_SENSITIVITY) paste0(", plus an r2 < ", ld_sens_r2, " set for the LD-aware sensitivity") else "")
sc_map <- mr_proteins %>% filter(source == "SCALLOP") %>% select(protein, scallop_gcst)
sc <- list()
for (k in seq_len(nrow(sc_map))) {
  prot <- sc_map$protein[k]; acc <- sc_map$scallop_gcst[k]
  set_step(paste0("SCALLOP ", prot, " cis instruments"))
  f <- find_scallop_file(acc)
  if (!length(f) && DOWNLOAD_SCALLOP) { dir.create(scallop_dir, recursive = TRUE, showWarnings = FALSE); f <- download_scallop(acc, scallop_dir) }
  if (!length(f)) {
    logwarn("SCALLOP ", prot, ": no full file for ", acc, " in ", scallop_dir, " -- skipped. Set DOWNLOAD_SCALLOP <- TRUE.")
    next
  }
  kb <- if (prot %in% names(cis_window_kb_override)) cis_window_kb_override[[prot]] else scallop_cis_kb
  lead_only <- prot %in% lead_only_proteins
  rows <- cis_window_rows(f[1], filter(windows, protein == prot), prot, "SCALLOP", kb)
  ex <- cis_instruments(rows, prot, "SCALLOP", scallop_p_thresh, clump_r2, lead_only = lead_only)
  if (is.null(ex)) {
    logwarn("SCALLOP ", prot, ": no cis variant at p < ", scallop_p_thresh, " -- no instrument (report as not instrumentable)")
    next
  }
  sc[[prot]] <- ex
  if (RUN_LD_SENSITIVITY && !lead_only) {
    exl <- cis_instruments(rows, prot, "SCALLOP", scallop_p_thresh, ld_sens_r2, set_label = paste0(" [r2<", ld_sens_r2, "]"))
    if (!is.null(exl)) exposure_ld_list[[paste0("SCALLOP_", prot)]] <- exl
  }
}
exposures[["SCALLOP"]] <- bind_rows(sc)

# ---- deCODE ----
dec_list <- list()
for (dp in intersect(names(decode_files), mr_proteins$protein[mr_proteins$source == "deCODE"])) {
  set_step(paste0("deCODE ", dp, " cis instruments"))
  f <- decode_files[[dp]]
  if (is.na(f) || !file.exists(f)) { logwarn("deCODE ", dp, ": file not set/found -- skipped (", f, ")"); next }
  kb <- if (dp %in% names(cis_window_kb_override)) cis_window_kb_override[[dp]] else decode_cis_kb
  rows <- cis_window_rows(f, filter(windows, protein == dp), dp, "deCODE", kb)
  lead_only <- dp %in% lead_only_proteins
  dec <- cis_instruments(rows, dp, "deCODE", decode_p_thresh, clump_r2, lead_only = lead_only)
  if (is.null(dec)) { logwarn("deCODE ", dp, ": no cis variant at p < ", decode_p_thresh, " -- no instrument (report as not instrumentable)"); next }
  dec_list[[dp]] <- dec
  if (RUN_LD_SENSITIVITY && !lead_only) {
    exl <- cis_instruments(rows, dp, "deCODE", decode_p_thresh, ld_sens_r2, set_label = paste0(" [r2<", ld_sens_r2, "]"))
    if (!is.null(exl)) exposure_ld_list[[paste0("deCODE_", dp)]] <- exl
  }
}
if (length(dec_list)) exposures[["deCODE"]] <- bind_rows(dec_list)

set_step("orient exposure betas positive and tidy types")
exposures <- lapply(exposures, function(d) {
  nflip <- sum(d$beta.exposure < 0, na.rm = TRUE)
  logdbg(d$source[1], ": ", nflip, "/", nrow(d), " SNP(s) flipped so the protein-increasing allele is the effect allele")
  d <- orient_positive(d)
  d$chr.exposure <- as.character(d$chr.exposure)
  d$pos.exposure <- suppressWarnings(as.numeric(d$pos.exposure))
  d$samplesize.exposure <- suppressWarnings(as.numeric(d$samplesize.exposure))
  d
})
exposure_all <- bind_rows(exposures)
logmsg("Exposure set: ", nrow(exposure_all), " SNP rows across ", n_distinct(exposure_all$id.exposure), " exposures")
exposure_all %>%
  group_by(id.exposure) %>%
  summarise(nsnp = n(), min_p = fmt_p(suppressWarnings(min(pval.exposure, na.rm = TRUE))),
            mean_F = round(mean((beta.exposure / se.exposure)^2, na.rm = TRUE), 1),
            n_pos_b37 = sum(!is.na(pos.exposure)), n_eaf = sum(!is.na(eaf.exposure)),
            snps = paste(SNP, collapse = ";"), .groups = "drop") %>%
  log_table()
exposure_all %>% write_csv(file.path(results_dir, "exposure_instruments_used.csv"))
logdbg("wrote exposure_instruments_used.csv")

tidy_exposure <- function(d) {
  d <- orient_positive(d)
  d$chr.exposure <- as.character(d$chr.exposure)
  d$pos.exposure <- suppressWarnings(as.numeric(d$pos.exposure))
  d$samplesize.exposure <- suppressWarnings(as.numeric(d$samplesize.exposure))
  d
}
exposure_ld <- if (length(exposure_ld_list)) bind_rows(lapply(exposure_ld_list, tidy_exposure)) else tibble()
if (RUN_LD_SENSITIVITY) {
  if (nrow(exposure_ld)) {
    logmsg("LD-aware sensitivity instruments (r2 < ", ld_sens_r2, "): ",
           paste0(names(table(exposure_ld$id.exposure)), " (", as.integer(table(exposure_ld$id.exposure)), ")", collapse = ", "))
    write_csv(exposure_ld, file.path(results_dir, "exposure_instruments_ld_sensitivity.csv"))
  } else logwarn("LD-aware sensitivity: no instrument sets built (needs the full SCALLOP or deCODE files)")
}

# ---------------------------------------------------------------------------
# 2. Outcome: read once, keep the columns needed
# ---------------------------------------------------------------------------
logsec("2. Outcome GWAS")
set_step("read outcome GWAS")
t_read <- Sys.time()
logmsg("Reading outcome GWAS once (", fmt_mb(outcome_file), ") -- this is usually the slowest step ...")
out_full <- fread_any(outcome_file, select = c("CHROM", "GENPOS", "SNP", "ALLELE0", "ALLELE1", "A1FREQ", "BETA", "SE", "P"), showProgress = VERBOSE)
logmsg("Outcome read: ", fmt_n(nrow(out_full)), " rows in ", elapsed(t_read), " | in memory: ", format(object.size(out_full), units = "auto"))
out_full[, CHROM := as.character(CHROM)]
set_step("index outcome by SNP")
t_key <- Sys.time()
setkey(out_full, SNP)
logdbg("setkey(SNP) done in ", elapsed(t_key))
if (VERBOSE) {
  logdbg("Outcome: ", length(unique(out_full$CHROM)), " chromosomes; ",
         fmt_n(sum(!startsWith(out_full$SNP, "rs"))), " IDs not starting with 'rs'; ",
         "min P = ", fmt_p(min(out_full$P, na.rm = TRUE)), "; ",
         fmt_n(sum(out_full$P < 5e-8, na.rm = TRUE)), " variants at P < 5e-8")
}
logmsg("Outcome rows: ", fmt_n(nrow(out_full)))

fmt_outcome <- function(rows) {
  if (!nrow(rows)) return(NULL)
  format_data(as.data.frame(rows), type = "outcome", snp_col = "SNP", beta_col = "BETA", se_col = "SE",
              effect_allele_col = "ALLELE1", other_allele_col = "ALLELE0", eaf_col = "A1FREQ", pval_col = "P",
              chr_col = "CHROM", pos_col = "GENPOS") %>%
    mutate(id.outcome = outcome_name, outcome = outcome_name)
}

lookup_outcome <- function(snps, chr = NULL, pos = NULL, label = "") {
  hit <- out_full[SNP %in% snps]
  n_rs <- n_distinct(hit$SNP)
  logdbg(label, ": outcome lookup by rsID found ", n_rs, "/", length(unique(snps)))
  # chr:pos (GRCh37) fallback for instruments whose rsID is not the REGENIE ID
  if (!is.null(chr)) {
    miss <- !(snps %in% hit$SNP) & !is.na(pos)
    n_nopos <- sum(!(snps %in% hit$SNP) & is.na(pos))
    if (n_nopos) logdbg(label, ": ", n_nopos, " missing SNP(s) have no GRCh37 position -- chr:pos fallback not possible")
    if (any(miss)) {
      keyd <- data.table(CHROM = as.character(chr[miss]), GENPOS = as.numeric(pos[miss]), target = snps[miss])
      byp <- merge(out_full, keyd, by = c("CHROM", "GENPOS"))
      logdbg(label, ": chr:pos fallback tried ", sum(miss), ", found ", n_distinct(byp$target),
             if (nrow(byp)) paste0(" (", paste0(byp$target, " = ", byp$SNP, collapse = ", "), ")") else "")
      if (nrow(byp)) { byp[, SNP := target]; byp[, target := NULL]; hit <- rbind(hit, byp, fill = TRUE) }
    }
  }
  hit <- unique(hit, by = c("SNP", "ALLELE0", "ALLELE1"))
  multi <- hit[, .N, by = SNP][N > 1]
  if (nrow(multi)) logwarn(label, ": multiple outcome rows (multi-allelic?) for ", paste(multi$SNP, collapse = ", "))
  hit
}

# ---------------------------------------------------------------------------
# 3. Proxies with allele mapping (LDlinkR, EUR, GRCh37)
# ---------------------------------------------------------------------------
proxy_tbl <- if (file.exists(proxy_cache)) read_csv(proxy_cache, show_col_types = FALSE) else tibble()
logmsg("LDproxy cache: ", if (nrow(proxy_tbl)) paste0(nrow(proxy_tbl), " rows for ", n_distinct(proxy_tbl$query), " query SNP(s)") else "empty / not found",
       " (", proxy_cache, ")")

get_proxies <- function(rs) {
  if (nrow(proxy_tbl) && rs %in% proxy_tbl$query) {
    px <- filter(proxy_tbl, query == rs)
    logdbg("    ", rs, ": ", nrow(px), " proxies (r2 >= ", proxy_r2_min, ") from cache")
    return(px)
  }
  if (LDproxytoken == "") { logwarn("No LDPROXY_TOKEN; cannot proxy ", rs); return(tibble()) }
  t <- Sys.time()
  logdbg("    ", rs, ": querying LDlink LDproxy (EUR, GRCh37) ...")
  px <- tryCatch(LDproxy(rs, pop = "EUR", r2d = "r2", token = LDproxytoken, genome_build = "grch37"),
                 error = function(e) { logwarn("LDproxy failed for ", rs, ": ", conditionMessage(e)); NULL })
  if (is.null(px) || !"RS_Number" %in% names(px)) {
    logwarn("    ", rs, ": LDproxy returned no usable table after ", elapsed(t),
            if (!is.null(px)) paste0(" (LDlink said: ", paste(head(unlist(px), 2), collapse = " "), ")") else "")
    return(tibble())
  }
  n_raw <- nrow(px)
  px <- as_tibble(px) %>% transmute(query = rs, RS_Number, Coord, R2 = as.numeric(R2), Correlated_Alleles) %>% filter(R2 >= proxy_r2_min, RS_Number != rs)
  logdbg("    ", rs, ": LDproxy returned ", n_raw, " variants in ", elapsed(t), "; ", nrow(px), " with r2 >= ", proxy_r2_min)
  proxy_tbl <<- bind_rows(proxy_tbl, px)
  write_csv(proxy_tbl, proxy_cache)
  px
}

# Correlated_Alleles e.g. "A=G,C=T": query allele A travels with proxy allele G.
proxy_to_target <- function(orow, corr) {
  pairs <- str_split(corr, ",")[[1]] %>% str_split("=")
  if (length(pairs) != 2) return(NULL)
  map <- setNames(c(pairs[[1]][1], pairs[[2]][1]), c(pairs[[1]][2], pairs[[2]][2]))   # proxy allele -> query allele
  a1 <- map[orow$ALLELE1]; a0 <- map[orow$ALLELE0]
  if (any(is.na(c(a1, a0)))) return(NULL)
  orow$ALLELE1 <- unname(a1); orow$ALLELE0 <- unname(a0)
  orow
}

build_outcome_for <- function(exp_dat, label) {
  o <- lookup_outcome(exp_dat$SNP, exp_dat$chr.exposure, exp_dat$pos.exposure, label)
  miss <- setdiff(exp_dat$SNP, o$SNP)
  logmsg(label, ": ", nrow(exp_dat) - length(miss), "/", nrow(exp_dat), " instrument(s) found directly in outcome",
         if (length(miss)) paste0("; need proxy: ", paste(miss, collapse = ", ")) else "")
  proxy_log <- tibble()
  for (rs in miss) {
    .ctx$step <- paste0("proxy search for ", rs)
    px <- get_proxies(rs)
    if (!nrow(px)) {
      logwarn(label, ": ", rs, " -- no proxies with r2 >= ", proxy_r2_min, "; SNP will be lost")
      proxy_log <- bind_rows(proxy_log, tibble(target = rs, proxy = NA, r2 = NA, status = "no proxy")); next
    }
    px <- px %>% mutate(chr = sub("^chr", "", str_split_i(Coord, ":", 1)), pos = as.numeric(str_split_i(Coord, ":", 2))) %>% arrange(desc(R2))
    found <- FALSE; n_absent <- 0L; n_mapfail <- 0L
    for (k in seq_len(nrow(px))) {
      cand <- out_full[SNP == px$RS_Number[k]]
      if (!nrow(cand)) cand <- out_full[CHROM == px$chr[k] & GENPOS == px$pos[k]]
      if (!nrow(cand)) { n_absent <- n_absent + 1L; next }
      mapped <- proxy_to_target(cand[1], px$Correlated_Alleles[k])
      if (is.null(mapped)) {
        n_mapfail <- n_mapfail + 1L
        logdbg("      ", px$RS_Number[k], " (r2 = ", round(px$R2[k], 3), "): allele mapping failed (Correlated_Alleles = ",
               px$Correlated_Alleles[k], "; outcome ALLELE1/ALLELE0 = ", cand$ALLELE1[1], "/", cand$ALLELE0[1], ")")
        next
      }
      logmsg(label, ": ", rs, " -> proxy ", px$RS_Number[k], " (r2 = ", round(px$R2[k], 3), ", ", px$Correlated_Alleles[k],
             "; outcome ", cand$ALLELE1[1], "/", cand$ALLELE0[1], " mapped to ", mapped$ALLELE1, "/", mapped$ALLELE0,
             "; skipped ", n_absent, " not in outcome, ", n_mapfail, " unmappable)")
      mapped$A1FREQ <- NA_real_          # proxy frequency does not describe the target allele
      mapped$SNP <- rs
      o <- rbind(o, mapped, fill = TRUE)
      proxy_log <- bind_rows(proxy_log, tibble(target = rs, proxy = px$RS_Number[k], r2 = px$R2[k], status = "proxy used"))
      found <- TRUE; break
    }
    if (!found) {
      logwarn(label, ": ", rs, " -- ", nrow(px), " proxies tried, none usable (", n_absent, " not in outcome, ",
              n_mapfail, " allele-mapping failures); SNP will be lost")
      proxy_log <- bind_rows(proxy_log, tibble(target = rs, proxy = NA, r2 = NA, status = "no proxy in outcome"))
    }
  }
  fo <- fmt_outcome(o)
  logdbg(label, ": outcome rows after format_data: ", if (is.null(fo)) 0 else nrow(fo))
  list(outcome = fo, proxy_log = proxy_log)
}

# ---------------------------------------------------------------------------
# 4. MR per exposure
# ---------------------------------------------------------------------------
min_detectable_or <- function(r2, n_cases, n_controls, power = 0.8, alpha = 0.05) {
  if (any(is.na(c(r2, n_cases, n_controls))) || r2 <= 0) return(NA_real_)
  n <- n_cases + n_controls; phi <- n_cases / n
  exp((qnorm(1 - alpha / 2) + qnorm(power)) / sqrt(n * phi * (1 - phi) * r2))
}

logsec("4. MR per exposure")
results <- list(); proxy_logs <- list(); harmonised <- list()
ids <- unique(exposure_all$id.exposure)
logmsg(length(ids), " exposures to run: ", paste(ids, collapse = ", "))

with_context_logging({
  for (i in seq_along(ids)) {
    id <- ids[i]; .ctx$id <- id; t_id <- Sys.time()
    exp_dat <- filter(exposure_all, id.exposure == id)
    logmsg(strrep("-", 72))
    logmsg(sprintf("[%d/%d] %s (%d SNP)", i, length(ids), id, nrow(exp_dat)))
    log_table(transmute(exp_dat, SNP, chr = chr.exposure, pos_b37 = pos.exposure, EA = effect_allele.exposure,
                        OA = other_allele.exposure, eaf = round(eaf.exposure, 3), beta = signif(beta.exposure, 3),
                        se = signif(se.exposure, 3), p = fmt_p(pval.exposure),
                        F = round((beta.exposure / se.exposure)^2, 1)), "DEBUG")
    
    set_step("build outcome (lookup + proxies)")
    ob <- build_outcome_for(exp_dat, id)
    proxy_logs[[id]] <- mutate(ob$proxy_log, id.exposure = id)
    if (is.null(ob$outcome)) { logwarn(id, ": no outcome data -- skipped"); next }
    
    set_step("harmonise")
    act <- if (assume_forward_strand) 1 else if (all(is.na(exp_dat$eaf.exposure))) 3 else 2
    pal <- exp_dat$SNP[paste0(exp_dat$effect_allele.exposure, exp_dat$other_allele.exposure) %in% c("AT", "TA", "CG", "GC")]
    if (length(pal)) logmsg(id, ": palindromic ", paste(pal, collapse = ","), " -> harmonise action = ", act)
    logdbg(id, ": harmonise_data action = ", act, " (",
           c("assume forward strand", "drop palindromes with ambiguous eaf", "drop all palindromes")[act], ")")
    dat <- harmonise_data(exp_dat, ob$outcome, action = act)
    lost <- setdiff(exp_dat$SNP, dat$SNP)
    if (length(lost)) logwarn(id, ": not in harmonised data (no outcome row / allele mismatch): ", paste(lost, collapse = ", "))
    drop <- dat[!dat$mr_keep, , drop = FALSE]
    if (nrow(drop)) logwarn(id, ": harmonisation removed ", nrow(drop), "/", nrow(dat), ": ",
                            paste0(drop$SNP, " (palindromic = ", drop$palindromic, ", ambiguous = ", drop$ambiguous, ")", collapse = "; "))
    dat <- filter(dat, mr_keep)
    if (!nrow(dat)) { logwarn(id, ": nothing left after harmonisation -- skipped"); next }
    logmsg(id, ": ", nrow(dat), "/", nrow(exp_dat), " SNP(s) harmonised and kept")
    log_table(transmute(dat, SNP, EA = effect_allele.exposure, OA = other_allele.exposure,
                        b_exp = signif(beta.exposure, 3), b_out = signif(beta.outcome, 3), se_out = signif(se.outcome, 3),
                        p_out = fmt_p(pval.outcome), eaf_exp = round(eaf.exposure, 3), eaf_out = round(eaf.outcome, 3),
                        wald_OR = round(exp(beta.outcome / beta.exposure), 3)), "DEBUG")
    harmonised[[id]] <- dat
    
    res <- list()
    set_step("MR estimates")
    res[["mr"]] <- mr(dat) %>%
      mutate(ci_lower = b - 1.96 * se, ci_upper = b + 1.96 * se,
             or_95ci = paste0(round(exp(b), 2), " [", round(exp(ci_lower), 2), ",", round(exp(ci_upper), 2), "]")) %>%
      select(-outcome, -exposure)
    for (r in seq_len(nrow(res$mr)))
      logmsg(sprintf("  %-27s nsnp = %-2d OR = %s  p = %s", res$mr$method[r], as.integer(res$mr$nsnp[r]),
                     fmt_or(res$mr$b[r], res$mr$se[r]), fmt_p(res$mr$pval[r])))
    if (nrow(dat) > 1) {
      set_step("heterogeneity")
      res[["hetero"]] <- mr_heterogeneity(dat) %>% rename(pval = Q_pval) %>% select(-outcome, -exposure, -Q_df)
      for (r in seq_len(nrow(res$hetero)))
        logmsg(sprintf("  Cochran's Q (%s): Q = %.2f, p = %s", res$hetero$method[r], res$hetero$Q[r], fmt_p(res$hetero$pval[r])))
    } else logdbg(id, ": 1 SNP -- heterogeneity not estimable")
    if (nrow(dat) > 2) {
      set_step("MR-Egger intercept")
      res[["pleio"]] <- mr_pleiotropy_test(dat) %>% select(-outcome, -exposure)
      logmsg(sprintf("  MR-Egger intercept = %.4f (SE %.4f), p = %s", res$pleio$egger_intercept[1], res$pleio$se[1], fmt_p(res$pleio$pval[1])))
    } else logdbg(id, ": < 3 SNPs -- MR-Egger intercept not estimable")
    if (!is.na(n_cases) && !is.na(n_controls)) {
      set_step("Steiger directionality")
      dat_s <- dat %>% mutate(samplesize.outcome = n_cases + n_controls, ncase.outcome = n_cases, ncontrol.outcome = n_controls,
                              units.outcome = "log odds", prevalence.outcome = n_cases / (n_cases + n_controls),
                              eaf.exposure = coalesce(eaf.exposure, eaf.outcome))
      res[["steiger"]] <- tryCatch(directionality_test(dat_s) %>% select(-outcome, -exposure),
                                   error = function(e) { logwarn(id, ": Steiger failed: ", conditionMessage(e)); NULL })
      if (!is.null(res$steiger))
        logmsg(sprintf("  Steiger: r2 exposure = %.2e, r2 outcome = %.2e, correct direction = %s, p = %s",
                       res$steiger$snp_r2.exposure[1], res$steiger$snp_r2.outcome[1],
                       res$steiger$correct_causal_direction[1], fmt_p(res$steiger$steiger_pval[1])))
    }
    set_step("plots")
    plot_or_warn <- function(name, expr) tryCatch(expr, error = function(e) { logwarn(id, ": ", name, " plot failed: ", conditionMessage(e)); NULL })
    res[["scatter"]] <- plot_or_warn("scatter", mr_scatter_plot(res[["mr"]], dat))
    single <- mr_singlesnp(dat)
    res[["forest"]] <- plot_or_warn("forest", mr_forest_plot(single))
    res[["funnel"]] <- plot_or_warn("funnel", mr_funnel_plot(single))
    
    set_step("write outputs")
    stem <- file.path(results_dir, paste0(id, "_vs_", outcome_name, "_cis"))
    saveRDS(res, paste0(stem, ".RDS"))
    written <- paste0(basename(stem), ".RDS")
    for (k in c("mr", "hetero", "pleio", "steiger")) if (!is.null(res[[k]])) {
      write_csv(res[[k]], paste0(stem, "_", k, ".csv")); written <- c(written, paste0("_", k, ".csv"))
    }
    write_csv(dat, paste0(stem, "_harmonised.csv")); written <- c(written, "_harmonised.csv")
    logdbg(id, ": wrote ", paste(written, collapse = ", "))
    results[[id]] <- res
    logmsg(id, ": finished in ", elapsed(t_id))
  }
})
.ctx$id <- "-"
skipped <- setdiff(ids, names(results))
logmsg("MR loop complete: ", length(results), "/", length(ids), " exposures with results",
       if (length(skipped)) paste0(" | no result: ", paste(skipped, collapse = ", ")) else "")

# ---------------------------------------------------------------------------
# 5. Summary: primary estimate per exposure, FDR, Bonferroni, power, direction
# ---------------------------------------------------------------------------
logsec("5. Summary")
set_step("build summary table")
summ <- imap_dfr(results, function(res, id) {
  m <- res$mr
  prim <- if (any(m$method == "Inverse variance weighted")) filter(m, method == "Inverse variance weighted") else filter(m, method == "Wald ratio")
  dat <- harmonised[[id]]
  f <- if (length(unique(dat$id.exposure))) (dat$beta.exposure / dat$se.exposure)^2 else NA
  eaf <- coalesce(dat$eaf.exposure, dat$eaf.outcome)
  r2 <- sum(2 * eaf * (1 - eaf) * dat$beta.exposure^2, na.rm = TRUE)   # betas are per SD of protein
  if (any(is.na(eaf))) logwarn(id, ": eaf missing for ", sum(is.na(eaf)), " SNP(s) -- r2 / power underestimated")
  tibble(id.exposure = id, source = str_split_i(id, "_", 1), protein = sub("^[^_]+_", "", id),
         method = prim$method[1], nsnp = prim$nsnp[1], b = prim$b[1], se = prim$se[1], pval = prim$pval[1],
         OR = exp(prim$b[1]), OR_lo = exp(prim$b[1] - 1.96 * prim$se[1]), OR_hi = exp(prim$b[1] + 1.96 * prim$se[1]),
         F_mean = mean(f, na.rm = TRUE), r2_instrument = r2,
         min_detectable_OR_80pct = min_detectable_or(r2, n_cases, n_controls),
         snps = paste(dat$SNP, collapse = ";"),
         egger_p = if (!is.null(res$pleio)) res$pleio$pval[1] else NA_real_,
         Q_p = if (!is.null(res$hetero)) res$hetero$pval[res$hetero$method == "Inverse variance weighted"][1] else NA_real_)
})

if (nrow(summ)) {
  summ <- summ %>%
    mutate(family = case_when(source %in% c("SCALLOP", "deCODE") ~ "primary (non-UKB)", TRUE ~ "other")) %>%
    group_by(family) %>%
    mutate(n_tests = n(), bonferroni_p = 0.05 / n_tests, bonferroni_sig = pval < bonferroni_p,
           fdr = p.adjust(pval, "BH")) %>% ungroup() %>%
    mutate(direction = if_else(b > 0, "higher protein -> higher AKI", "higher protein -> lower AKI")) %>%
    arrange(family, pval)
  
  logmsg("Primary estimates (sorted by family, p):")
  summ %>% transmute(protein, source, method = recode(method, "Inverse variance weighted" = "IVW"), nsnp,
                     OR = sprintf("%.2f [%.2f, %.2f]", OR, OR_lo, OR_hi), p = fmt_p(pval), fdr = fmt_p(fdr),
                     bonf = bonferroni_sig, F = round(F_mean, 1), minOR80 = round(min_detectable_OR_80pct, 2),
                     dir = if_else(b > 0, "+", "-")) %>%
    log_table()
  for (fam in unique(summ$family)) {
    s <- filter(summ, family == fam)
    logmsg(fam, ": ", nrow(s), " tests | p < 0.05: ", sum(s$pval < 0.05), " | FDR < 0.05: ", sum(s$fdr < 0.05),
           " | Bonferroni (p < ", signif(s$bonferroni_p[1], 2), "): ", sum(s$bonferroni_sig),
           " | OR > 1: ", sum(s$b > 0), "/", nrow(s))
  }
  
  set_step("write summary files")
  write_csv(summ, file.path(results_dir, "00_summary_primary_estimates.csv"))
  bind_rows(proxy_logs) %>% write_csv(file.path(results_dir, "00_proxy_log.csv"))
  logdbg("wrote 00_summary_primary_estimates.csv and 00_proxy_log.csv")
  
  set_step("forest plot")
  p <- summ %>% mutate(lab = paste0(protein, " (", source, ")")) %>%
    ggplot(aes(x = OR, y = fct_reorder(lab, OR), colour = family)) +
    geom_vline(xintercept = 1, linetype = 2, colour = "grey50") +
    geom_errorbarh(aes(xmin = OR_lo, xmax = OR_hi), height = 0) + geom_point() +
    scale_x_log10() + labs(x = paste0("OR for ", outcome_name, " per SD higher protein (95% CI)"), y = NULL, colour = NULL) +
    theme_bw() + theme(legend.position = "bottom")
  ggsave(file.path(results_dir, "00_forest_primary_estimates.png"), p, width = 7, height = 0.3 * nrow(summ) + 2, dpi = 300)
  logdbg("wrote 00_forest_primary_estimates.png")
  logmsg("Summary written: ", nrow(summ), " exposures")
} else logwarn("No MR results -- summary, proxy log and forest plot not written")

# ---------------------------------------------------------------------------
# 5b. LD-aware sensitivity: r2 < ld_sens_r2 cis instruments, IVW and MR-Egger with the LD correlation matrix
# ---------------------------------------------------------------------------
run_ld_sensitivity <- function(outcome_for, outcome_label, out_dir, pct = FALSE) {
  if (!RUN_LD_SENSITIVITY || !nrow(exposure_ld)) return(invisible(NULL))
  if (!requireNamespace("MendelianRandomization", quietly = TRUE)) {
    logwarn("MendelianRandomization not installed -- LD-aware sensitivity skipped. install.packages('MendelianRandomization')")
    return(invisible(NULL))
  }
  logmsg("LD-aware sensitivity (", outcome_label, "): instruments clumped at r2 < ", ld_sens_r2,
         "; IVW and MR-Egger with the LD correlation matrix (1000 Genomes EUR)")
  rows <- list()
  for (id in unique(exposure_ld$id.exposure)) {
    .ctx$id <- paste0("LD sens ", id, " -> ", outcome_label)
    exp_dat <- filter(exposure_ld, id.exposure == id)
    lab <- paste0(id, " -> ", outcome_label, " [r2<", ld_sens_r2, "]")
    if (nrow(exp_dat) < 2) { logmsg(lab, ": only 1 variant -- same as the main analysis, skipped"); next }
    set_step("outcome rows (LD sensitivity)")
    out <- outcome_for(exp_dat, id)
    if (is.null(out) || !nrow(out)) { logwarn(lab, ": no outcome data -- skipped"); next }
    act <- if (assume_forward_strand) 1 else if (all(is.na(exp_dat$eaf.exposure))) 3 else 2
    dat <- harmonise_data(exp_dat, out, action = act)
    log_harmonise_drops(dat, lab)
    dat <- filter(dat, mr_keep)
    if (nrow(dat) < 2) { logmsg(lab, ": < 2 variants after harmonisation -- skipped"); next }
    set_step("LD matrix (LD sensitivity)")
    t <- Sys.time()
    ld <- tryCatch(ieugwasr::ld_matrix(dat$SNP, with_alleles = TRUE, pop = "EUR", bfile = plink_bfile, plink_bin = plink_bin),
                   error = function(e) { logwarn(lab, ": LD matrix failed: ", conditionMessage(e)); NULL })
    if (is.null(ld)) next
    h <- tryCatch(TwoSampleMR:::harmonise_ld_dat(dat, ld), error = function(e) { logwarn(lab, ": aligning LD matrix failed: ", conditionMessage(e)); NULL })
    if (is.null(h) || nrow(h$x) < 2) { logwarn(lab, ": < 2 variants in the LD reference -- skipped"); next }
    x <- h$x; ldm <- h$ld
    logdbg(lab, ": LD matrix for ", nrow(x), " variants in ", elapsed(t), "; max |r| off-diagonal = ",
           round(max(abs(ldm[upper.tri(ldm)])), 3))
    set_step("correlated IVW / MR-Egger")
    mri <- MendelianRandomization::mr_input(bx = x$beta.exposure, bxse = x$se.exposure, by = x$beta.outcome, byse = x$se.outcome,
                                            corr = ldm, exposure = id, outcome = outcome_label, snps = x$SNP)
    ivw <- tryCatch(MendelianRandomization::mr_ivw(mri, correl = TRUE),
                    error = function(e) { logwarn(lab, ": correlated IVW failed: ", conditionMessage(e)); NULL })
    if (is.null(ivw)) next
    eg <- if (nrow(x) >= 3) tryCatch(MendelianRandomization::mr_egger(mri, correl = TRUE),
                                     error = function(e) { logwarn(lab, ": correlated MR-Egger failed: ", conditionMessage(e)); NULL }) else NULL
    het <- ivw@Heter.Stat
    r <- tibble(id.exposure = id, source = str_split_i(id, "_", 1), protein = sub("^[^_]+_", "", id), outcome = outcome_label,
                nsnp = nrow(x), b_ivw = ivw@Estimate, se_ivw = ivw@StdError, p_ivw = ivw@Pvalue,
                Q = if (length(het) >= 1) het[1] else NA_real_, Q_p = if (length(het) >= 2) het[2] else NA_real_,
                b_egger = if (!is.null(eg)) eg@Estimate else NA_real_, p_egger = if (!is.null(eg)) eg@Pvalue.Est else NA_real_,
                egger_intercept = if (!is.null(eg)) eg@Intercept else NA_real_, p_intercept = if (!is.null(eg)) eg@Pvalue.Int else NA_real_,
                snps = paste(x$SNP, collapse = ";"))
    eff <- if (pct) sprintf("%+.2f%% eGFR [%+.2f, %+.2f]", (exp(r$b_ivw) - 1) * 100, (exp(r$b_ivw - 1.96 * r$se_ivw) - 1) * 100,
                            (exp(r$b_ivw + 1.96 * r$se_ivw) - 1) * 100)
    else sprintf("OR %.3f [%.3f, %.3f]", exp(r$b_ivw), exp(r$b_ivw - 1.96 * r$se_ivw), exp(r$b_ivw + 1.96 * r$se_ivw))
    logmsg(sprintf("  %s: nsnp = %d, correlated IVW %s p = %s | Q p = %s | Egger intercept p = %s",
                   lab, r$nsnp, eff, fmt_p(r$p_ivw), fmt_p(r$Q_p), fmt_p(r$p_intercept)))
    rows[[id]] <- r
  }
  .ctx$id <- "-"
  s <- bind_rows(rows)
  if (!nrow(s)) { logwarn("LD-aware sensitivity (", outcome_label, "): no estimates"); return(invisible(NULL)) }
  s <- s %>% mutate(fdr = p.adjust(p_ivw, "BH"))
  fn <- file.path(out_dir, paste0("00_ld_sensitivity_", gsub("[^A-Za-z0-9]", "", outcome_label), ".csv"))
  write_csv(s, fn)
  logmsg("LD-aware sensitivity (", outcome_label, ") written: ", basename(fn), " (", nrow(s), " proteins with >= 2 variants)")
  invisible(s)
}

if (RUN_LD_SENSITIVITY) {
  logsec("5b. LD-aware sensitivity (protein -> AKI)")
  run_ld_sensitivity(function(exp_dat, id) build_outcome_for(exp_dat, id)$outcome, outcome_name, results_dir, pct = FALSE)
}

# ---------------------------------------------------------------------------
# 6. Optional coloc.abf (protein cis window vs outcome), matched by rsID
# ---------------------------------------------------------------------------
if (RUN_COLOC) {
  logsec("6. Colocalisation (coloc.abf)")
  suppressPackageStartupMessages(library(coloc))
  logmsg("coloc ", as.character(packageVersion("coloc")), " | window +/- ", coloc_window_kb, " kb | priors p1 = 1e-4, p2 = 1e-4, p12 = 1e-5")
  if (is.na(n_cases) || is.na(n_controls)) stop("Set n_cases and n_controls for coloc (case fraction).")
  s_frac <- n_cases / (n_cases + n_controls)
  read_region <- function(path, chr38, lo, hi) {
    t <- Sys.time()
    logdbg("    reading ", basename(path), " (", fmt_mb(path), ") ...")
    d <- fread_any(path, showProgress = FALSE); nm <- tolower(names(d)); names(d) <- nm
    pick <- function(o) intersect(o, nm)[1]
    c_chr <- pick(c("hm_chrom", "chromosome", "chrom")); c_pos <- pick(c("hm_pos", "base_pair_location", "pos"))
    c_rs <- pick(c("hm_rsid", "rsid", "rsids")); c_b <- pick(c("hm_beta", "beta")); c_se <- pick(c("standard_error", "se"))
    c_ea <- pick(c("hm_effect_allele", "effect_allele", "effectallele")); c_oa <- pick(c("hm_other_allele", "other_allele", "otherallele"))
    c_f <- pick(c("hm_effect_allele_frequency", "effect_allele_frequency", "impmaf")); c_n <- pick(c("n"))
    picks <- c(chr = c_chr, pos = c_pos, rsid = c_rs, beta = c_b, se = c_se, ea = c_ea, oa = c_oa, freq = c_f, n = c_n)
    logdbg("    ", fmt_n(nrow(d)), " rows read in ", elapsed(t), "; columns: ", paste(names(picks), picks, sep = "=", collapse = ", "))
    if (any(is.na(picks[1:7]))) stop(basename(path), ": could not find column(s) ", paste(names(picks[1:7])[is.na(picks[1:7])], collapse = ", "))
    d <- d[gsub("^chr", "", as.character(get(c_chr))) == as.character(chr38) & get(c_pos) >= lo & get(c_pos) <= hi]
    out <- data.table(snp = sub(",.*$", "", d[[c_rs]]), ea = toupper(d[[c_ea]]), oa = toupper(d[[c_oa]]),
                      beta = as.numeric(d[[c_b]]), se = as.numeric(d[[c_se]]),
                      maf = if (!is.na(c_f)) pmin(as.numeric(d[[c_f]]), 1 - as.numeric(d[[c_f]])) else NA_real_,
                      n = if (!is.na(c_n)) as.numeric(d[[c_n]]) else NA_real_)[grepl("^rs", snp) & se > 0]
    logdbg("    region chr", chr38, ":", fmt_n(lo), "-", fmt_n(hi), ": ", nrow(d), " variants; ", nrow(out), " with rsID and se > 0")
    out
  }
  coloc_one <- function(prot_dt, label, n_prot) {
    m <- merge(prot_dt, out_full[, .(snp = SNP, A1 = ALLELE1, A0 = ALLELE0, b_o = BETA, se_o = SE, f_o = A1FREQ)], by = "snp")
    n_merge <- nrow(m)
    m <- m[(ea == A1 & oa == A0) | (ea == A0 & oa == A1)]
    n_allele <- nrow(m)
    m[ea == A0, b_o := -b_o]
    m[is.na(maf), maf := pmin(f_o, 1 - f_o)]
    m <- unique(m[maf > 0.001], by = "snp")
    logdbg("    ", label, ": ", nrow(prot_dt), " region SNPs -> ", n_merge, " in outcome -> ", n_allele,
           " allele-matched -> ", nrow(m), " after MAF > 0.001 / dedup (N protein = ", n_prot, ")")
    if (nrow(m) < 50) { logwarn("coloc ", label, ": only ", nrow(m), " shared SNPs -- skipped"); return(NULL) }
    r <- coloc.abf(list(snp = m$snp, beta = m$beta, varbeta = m$se^2, type = "quant", N = n_prot, MAF = m$maf),
                   list(snp = m$snp, beta = m$b_o, varbeta = m$se_o^2, type = "cc", s = s_frac, N = n_cases + n_controls, MAF = m$maf),
                   p1 = 1e-4, p2 = 1e-4, p12 = 1e-5)
    top <- r$results$snp[which.max(r$results$SNP.PP.H4)]
    logmsg(sprintf("  coloc %s: nsnps = %d, PP.H3 = %.3f, PP.H4 = %.3f, top H4 SNP = %s",
                   label, as.integer(r$summary["nsnps"]), r$summary["PP.H3.abf"], r$summary["PP.H4.abf"], top))
    as_tibble(as.list(r$summary)) %>% mutate(exposure = label, top_snp = top)
  }
  coloc_res <- list()
  set_step("list SCALLOP files")
  gcst <- list.files(scallop_dir, pattern = "\\.tsv(\\.gz)?$", full.names = TRUE, recursive = TRUE)
  logmsg("coloc: ", length(gcst), " SCALLOP summary-statistics file(s) found in ", scallop_dir)
  scallop_map <- mr_proteins %>% filter(source == "SCALLOP") %>% select(protein, scallop_gcst)
  with_context_logging({
    for (k in seq_len(nrow(scallop_map))) {
      prot <- scallop_map$protein[k]; accn <- scallop_map$scallop_gcst[k]
      .ctx$id <- paste0("coloc SCALLOP_", prot); t_k <- Sys.time()
      logmsg(sprintf("[coloc %d/%d] %s (%s)", k, nrow(scallop_map), prot, accn))
      w <- filter(windows, protein == prot)
      f <- gcst[str_detect(basename(gcst), fixed(accn))]
      if (!length(f)) { logwarn("coloc: no file containing ", accn, " (", prot, ") in ", scallop_dir); next }
      set_step("read SCALLOP region")
      pr <- read_region(f[1], w$chr_b38, w$start_b38 - coloc_window_kb * 1e3, w$end_b38 + coloc_window_kb * 1e3)
      n_prot <- median(pr$n, na.rm = TRUE); if (is.na(n_prot)) { n_prot <- 14000; logdbg("    no N column -- using N = 14000") }
      set_step("coloc.abf")
      coloc_res[[prot]] <- coloc_one(pr, paste0("SCALLOP_", prot), n_prot)
      logdbg("    ", prot, " coloc finished in ", elapsed(t_k))
    }
    for (dp in intersect(names(decode_files), mr_proteins$protein[mr_proteins$source == "deCODE"])) {
      f <- decode_files[[dp]]
      if (is.na(f) || !file.exists(f)) next
      .ctx$id <- paste0("coloc deCODE_", dp)
      logmsg("[coloc] deCODE ", dp)
      w <- filter(windows, protein == dp)
      set_step("read deCODE region")
      pr <- read_region(f, w$chr_b38, w$start_b38 - coloc_window_kb * 1e3, w$end_b38 + coloc_window_kb * 1e3)
      n_prot <- median(pr$n, na.rm = TRUE); if (is.na(n_prot)) { n_prot <- decode_n; logdbg("    no N column -- using N = ", decode_n) }
      set_step("coloc.abf")
      coloc_res[[paste0("deCODE_", dp)]] <- coloc_one(pr, paste0("deCODE_", dp), n_prot)
    }
  })
  .ctx$id <- "-"
  bind_rows(coloc_res) %>% write_csv(file.path(results_dir, "00_coloc_results.csv"))
  logmsg("coloc written for ", length(coloc_res), " exposures")
} else logdbg("coloc skipped (RUN_COLOC = FALSE)")

# ---------------------------------------------------------------------------
# 7. Kidney traits (helpers first): eGFR forward MR and reverse MR (AKI / eGFR -> protein)
# ---------------------------------------------------------------------------
# rsID lookup; at multi-allelic sites keep the row whose alleles match the AKI instrument
lookup_sumstats <- function(pdt, alleles, label) {
  hit <- std_rows(pdt[SNP %in% alleles$SNP])
  if (!nrow(hit)) return(hit)
  hit <- merge(hit, alleles, by = "SNP")
  hit[, allele_match := as.integer((ALLELE1 == ea & ALLELE0 == oa) | (ALLELE1 == oa & ALLELE0 == ea))]
  ndup <- sum(duplicated(hit$SNP))
  if (ndup) logdbg(label, ": ", ndup, " duplicate rsID row(s) (multi-allelic); keeping the allele-matched row")
  setorder(hit, SNP, -allele_match)
  hit <- unique(hit, by = "SNP")
  mm <- hit$SNP[hit$allele_match == 0]
  if (length(mm)) logdbg(label, ": alleles differ from AKI for ", paste(mm, collapse = ", "), " (harmonise_data will try strand flips or drop)")
  hit[, c("ea", "oa", "allele_match") := NULL]
  hit
}

# Fallback when LD clumping is unavailable: keep the smallest-p SNP, drop anything within kb on the same chromosome
distance_prune <- function(ex, kb) {
  ex <- ex[order(ex$pval.exposure), , drop = FALSE]
  chr <- as.character(ex$chr.exposure); pos <- as.numeric(ex$pos.exposure)
  keep <- logical(nrow(ex))
  for (i in seq_len(nrow(ex))) keep[i] <- !any(keep & chr == chr[i] & abs(pos - pos[i]) < kb * 1000, na.rm = TRUE)
  ex[keep, , drop = FALSE]
}

# Generic instrument builder. h = rows already at P < thr, outcome-style columns (SNP, CHROM, GENPOS, ALLELE1, ALLELE0,
# A1FREQ, BETA, SE, P, optional N). Filters MAF / rsID, LD-clumps (per chromosome when large), writes a CSV.
clump_chunked <- function(ex, lab, prune_kb) {
  chunks <- if (nrow(ex) > 5000) split(ex, ex$chr.exposure) else list(all = ex)
  if (length(chunks) > 1) logmsg(lab, ": clumping in ", length(chunks), " per-chromosome chunks")
  out <- list()
  for (k in names(chunks)) {
    d <- chunks[[k]]
    if (nrow(d) == 1) { out[[k]] <- d; next }
    cl <- tryCatch(clump_data(d, clump_kb = clump_kb, clump_r2 = clump_r2, bfile = plink_bfile, plink_bin = plink_bin),
                   error = function(e) { logwarn(lab, ": clumping failed", if (length(chunks) > 1) paste0(" (chr ", k, ")"), ": ", conditionMessage(e)); NULL })
    if (is.null(cl) || !nrow(cl)) {
      logwarn(lab, ": DISTANCE pruning instead (one SNP per ", prune_kb, " kb, by p)", if (length(chunks) > 1) paste0(" for chr ", k), ". Set OPENGWAS_JWT or plink_bfile for LD clumping.")
      cl <- distance_prune(d, prune_kb)
    }
    if (length(chunks) > 1) logdbg(lab, ": chr ", k, ": ", nrow(d), " -> ", nrow(cl))
    out[[k]] <- cl
  }
  bind_rows(out)
}

build_instruments <- function(h, thr, lab, exposure_name, out_dir, prune_kb, file_tag) {
  set_step(paste0("select ", exposure_name, " instruments (", lab, ")"))
  logmsg(lab, ": ", fmt_n(nrow(h)), " ", exposure_name, " variant(s) at P < ", thr)
  if (!nrow(h)) { logwarn(lab, ": no variants pass -- skipped"); return(NULL) }
  h <- copy(h)
  h[, maf := pmin(A1FREQ, 1 - A1FREQ)]
  n0 <- nrow(h); h <- h[!is.na(maf) & maf >= reverse_min_maf]
  n1 <- nrow(h); h <- h[grepl("^rs", SNP)]
  logmsg(lab, ": ", fmt_n(nrow(h)), " left after MAF >= ", reverse_min_maf, " (", n0 - n1, " removed) and requiring an rsID (", n1 - nrow(h), " removed)")
  if (!nrow(h)) { logwarn(lab, ": nothing left -- skipped"); return(NULL) }
  logdbg(lab, ": top variants before clumping:")
  log_table(head(h[order(P), .(SNP, CHROM, GENPOS, A1 = ALLELE1, A0 = ALLELE0, freq = round(A1FREQ, 3),
                               beta = signif(BETA, 3), se = signif(SE, 3), p = fmt_p(P))], 10), "DEBUG")
  ex <- format_data(as.data.frame(h), type = "exposure", snp_col = "SNP", beta_col = "BETA", se_col = "SE",
                    effect_allele_col = "ALLELE1", other_allele_col = "ALLELE0", eaf_col = "A1FREQ", pval_col = "P",
                    chr_col = "CHROM", pos_col = "GENPOS", samplesize_col = if ("N" %in% names(h)) "N" else "samplesize") %>%
    mutate(id.exposure = exposure_name, exposure = exposure_name)
  if (nrow(ex) > 1) {
    set_step(paste0("clump ", exposure_name, " instruments (", lab, ")"))
    logmsg(lab, ": clumping ", fmt_n(nrow(ex)), " SNPs (r2 < ", clump_r2, ", ", clump_kb, " kb) via ",
           if (is.null(plink_bfile)) "OpenGWAS API" else "local PLINK", " ...")
    t <- Sys.time()
    n_before <- nrow(ex)
    ex <- clump_chunked(ex, lab, prune_kb)
    logmsg(lab, ": clumping took ", elapsed(t), "; ", fmt_n(n_before - nrow(ex)), " SNP(s) removed")
  }
  f <- (ex$beta.exposure / ex$se.exposure)^2
  logmsg(lab, ": ", nrow(ex), " independent instrument(s); mean F = ", round(mean(f), 1), ", min F = ", round(min(f), 1))
  if (any(f < 10)) logwarn(lab, ": ", sum(f < 10), " instrument(s) with F < 10 (weak)")
  log_table(transmute(ex, SNP, chr = chr.exposure, pos_b37 = pos.exposure, EA = effect_allele.exposure, OA = other_allele.exposure,
                      eaf = round(eaf.exposure, 3), beta = signif(beta.exposure, 3), se = signif(se.exposure, 3),
                      p = fmt_p(pval.exposure), F = round(f, 1)), if (nrow(ex) > 30) "DEBUG" else "INFO")
  write_csv(ex, file.path(out_dir, paste0(exposure_name, "_instruments_", file_tag, ".csv")))
  ex
}

# rsID lookup in a get_sumstats() table, then LDlink proxies (allele-mapped) for anything missing
.no_proxy <- new.env(); .no_proxy$rs <- character()
lookup_with_proxies <- function(raw, alleles, label, use_proxies = TRUE) {
  rows <- lookup_sumstats(raw, alleles, label)
  miss <- setdiff(alleles$SNP, rows$SNP)
  logmsg(label, ": ", nrow(rows), "/", nrow(alleles), " SNP(s) found directly",
         if (length(miss)) paste0("; missing ", length(miss), if (length(miss) <= 20) paste0(": ", paste(miss, collapse = ", ")) else "") else "")
  proxied <- character(); plog <- list()
  if (length(miss) && use_proxies) {
    set_step(paste0("proxies (", label, ")"))
    for (rs in miss) {
      if (rs %in% .no_proxy$rs) { logdbg("    ", rs, ": no proxies (already checked)"); next }
      px <- get_proxies(rs)
      if (!nrow(px)) {
        logwarn(label, ": ", rs, " -- no LD proxies with r2 >= ", proxy_r2_min, "; SNP lost")
        .no_proxy$rs <- c(.no_proxy$rs, rs)
        plog[[length(plog) + 1]] <- tibble(target = rs, proxy = NA_character_, r2 = NA_real_, status = "no proxy"); next
      }
      px <- arrange(px, desc(R2))
      cand_all <- std_rows(raw[SNP %in% px$RS_Number])
      found <- FALSE; n_mapfail <- 0L
      for (j in seq_len(nrow(px))) {
        cand <- cand_all[SNP == px$RS_Number[j]]
        if (!nrow(cand)) next
        mapped <- proxy_to_target(cand[1], px$Correlated_Alleles[j])
        if (is.null(mapped)) { n_mapfail <- n_mapfail + 1L; next }
        logmsg(label, ": ", rs, " -> proxy ", px$RS_Number[j], " (r2 = ", round(px$R2[j], 3), ", ", px$Correlated_Alleles[j],
               "; ", cand$ALLELE1[1], "/", cand$ALLELE0[1], " mapped to ", mapped$ALLELE1, "/", mapped$ALLELE0, ")")
        mapped$A1FREQ <- NA_real_; mapped$SNP <- rs
        rows <- rbind(rows, mapped, fill = TRUE)
        proxied <- c(proxied, rs)
        plog[[length(plog) + 1]] <- tibble(target = rs, proxy = px$RS_Number[j], r2 = px$R2[j], status = "proxy used")
        found <- TRUE; break
      }
      if (!found) {
        logwarn(label, ": ", rs, " -- ", nrow(px), " proxies, ", nrow(cand_all), " present, ", n_mapfail, " allele-mapping failures; SNP lost")
        plog[[length(plog) + 1]] <- tibble(target = rs, proxy = NA_character_, r2 = NA_real_, status = "no proxy present")
      }
    }
  }
  list(rows = rows, proxied = proxied, proxy_log = bind_rows(plog))
}

# Outcome formatting for std_rows() tables
fmt_std_outcome <- function(rows, id, name) {
  o <- format_data(as.data.frame(rows), type = "outcome", snp_col = "SNP", beta_col = "BETA", se_col = "SE",
                   effect_allele_col = "ALLELE1", other_allele_col = "ALLELE0", eaf_col = "A1FREQ",
                   pval_col = "P", samplesize_col = "N") %>%
    mutate(id.outcome = id, outcome = name)
  if (!"eaf.outcome" %in% names(o)) o$eaf.outcome <- NA_real_
  if (!"samplesize.outcome" %in% names(o)) o$samplesize.outcome <- NA_real_
  o
}

# Says WHY harmonise_data dropped a SNP (shows both allele pairs)
log_harmonise_drops <- function(dat, label) {
  drop <- dat[!dat$mr_keep, , drop = FALSE]
  if (nrow(drop)) logwarn(label, ": harmonisation removed ", nrow(drop), "/", nrow(dat), ": ",
                          paste0(drop$SNP, " (exposure ", drop$effect_allele.exposure, "/", drop$other_allele.exposure,
                                 " vs outcome ", drop$effect_allele.outcome, "/", drop$other_allele.outcome,
                                 if (any(drop$palindromic)) paste0(", palindromic = ", drop$palindromic) else "", ")", collapse = "; "))
}

download_to <- function(url, dest, label) {
  old_to <- getOption("timeout"); options(timeout = max(7200, old_to)); on.exit(options(timeout = old_to))
  t <- Sys.time()
  logmsg(label, ": downloading ", url, " ...")
  rc <- tryCatch(download.file(url, dest, mode = "wb", quiet = !VERBOSE),
                 error = function(e) { logwarn(label, ": download failed: ", conditionMessage(e)); 1L })
  if (rc != 0) { unlink(dest); return(FALSE) }
  logmsg(label, ": downloaded ", basename(dest), " (", fmt_mb(dest), ") in ", elapsed(t))
  TRUE
}

# ---------------------------------------------------------------------------
# eGFR (Stanzick 2021) files: find locally, else use egfr_urls, else look for links on the CKDGen page
# ---------------------------------------------------------------------------
egfr_locate_files <- function() {
  dir.create(egfr_dir, recursive = TRUE, showWarnings = FALSE)
  pats <- c(crea = "crea", cys = "cys", bun = "bun")
  scan <- function() {
    f <- list.files(egfr_dir, full.names = TRUE, recursive = TRUE)
    f[!grepl("\\.(pdf|html?|md|zip|rds|csv)$|readme", f, ignore.case = TRUE)]
  }
  pick <- function(f) vapply(names(pats), function(k) {
    rel <- sub(egfr_dir, "", f, fixed = TRUE)
    h <- f[grepl(pats[[k]], rel, ignore.case = TRUE)]
    if (length(h)) h[1] else NA_character_
  }, character(1))
  files <- pick(scan())
  need <- names(files)[is.na(files)]
  if (length(need) && DOWNLOAD_EGFR) {
    urls <- egfr_urls[need]
    if (any(is.na(urls))) {
      logmsg("eGFR: looking for download links on ", egfr_page, " ...")
      html <- tryCatch(paste(readLines(egfr_page, warn = FALSE), collapse = " "),
                       error = function(e) { logwarn("eGFR: could not read ", egfr_page, ": ", conditionMessage(e)); "" })
      links <- regmatches(html, gregexpr('href="[^"]+"', html))[[1]]
      links <- unique(sub('"$', "", sub('^href="', "", links)))
      links <- links[grepl("\\.(gz|zip|txt|tsv)(\\?.*)?$", links, ignore.case = TRUE)]
      host  <- sub("^(https?://[^/]+).*$", "\\1", egfr_page)
      links <- ifelse(grepl("^https?://", links), links, paste0(host, ifelse(startsWith(links, "/"), "", "/"), links))
      logdbg("eGFR: ", length(links), " candidate link(s) on the page", if (length(links)) paste0(": ", paste(basename(links), collapse = ", ")) else "")
      for (k in need[is.na(urls)]) {
        lp <- if (k == "crea") egfr_crea_link_pattern else pats[[k]]
        h <- links[grepl(lp, basename(links), ignore.case = TRUE)]
        if (length(h)) { urls[[k]] <- h[1]; logdbg("eGFR ", k, ": using link ", h[1]) }
      }
    }
    for (k in need) {
      if (is.na(urls[[k]])) { logwarn("eGFR: no local file or download link found for ", k); next }
      dest <- file.path(egfr_dir, paste0(k, "_", sub("\\?.*$", "", basename(urls[[k]]))))
      if (download_to(urls[[k]], dest, paste0("eGFR ", k)) && grepl("\\.zip$", dest, ignore.case = TRUE)) {
        unzip(dest, exdir = file.path(egfr_dir, k)); logdbg("eGFR ", k, ": unzipped into ", file.path(egfr_dir, k))
      }
    }
    files <- pick(scan())
  }
  for (k in names(files)) logmsg("eGFR ", k, " file: ", if (is.na(files[[k]])) "NOT AVAILABLE" else paste0(files[[k]], " (", fmt_mb(files[[k]]), ")"))
  if (any(is.na(files)))
    logwarn("eGFR: missing file(s) for ", paste(names(files)[is.na(files)], collapse = ", "), ". Download the Stanzick 2021 eGFRcrea / eGFRcys / BUN ",
            "summary statistics from ", egfr_page, " into ", egfr_dir, " (file or folder names must contain 'crea', 'cys' or 'bun'), ",
            "or paste direct links into egfr_urls.")
  files
}

# Keep eGFRcrea instruments supported by eGFRcys (same direction) or BUN (opposite direction), one-sided p < egfr_kidney_filter_p
# -- an approximation of the Stanzick 2021 "likely kidney-function relevant" classification
kidney_filter <- function(ex, cys_rows, bun_rows) {
  align <- function(rows) {
    m <- merge(data.table(SNP = ex$SNP, ea = ex$effect_allele.exposure, oa = ex$other_allele.exposure),
               rows[, .(SNP, ALLELE1, ALLELE0, BETA, P)], by = "SNP", all.x = TRUE)
    m[, b := fifelse(ALLELE1 == ea & ALLELE0 == oa, BETA, fifelse(ALLELE1 == oa & ALLELE0 == ea, -BETA, NA_real_))]
    m <- unique(m[order(is.na(b))], by = "SNP")
    m[match(ex$SNP, m$SNP)]
  }
  cy <- align(cys_rows); bu <- align(bun_rows)
  p2 <- 2 * egfr_kidney_filter_p                          # one-sided p < x  <=>  two-sided p < 2x in the expected direction
  cys_ok <- (!is.na(cy$b) & sign(cy$b) == sign(ex$beta.exposure) & cy$P < p2) %in% TRUE
  bun_ok <- (!is.na(bu$b) & sign(bu$b) == -sign(ex$beta.exposure) & bu$P < p2) %in% TRUE
  logmsg("eGFR kidney filter: ", nrow(ex), " instruments | eGFRcys support: ", sum(cys_ok), " | BUN support: ", sum(bun_ok),
         " | both: ", sum(cys_ok & bun_ok), " | neither: ", sum(!cys_ok & !bun_ok),
         " | not found in eGFRcys: ", sum(is.na(cy$b)), ", in BUN: ", sum(is.na(bu$b)))
  ex[cys_ok | bun_ok, , drop = FALSE]
}

# Read the eGFR files once: forward-outcome rows for the protein instruments (+proxies) and eGFR instrument sets.
# Result is cached (egfr_cache) so later runs don't touch the big files unless inputs/settings change.
egfr_prepare <- function(files, exp_alleles, out_dir) {
  finfo <- lapply(files, function(f) if (is.na(f)) NA else c(normalizePath(f), file.size(f), as.numeric(file.mtime(f))))
  key <- list(files = finfo, p = egfr_p_thresh, maf = reverse_min_maf, r2 = clump_r2, kb = clump_kb, prune = egfr_prune_kb,
              kf = egfr_kidney_filter_p, gc = use_gc_columns, snps = sort(unique(exp_alleles$SNP)), proxies = reverse_use_proxies, r2px = proxy_r2_min)
  if (!is.null(egfr_cache) && file.exists(egfr_cache)) {
    cached <- tryCatch(readRDS(egfr_cache), error = function(e) NULL)
    if (!is.null(cached) && identical(cached$key, key)) {
      logmsg("eGFR: using cached forward-outcome rows and instrument sets from ", basename(egfr_cache),
             " -- big files not read. Delete it to force a re-read.")
      return(cached)
    }
    logdbg("eGFR: cache exists but inputs/settings changed -- re-reading")
  }
  set_step("read eGFRcrea")
  raw <- get_sumstats(files[["crea"]], "eGFRcrea")
  n_med <- if ("n" %in% names(raw)) median(raw$n, na.rm = TRUE) else NA_real_
  logdbg("eGFRcrea: median N = ", n_med)
  
  set_step("eGFRcrea rows for the protein instruments (forward MR outcome)")
  lk <- lookup_with_proxies(raw, exp_alleles, "eGFRcrea (forward outcome)", TRUE)
  
  set_step("eGFRcrea instruments")
  sel <- if ("mlp" %in% names(raw)) which(raw$mlp > -log10(egfr_p_thresh)) else which(raw$p < egfr_p_thresh)
  h <- std_rows(raw[sel])
  rm(raw); invisible(gc(verbose = FALSE))
  sets <- list()
  ex_all <- build_instruments(h, egfr_p_thresh, "eGFRcrea all", "eGFRcrea", out_dir, egfr_prune_kb, "all")
  if (!is.null(ex_all)) {
    sets[["all"]] <- ex_all
    if (!is.na(files[["cys"]]) && !is.na(files[["bun"]])) {
      set_step("eGFRcys / BUN lookup for kidney-relevance filter")
      cys <- get_sumstats(files[["cys"]], "eGFRcys"); cys_rows <- std_rows(cys[SNP %in% ex_all$SNP]); rm(cys)
      bun <- get_sumstats(files[["bun"]], "BUN");     bun_rows <- std_rows(bun[SNP %in% ex_all$SNP]); rm(bun)
      invisible(gc(verbose = FALSE))
      kid <- kidney_filter(ex_all, cys_rows, bun_rows)
      if (nrow(kid)) {
        sets[["kidney"]] <- kid
        write_csv(kid, file.path(out_dir, "eGFRcrea_instruments_kidney.csv"))
      }
    } else logwarn("eGFR: eGFRcys and/or BUN file missing -- kidney-relevance filter skipped (only the 'all' instrument set)")
  }
  out <- list(key = key, fwd_rows = lk$rows, fwd_proxy_log = lk$proxy_log, sets = sets, n = n_med)
  if (!is.null(egfr_cache)) { saveRDS(out, egfr_cache); logdbg("eGFR: cached to ", egfr_cache) }
  out
}

# Forward MR: protein -> eGFRcrea (effect on ln(eGFR) per SD protein)
run_forward_egfr <- function(fwd_rows, n_egfr, out_dir) {
  logmsg("Forward MR protein -> eGFRcrea | beta = change in ln(eGFR) per SD higher protein; % = (exp(beta) - 1) x 100")
  ids <- unique(exposure_all$id.exposure); rows <- list()
  for (i in seq_along(ids)) {
    id <- ids[i]; .ctx$id <- paste0("eGFR fwd ", id)
    exp_dat <- filter(exposure_all, id.exposure == id)
    logmsg(strrep("-", 72))
    logmsg(sprintf("[eGFR forward %d/%d] %s (%d SNP)", i, length(ids), id, nrow(exp_dat)))
    o <- fwd_rows[SNP %in% exp_dat$SNP]
    if (!nrow(o)) { logwarn(id, ": instrument(s) not in eGFR GWAS -- skipped"); next }
    set_step("harmonise (eGFR forward)")
    act <- if (assume_forward_strand) 1 else if (all(is.na(exp_dat$eaf.exposure))) 3 else 2
    dat <- harmonise_data(exp_dat, fmt_std_outcome(o, "eGFRcrea", "eGFRcrea"), action = act)
    log_harmonise_drops(dat, id)
    dat <- filter(dat, mr_keep)
    if (!nrow(dat)) { logwarn(id, ": nothing left after harmonisation -- skipped"); next }
    log_table(transmute(dat, SNP, EA = effect_allele.exposure, OA = other_allele.exposure, b_exp = signif(beta.exposure, 3),
                        b_lnegfr = signif(beta.outcome, 3), se = signif(se.outcome, 3), p = fmt_p(pval.outcome),
                        eaf_exp = round(eaf.exposure, 3), eaf_egfr = round(eaf.outcome, 3)), "DEBUG")
    res <- list()
    set_step("MR estimates (eGFR forward)")
    res$mr <- mr(dat) %>%
      mutate(ci_lower = b - 1.96 * se, ci_upper = b + 1.96 * se,
             pct_change = (exp(b) - 1) * 100, pct_lo = (exp(ci_lower) - 1) * 100, pct_hi = (exp(ci_upper) - 1) * 100) %>%
      select(-outcome, -exposure)
    for (r in seq_len(nrow(res$mr)))
      logmsg(sprintf("  %-27s nsnp = %-2d beta = %.4f [%.4f, %.4f] ln(eGFR) = %+.2f%% eGFR [%+.2f, %+.2f]  p = %s",
                     res$mr$method[r], as.integer(res$mr$nsnp[r]), res$mr$b[r], res$mr$ci_lower[r], res$mr$ci_upper[r],
                     res$mr$pct_change[r], res$mr$pct_lo[r], res$mr$pct_hi[r], fmt_p(res$mr$pval[r])))
    if (nrow(dat) > 1) res$hetero <- mr_heterogeneity(dat) %>% rename(pval = Q_pval) %>% select(-outcome, -exposure, -Q_df)
    if (nrow(dat) > 2) res$pleio <- mr_pleiotropy_test(dat) %>% select(-outcome, -exposure)
    set_step("Steiger (eGFR forward)")
    dat_s <- dat %>% mutate(units.exposure = "SD", units.outcome = "ln(eGFR)",
                            samplesize.outcome = coalesce(as.numeric(samplesize.outcome), n_egfr),
                            eaf.exposure = coalesce(eaf.exposure, eaf.outcome), eaf.outcome = coalesce(eaf.outcome, eaf.exposure))
    res$steiger <- tryCatch(directionality_test(dat_s) %>% select(-outcome, -exposure),
                            error = function(e) { logwarn(id, ": Steiger failed: ", conditionMessage(e)); NULL })
    if (!is.null(res$steiger))
      logmsg(sprintf("  Steiger: r2 protein = %.2e, r2 eGFR = %.2e, correct direction = %s, p = %s",
                     res$steiger$snp_r2.exposure[1], res$steiger$snp_r2.outcome[1],
                     res$steiger$correct_causal_direction[1], fmt_p(res$steiger$steiger_pval[1])))
    stem <- file.path(out_dir, paste0(id, "_vs_eGFRcrea_cis"))
    saveRDS(res, paste0(stem, ".RDS"))
    for (k in c("mr", "hetero", "pleio", "steiger")) if (!is.null(res[[k]])) write_csv(res[[k]], paste0(stem, "_", k, ".csv"))
    write_csv(dat, paste0(stem, "_harmonised.csv"))
    m <- res$mr
    prim <- if (any(m$method == "Inverse variance weighted")) filter(m, method == "Inverse variance weighted") else filter(m, method == "Wald ratio")
    rows[[id]] <- tibble(id.exposure = id, source = str_split_i(id, "_", 1), protein = sub("^[^_]+_", "", id),
                         method = prim$method[1], nsnp = prim$nsnp[1], b = prim$b[1], se = prim$se[1], pval = prim$pval[1],
                         pct_change = prim$pct_change[1], pct_lo = prim$pct_lo[1], pct_hi = prim$pct_hi[1],
                         steiger_correct = if (!is.null(res$steiger)) res$steiger$correct_causal_direction[1] else NA,
                         snps = paste(dat$SNP, collapse = ";"))
  }
  .ctx$id <- "-"
  s <- bind_rows(rows)
  if (!nrow(s)) { logwarn("eGFR forward: no estimates"); return(invisible(NULL)) }
  s <- s %>% mutate(family = case_when(source %in% c("SCALLOP", "deCODE") ~ "primary (non-UKB)", TRUE ~ "other")) %>%
    group_by(family) %>% mutate(n_tests = n(), fdr = p.adjust(pval, "BH")) %>% ungroup() %>% arrange(family, pval)
  write_csv(s, file.path(out_dir, "00_forward_egfr_summary.csv"))
  logmsg("Forward protein -> eGFR estimates (% change in eGFR per SD higher protein):")
  s %>% transmute(protein, source, method = recode(method, "Inverse variance weighted" = "IVW"), nsnp,
                  pct = sprintf("%+.2f%% [%+.2f, %+.2f]", pct_change, pct_lo, pct_hi), p = fmt_p(pval), fdr = fmt_p(fdr),
                  steiger = steiger_correct) %>% log_table()
  logmsg("eGFR forward: ", nrow(s), " tests | p < 0.05: ", sum(s$pval < 0.05), " | FDR < 0.05: ", sum(s$fdr < 0.05),
         " | lower eGFR with higher protein: ", sum(s$b < 0), "/", nrow(s))
  p <- s %>% mutate(lab = paste0(protein, " (", source, ")")) %>%
    ggplot(aes(x = pct_change, y = fct_reorder(lab, pct_change))) +
    geom_vline(xintercept = 0, linetype = 2, colour = "grey50") +
    geom_errorbarh(aes(xmin = pct_lo, xmax = pct_hi), height = 0) + geom_point() +
    labs(x = "% change in eGFR per SD higher protein (95% CI)", y = NULL) + theme_bw()
  ggsave(file.path(out_dir, "00_forward_egfr_forest.png"), p, width = 7, height = 0.3 * nrow(s) + 2, dpi = 300)
  logmsg("eGFR forward summary written (00_forward_egfr_summary.csv, 00_forward_egfr_forest.png)")
  invisible(s)
}

# One reverse MR: exposure spec e (AKI or eGFR), instrument set lab, against one protein
run_reverse_one <- function(e, lab, tg, prot_rows, proxied, n_prot) {
  ex <- e$sets[[lab]]; aid <- paste0(e$name, " -> ", tg$id, " [", lab, "]")
  .ctx$step <- paste0("reverse ", e$name, " ", lab)
  pr <- prot_rows[SNP %in% ex$SNP]
  cis_snps <- pr[in_cis == TRUE, SNP]
  if (length(cis_snps)) {
    if (reverse_exclude_cis) {
      logwarn(aid, ": excluding ", length(cis_snps), " instrument(s) in the ", tg$protein, " cis window: ", paste(cis_snps, collapse = ", "))
      pr <- pr[in_cis == FALSE]
    } else logwarn(aid, ": ", length(cis_snps), " instrument(s) in the ", tg$protein, " cis window kept: ", paste(cis_snps, collapse = ", "))
  }
  logmsg(aid, ": ", nrow(pr), "/", nrow(ex), " instrument(s) available", if (any(pr$SNP %in% proxied)) paste0(" (", sum(pr$SNP %in% proxied), " via proxy)") else "")
  if (!nrow(pr)) { logwarn(aid, ": no instruments -- skipped"); return(NULL) }
  
  act <- if (assume_forward_strand) 1 else 2
  dat <- harmonise_data(ex, fmt_std_outcome(pr, tg$id, tg$protein), action = act)
  log_harmonise_drops(dat, aid)
  dat <- filter(dat, mr_keep)
  if (!nrow(dat)) { logwarn(aid, ": nothing left after harmonisation -- skipped"); return(NULL) }
  logmsg(aid, ": ", nrow(dat), " SNP(s) harmonised (action = ", act, ")")
  log_table(transmute(dat, SNP, EA = effect_allele.exposure, OA = other_allele.exposure,
                      b_exp = signif(beta.exposure, 3), b_prot = signif(beta.outcome, 3), se_prot = signif(se.outcome, 3),
                      p_prot = fmt_p(pval.outcome), eaf_exp = round(eaf.exposure, 3), eaf_prot = round(eaf.outcome, 3),
                      wald = signif(beta.outcome / beta.exposure, 3)), "DEBUG", max_rows = 30)
  
  res <- list()
  res$mr <- mr(dat) %>%
    mutate(ci_lower = b - 1.96 * se, ci_upper = b + 1.96 * se, b_scaled = b * e$scale_mult) %>%
    select(-outcome, -exposure)
  for (r in seq_len(nrow(res$mr)))
    logmsg(sprintf("  %-27s nsnp = %-3d beta = %.3f [%.3f, %.3f]  (%s: %+.3f SD)  p = %s", res$mr$method[r], as.integer(res$mr$nsnp[r]),
                   res$mr$b[r], res$mr$ci_lower[r], res$mr$ci_upper[r], e$scale_label, res$mr$b_scaled[r], fmt_p(res$mr$pval[r])))
  if (nrow(dat) > 1) {
    res$hetero <- mr_heterogeneity(dat) %>% rename(pval = Q_pval) %>% select(-outcome, -exposure, -Q_df)
    for (r in seq_len(nrow(res$hetero)))
      logmsg(sprintf("  Cochran's Q (%s): Q = %.2f, p = %s", res$hetero$method[r], res$hetero$Q[r], fmt_p(res$hetero$pval[r])))
  }
  if (nrow(dat) > 2) {
    res$pleio <- mr_pleiotropy_test(dat) %>% select(-outcome, -exposure)
    logmsg(sprintf("  MR-Egger intercept = %.4f (SE %.4f), p = %s", res$pleio$egger_intercept[1], res$pleio$se[1], fmt_p(res$pleio$pval[1])))
    res$loo <- mr_leaveoneout(dat) %>% select(-outcome, -exposure)
    logdbg("  leave-one-out: estimates range ", round(min(res$loo$b), 3), " to ", round(max(res$loo$b), 3),
           "; ", sum(res$loo$SNP != "All" & res$loo$p < 0.05), "/", sum(res$loo$SNP != "All"), " with p < 0.05")
  }
  
  dat_s <- if (e$type == "binary") {
    dat %>% mutate(units.exposure = "log odds", ncase.exposure = n_cases, ncontrol.exposure = n_controls,
                   samplesize.exposure = n_cases + n_controls, prevalence.exposure = n_cases / (n_cases + n_controls))
  } else {
    dat %>% mutate(units.exposure = e$units_short, samplesize.exposure = coalesce(as.numeric(samplesize.exposure), e$n))
  }
  dat_s <- dat_s %>% mutate(units.outcome = "SD", samplesize.outcome = coalesce(as.numeric(samplesize.outcome), n_prot),
                            eaf.outcome = coalesce(eaf.outcome, eaf.exposure))
  res$steiger <- tryCatch(directionality_test(dat_s) %>% select(-outcome, -exposure),
                          error = function(err) { logwarn(aid, ": Steiger failed: ", conditionMessage(err)); NULL })
  if (!is.null(res$steiger))
    logmsg(sprintf("  Steiger: r2 %s = %.2e, r2 protein = %.2e, correct direction (%s -> protein) = %s, p = %s",
                   e$name, res$steiger$snp_r2.exposure[1], res$steiger$snp_r2.outcome[1], e$name,
                   res$steiger$correct_causal_direction[1], fmt_p(res$steiger$steiger_pval[1])))
  sf <- tryCatch(steiger_filtering(dat_s), error = function(err) { logwarn(aid, ": per-SNP Steiger filtering failed: ", conditionMessage(err)); NULL })
  n_steiger_fail <- NA_integer_
  if (!is.null(sf)) {
    n_steiger_fail <- sum(!sf$steiger_dir, na.rm = TRUE)
    if (n_steiger_fail) {
      logwarn(aid, ": ", n_steiger_fail, " SNP(s) explain more variance in ", tg$protein, " than in ", e$name,
              if (n_steiger_fail <= 20) paste0(": ", paste(sf$SNP[!sf$steiger_dir], collapse = ", ")) else "")
      keep <- filter(sf, steiger_dir)
      if (nrow(keep)) {
        res$mr_steiger_filtered <- mr(keep, method_list = c("mr_wald_ratio", "mr_ivw")) %>% select(-outcome, -exposure)
        for (r in seq_len(nrow(res$mr_steiger_filtered)))
          logmsg(sprintf("  Steiger-filtered %-14s nsnp = %-3d beta = %.3f, p = %s", res$mr_steiger_filtered$method[r],
                         as.integer(res$mr_steiger_filtered$nsnp[r]), res$mr_steiger_filtered$b[r], fmt_p(res$mr_steiger_filtered$pval[r])))
      }
    } else logdbg("  per-SNP Steiger: all SNPs in the ", e$name, " -> protein direction")
  }
  
  plot_or_warn <- function(name, expr) tryCatch(expr, error = function(err) { logwarn(aid, ": ", name, " plot failed: ", conditionMessage(err)); NULL })
  res$scatter <- plot_or_warn("scatter", mr_scatter_plot(res$mr, dat))
  single <- mr_singlesnp(dat)
  res$forest <- plot_or_warn("forest", mr_forest_plot(single))
  res$funnel <- plot_or_warn("funnel", mr_funnel_plot(single))
  if (!is.null(res$loo)) res$loo_plot <- plot_or_warn("leave-one-out", mr_leaveoneout_plot(res$loo %>% mutate(exposure = e$name, outcome = tg$protein)))
  
  stem <- file.path(e$out_dir, paste0(e$name, "_vs_", tg$id, "_", sub("<", "", lab)))
  saveRDS(res, paste0(stem, ".RDS"))
  for (nm in c("mr", "hetero", "pleio", "steiger", "loo", "mr_steiger_filtered")) if (!is.null(res[[nm]])) write_csv(res[[nm]], paste0(stem, "_", nm, ".csv"))
  write_csv(dat, paste0(stem, "_harmonised.csv"))
  logdbg(aid, ": wrote ", basename(stem), "_*.csv / .RDS")
  
  m <- res$mr
  prim <- if (any(m$method == "Inverse variance weighted")) filter(m, method == "Inverse variance weighted") else filter(m, method == "Wald ratio")
  b_lo <- prim$b[1] - 1.96 * prim$se[1]; b_hi <- prim$b[1] + 1.96 * prim$se[1]
  tibble(exposure = e$name, set = lab, id.outcome = tg$id, protein = tg$protein, source = tg$source,
         method = prim$method[1], nsnp = prim$nsnp[1], b = prim$b[1], se = prim$se[1], pval = prim$pval[1], b_lo = b_lo, b_hi = b_hi,
         scale = e$scale_label, b_scaled = prim$b[1] * e$scale_mult,
         b_scaled_lo = min(b_lo * e$scale_mult, b_hi * e$scale_mult), b_scaled_hi = max(b_lo * e$scale_mult, b_hi * e$scale_mult),
         wm_p = if (any(m$method == "Weighted median")) m$pval[m$method == "Weighted median"][1] else NA_real_,
         egger_p = if (!is.null(res$pleio)) res$pleio$pval[1] else NA_real_,
         Q_p = if (!is.null(res$hetero)) res$hetero$pval[res$hetero$method == "Inverse variance weighted"][1] else NA_real_,
         steiger_correct = if (!is.null(res$steiger)) res$steiger$correct_causal_direction[1] else NA,
         n_steiger_fail = n_steiger_fail, n_cis_excluded = if (reverse_exclude_cis) length(cis_snps) else 0L,
         n_proxied = sum(dat$SNP %in% proxied), mean_F_exp = mean((dat$beta.exposure / dat$se.exposure)^2))
}

# ---------------------------------------------------------------------------
# 7. Kidney traits: eGFR forward MR, then reverse MR (AKI and/or eGFR -> protein)
# ---------------------------------------------------------------------------
if (RUN_REVERSE_MR || RUN_EGFR) {
  logsec("7. Kidney traits: protein -> eGFR, and reverse MR (AKI / eGFR -> protein)")
  rev_dir <- file.path(results_dir, "reverse")
  egfr_out <- file.path(results_dir, "egfr")
  for (d in c(rev_dir, egfr_out, file.path(egfr_out, "forward"), file.path(egfr_out, "reverse"))) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  logmsg("Settings: AKI p thresholds = ", paste(reverse_p_thresholds, collapse = ", "), " | eGFR p = ", egfr_p_thresh,
         " | min MAF = ", reverse_min_maf, " | exclude instruments within +/- ", reverse_cis_exclude_kb, " kb of the protein's gene = ",
         reverse_exclude_cis, " | proxies = ", reverse_use_proxies)
  rev_exposures <- list()
  
  # 7a. AKI instruments
  if (RUN_REVERSE_MR) {
    aki_instr <- list()
    for (thr in reverse_p_thresholds) {
      lab <- paste0("p<", format(thr)); .ctx$id <- paste0("AKI instruments ", lab)
      aki_instr[[lab]] <- build_instruments(out_full[!is.na(P) & P < thr], thr, lab, outcome_name, rev_dir, clump_kb, sub("<", "", lab))
    }
    aki_instr <- compact(aki_instr)
    if (length(aki_instr)) rev_exposures[[outcome_name]] <- list(
      name = outcome_name, type = "binary", sets = aki_instr, out_dir = rev_dir,
      scale_mult = log(2), scale_label = "per doubling of AKI odds")
    else logwarn("No AKI instruments at any threshold -- AKI reverse MR not run")
  }
  .ctx$id <- "-"
  
  # 7b. eGFR: files, forward MR (protein -> eGFR), instruments
  if (RUN_EGFR) {
    .ctx$id <- "eGFR"
    set_step("locate eGFR files")
    egfr_files <- egfr_locate_files()
    if (is.na(egfr_files[["crea"]])) {
      logwarn("eGFR: no eGFRcrea file -- eGFR forward and reverse MR skipped")
    } else {
      exp_alleles <- as.data.table(bind_rows(exposure_all, exposure_ld))[, .(SNP, ea = effect_allele.exposure, oa = other_allele.exposure)]
      exp_alleles <- unique(exp_alleles, by = "SNP")
      egfr <- egfr_prepare(egfr_files, exp_alleles, egfr_out)
      if (nrow(egfr$fwd_proxy_log)) write_csv(egfr$fwd_proxy_log, file.path(egfr_out, "forward", "00_forward_egfr_proxy_log.csv"))
      set_step("eGFR forward MR")
      run_forward_egfr(egfr$fwd_rows, egfr$n, file.path(egfr_out, "forward"))
      if (RUN_LD_SENSITIVITY) {
        set_step("eGFR forward LD-aware sensitivity")
        run_ld_sensitivity(function(exp_dat, id) {
          o <- egfr$fwd_rows[SNP %in% exp_dat$SNP]
          if (!nrow(o)) NULL else fmt_std_outcome(o, "eGFRcrea", "eGFRcrea")
        }, "eGFRcrea", file.path(egfr_out, "forward"), pct = TRUE)
      }
      if (length(egfr$sets)) {
        rev_exposures[["eGFRcrea"]] <- list(
          name = "eGFRcrea", type = "continuous", units_short = "ln(eGFR)", n = egfr$n, sets = egfr$sets,
          out_dir = file.path(egfr_out, "reverse"), scale_mult = log(0.9), scale_label = "per 10% lower eGFR")
        logmsg("eGFR reverse instrument sets: ", paste0(names(egfr$sets), " (", vapply(egfr$sets, nrow, 1L), " SNPs)", collapse = ", "),
               " | expected if reduced filtration raises a protein: beta < 0 per unit ln(eGFR), i.e. > 0 per 10% lower eGFR")
      } else logwarn("eGFR: no instruments -- eGFR reverse MR not run")
    }
    .ctx$id <- "-"
  }
  
  # The outcome GWAS is not needed from here on
  if (exists("out_full")) { rm(out_full); invisible(gc(verbose = FALSE)); logdbg("freed the outcome GWAS from memory") }
  
  # 7c. Protein GWAS files
  set_step("locate protein summary statistics")
  rev_targets <- mr_proteins %>% filter(source == "SCALLOP") %>% select(protein, scallop_gcst) %>%
    transmute(id = paste0("SCALLOP_", protein), protein, source = "SCALLOP", accession = scallop_gcst,
              path = NA_character_, n_default = 14824)
  for (dp in intersect(names(decode_files), mr_proteins$protein[mr_proteins$source == "deCODE"])) {
    f <- decode_files[[dp]]
    if (!is.na(f) && file.exists(f))
      rev_targets <- bind_rows(rev_targets, tibble(id = paste0("deCODE_", dp), protein = dp, source = "deCODE",
                                                   accession = NA_character_, path = f, n_default = decode_n))
  }
  if (length(rev_exposures)) {
    logmsg("Reverse-MR exposures: ", paste(names(rev_exposures), collapse = ", "), " | targets: ", nrow(rev_targets))
    if (DOWNLOAD_SCALLOP) dir.create(scallop_dir, recursive = TRUE, showWarnings = FALSE)
    for (k in which(rev_targets$source == "SCALLOP")) {
      acc <- rev_targets$accession[k]
      f <- find_scallop_file(acc)
      if (!length(f) && DOWNLOAD_SCALLOP) f <- download_scallop(acc, scallop_dir)
      if (length(f)) { rev_targets$path[k] <- f[1]; logdbg(rev_targets$id[k], " (", acc, "): ", basename(f[1]), " (", fmt_mb(f[1]), ")") }
    }
    no_file <- filter(rev_targets, is.na(path))
    if (nrow(no_file)) logwarn("No summary statistics for ", nrow(no_file), " protein(s), skipped: ",
                               paste0(no_file$protein, " (", no_file$accession, ")", collapse = ", "),
                               ". Put the GWAS Catalog files in ", scallop_dir, " or set DOWNLOAD_SCALLOP <- TRUE.")
    todo <- filter(rev_targets, !is.na(path))
    
    # 7d. Reverse MR: read each protein GWAS once, run every exposure / instrument set against it
    all_alleles <- rbindlist(lapply(rev_exposures, function(e) rbindlist(lapply(e$sets, function(ex)
      data.table(SNP = ex$SNP, ea = ex$effect_allele.exposure, oa = ex$other_allele.exposure)))))
    all_alleles <- unique(all_alleles, by = "SNP")
    logmsg(nrow(all_alleles), " distinct instrument SNP(s) across all exposures/sets will be looked up in each protein GWAS")
    rev_rows <- list(); rev_proxy_log <- list()
    with_context_logging({
      for (k in seq_len(nrow(todo))) {
        tg <- todo[k, ]; .ctx$id <- paste0("reverse ", tg$id); t_k <- Sys.time()
        logmsg(strrep("-", 72))
        logmsg(sprintf("[reverse %d/%d] %s -> %s (%s)", k, nrow(todo), paste(names(rev_exposures), collapse = " / "), tg$protein, tg$source))
        set_step("read protein GWAS")
        pdt <- get_sumstats(tg$path, tg$id)
        n_prot <- if ("n" %in% names(pdt)) median(pdt$n, na.rm = TRUE) else NA_real_
        if (is.na(n_prot)) { n_prot <- tg$n_default; logdbg(tg$id, ": no N column -- using N = ", n_prot) } else logdbg(tg$id, ": median N = ", n_prot)
        set_step("look up instruments")
        lk <- lookup_with_proxies(pdt, all_alleles, tg$id, reverse_use_proxies)
        prot_rows <- lk$rows
        if (nrow(lk$proxy_log)) rev_proxy_log[[tg$id]] <- mutate(lk$proxy_log, id.outcome = tg$id)
        w <- filter(windows, protein == tg$protein)
        if (nrow(w) == 1 && nrow(prot_rows)) {
          lo <- w$start_b38 - reverse_cis_exclude_kb * 1e3; hi <- w$end_b38 + reverse_cis_exclude_kb * 1e3
          prot_rows[, in_cis := !is.na(CHROM) & !is.na(GENPOS) & CHROM == as.character(w$chr_b38) & GENPOS >= lo & GENPOS <= hi]
        } else {
          if (nrow(prot_rows)) logwarn(tg$id, ": gene window not found (", nrow(w), " rows) -- cis check skipped")
          prot_rows[, in_cis := FALSE]
        }
        for (e in rev_exposures) for (lab in names(e$sets)) {
          r <- run_reverse_one(e, lab, tg, prot_rows, lk$proxied, n_prot)
          if (!is.null(r)) rev_rows[[length(rev_rows) + 1]] <- r
        }
        rm(pdt, prot_rows); drop_cached(tg$path); invisible(gc(verbose = FALSE))
        logmsg(tg$id, ": reverse MR finished in ", elapsed(t_k))
      }
    })
    .ctx$id <- "-"
    
    # 7e. Summaries, one per exposure
    set_step("reverse MR summaries")
    rev_summ <- bind_rows(rev_rows)
    if (length(rev_proxy_log)) bind_rows(rev_proxy_log) %>% write_csv(file.path(results_dir, "00_reverse_proxy_log.csv"))
    if (!nrow(rev_summ)) logwarn("No reverse MR estimates produced")
    for (en in unique(rev_summ$exposure)) {
      e <- rev_exposures[[en]]
      s <- filter(rev_summ, exposure == en) %>% group_by(set) %>% mutate(n_tests = n(), fdr = p.adjust(pval, "BH")) %>%
        ungroup() %>% arrange(set, pval)
      write_csv(s, file.path(e$out_dir, "00_reverse_summary.csv"))
      logmsg("Reverse MR ", en, " -> protein (", e$scale_label, ", SD of protein):")
      s %>% transmute(set, protein, source, method = recode(method, "Inverse variance weighted" = "IVW"), nsnp,
                      effect = sprintf("%+.3f [%+.3f, %+.3f]", b_scaled, b_scaled_lo, b_scaled_hi), p = fmt_p(pval), fdr = fmt_p(fdr),
                      wm_p = fmt_p(wm_p), egger_p = fmt_p(egger_p), Q_p = fmt_p(Q_p), steiger = steiger_correct,
                      steiger_fail = n_steiger_fail, cis_excl = n_cis_excluded, proxied = n_proxied) %>% log_table()
      for (st in unique(s$set)) {
        ss <- filter(s, set == st)
        logmsg(en, " [", st, "]: ", nrow(ss), " proteins | p < 0.05: ", sum(ss$pval < 0.05), " | FDR < 0.05: ", sum(ss$fdr < 0.05),
               " | Bonferroni (p < ", signif(0.05 / nrow(ss), 2), "): ", sum(ss$pval < 0.05 / nrow(ss)),
               " | positive (", e$scale_label, " -> higher protein): ", sum(ss$b_scaled > 0), "/", nrow(ss))
      }
      p_rev <- s %>% mutate(lab = paste0(protein, " (", source, ")")) %>%
        ggplot(aes(x = b_scaled, y = fct_reorder(lab, b_scaled))) +
        geom_vline(xintercept = 0, linetype = 2, colour = "grey50") +
        geom_errorbarh(aes(xmin = b_scaled_lo, xmax = b_scaled_hi), height = 0) + geom_point() +
        facet_wrap(~ set) + labs(x = paste0("SD change in protein ", e$scale_label, " (95% CI)"), y = NULL) + theme_bw()
      ggsave(file.path(e$out_dir, "00_reverse_forest.png"), p_rev, width = 4 + 3 * n_distinct(s$set),
             height = 0.3 * n_distinct(s$id.outcome) + 2, dpi = 300)
      logmsg("Reverse MR ", en, " summary written to ", e$out_dir)
    }
  } else logwarn("No reverse-MR exposures available -- reverse MR not run")
} else logdbg("kidney-trait analyses skipped (RUN_REVERSE_MR = FALSE and RUN_EGFR = FALSE)")
rm(list = ls(.sumstats_cache), envir = .sumstats_cache); invisible(gc(verbose = FALSE))   # free any summary statistics still held

logmsg(strrep("#", 72))
logmsg("Done in ", elapsed(.t0), " | ", .ctx$n_warn, " WARN line(s), ", .ctx$n_err, " ERROR line(s) | ",
       length(list.files(results_dir)), " files in ", results_dir)
logmsg("Full log: ", log_file)