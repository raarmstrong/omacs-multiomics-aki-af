# --------------------------------------------------------------------------------------------------
# scripts/07_mendelian_randomisation/mr_figures.R
#
# Forest plots of the MR estimates.
#
# Reads:  results_mr/filtered/ (summary CSVs from mr_analysis.R)
# Writes: results_mr/filtered/figures/
# Step:   run by hand: Rscript scripts/07_mendelian_randomisation/mr_figures.R
# --------------------------------------------------------------------------------------------------

#
# Publication figures for the OMACS MR analysis, drawn from the summary CSVs written by
# mr_analysis.R. No MR is re-run here: edit the settings below and re-source.
#
#   Panel A     protein -> postoperative AKI     00_summary_primary_estimates.csv
#   Panel B     protein -> eGFR                  egfr/forward/00_forward_egfr_summary.csv
#   Panel C     eGFR -> protein (fig13_sets)     egfr/reverse/00_reverse_summary.csv
#   Reverse     AKI -> protein                   reverse/00_reverse_summary.csv
#   Combined    panels A-C in one figure (horizontal and/or vertical layout)
#
# Output: <results_dir>/figures/*.<fmt> at <dpi> (png/tiff; pdf is vector)

suppressPackageStartupMessages(library(tidyverse))

# =============================================================================
# SETTINGS
# =============================================================================
results_dir <- file.path(Sys.getenv("MR_RESULTS_DIR", "results_mr"), "filtered")   # as in mr_analysis.R
fig_dir     <- file.path(results_dir, "figures")

# Protein order on the y axis (top to bottom). "estimate" = sorted by effect within each figure;
# "alphabetical"; or a character vector of protein names to use the same order everywhere.
protein_order <- "estimate"

highlight_fdr  <- TRUE     # filled points for FDR < 0.05, open grey points otherwise (explain in the caption)
show_estimates <- FALSE     # print "estimate (95% CI)" to the right of each plot
mark_decode    <- FALSE    # append a dagger to proteins instrumented from deCODE (FGF-23)
base_size      <- 11
width_in       <- 6.5      # single-panel width (inches)
fmt            <- c("png", "tiff")   # any of "png", "tiff", "pdf"
dpi            <- 600      # resolution for png/tiff (pdf is vector and ignores it)

# Combined figure: panels A-C
multi_layouts        <- c("horizontal", "vertical")   # draw one or both
multi_base_size      <- 9        # text size at the printed size; most journals want >= 7 pt
multi_width_h        <- 9      # horizontal layout width (in); ~183 mm, a full page width
multi_width_v        <- 4.5      # vertical layout width (in)
multi_show_estimates <- FALSE    # estimate text columns rarely fit in a three-panel figure
# Protein order shared by all three panels, so each row is one protein across A-C.
# One figure per entry: "grouped" (protein_groups below), "A", "B" or "C" (sorted by that
# panel's estimates), "alphabetical".
multi_orders  <- c("grouped", "C")
# Groups for "grouped", top to bottom; proteins listed top to bottom within each group.
# Names must match the 'protein' column; anything not listed goes in an "Other" group at the bottom.
protein_groups <- list(
  "Chemokines"               = c("CCL3", "CCL20", "CCL25", "CXCL9", "IL8"),
  "TNF superfamily"          = c("TNF", "TNFRSF9", "CD40"),
  "Interleukins"             = c("IL-17C"),
  "Growth factors"           = c("FGF-21", "FGF-23", "VEGFA"),
  "Proteases and inhibitors" = c("MMP-10", "CST5")
)
multi_complete_only <- TRUE   # TRUE: only proteins estimated in all three panels (others listed in the
# console, so the caption can say so); FALSE: keep them as empty rows

lab_aki_fwd  <- "Odds ratio per SD increase in protein level"
lab_egfr_fwd <- "Percentage change per SD increase in protein level"
lab_egfr_rev <- "Change in protein level (SD) per 10% lower eGFR"
lab_aki_rev  <- "Change in protein (SD) per doubling\nof the odds of AKI"
set_labels   <- c(all = "All eGFR instruments", kidney = "Kidney-supported instruments")
fig13_sets   <- c("all")   # eGFR -> protein instrument set(s) to plot: "all", "kidney", or c("all", "kidney")

# =============================================================================
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
msg <- function(...) message(format(Sys.time(), "%H:%M:%S "), ...)

read_req <- function(f) {
  p <- file.path(results_dir, f)
  if (!file.exists(p)) stop("Not found: ", p, " -- run mr_analysis.R first")
  msg("reading ", f)
  read_csv(p, show_col_types = FALSE)
}

label_protein <- function(d) {
  d %>% mutate(lab = if (mark_decode) if_else(source == "deCODE", paste0(protein, "†"), protein) else protein)
}

order_levels <- function(d, value_col) {
  if (identical(protein_order, "estimate")) {
    d %>% group_by(lab) %>% summarise(v = mean(.data[[value_col]]), .groups = "drop") %>% arrange(v) %>% pull(lab)
  } else if (identical(protein_order, "alphabetical")) {
    rev(sort(unique(d$lab)))
  } else {
    lv <- if (mark_decode) unique(d$lab[match(protein_order, d$protein)]) else protein_order
    lv <- c(lv[lv %in% d$lab], setdiff(unique(d$lab), lv))   # any protein not listed goes to the bottom
    rev(lv)
  }
}

fmt_ci <- function(est, lo, hi, digits = 2, suffix = "") {
  sprintf(paste0("%.", digits, "f%s (%.", digits, "f to %.", digits, "f)"), est, suffix, lo, hi)
}

# One forest panel. d needs: lab, est, lo, hi, fdr, txt
forest <- function(d, xlab, ref, log_x = FALSE, facet = NULL,
                   base = base_size, estimates = show_estimates) {
  d <- d %>% mutate(sig = if (highlight_fdr) fdr < 0.05 else TRUE)
  p <- ggplot(d, aes(y = lab, x = est)) +
    geom_vline(xintercept = ref, linetype = 2, colour = "grey55", linewidth = 0.4) +
    geom_linerange(aes(xmin = lo, xmax = hi, colour = sig), linewidth = 0.5) +
    geom_point(aes(shape = sig, colour = sig), size = 2, fill = "white", stroke = 0.6) +
    scale_colour_manual(values = c(`TRUE` = "black", `FALSE` = "grey45"), guide = "none") +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 21), guide = "none") +
    labs(x = xlab, y = NULL) +
    theme_classic(base_size = base) +
    theme(legend.position = "none", axis.text.y = element_text(colour = "black"),
          axis.text.x = element_text(colour = "black"), strip.background = element_blank(),
          strip.text = element_text(face = "bold"), plot.margin = margin(5, 10, 5, 5))
  if (log_x) p <- p + scale_x_log10()
  if (!is.null(facet)) p <- p + facet_wrap(as.formula(paste("~", facet)), nrow = 1)
  if (estimates) {
    # estimates in a text column at the right-hand edge of the panel
    p <- p + geom_text(aes(x = Inf, label = txt), hjust = 0, size = base / 3.6, colour = "grey20") +
      coord_cartesian(clip = "off") +
      theme(plot.margin = margin(5, 120, 5, 5))
  }
  p
}

save_fig <- function(p, name, width, height) {
  for (f in fmt) {
    fn <- file.path(fig_dir, paste0(name, ".", f))
    args <- list(filename = fn, plot = p, width = width, height = height, units = "in", dpi = dpi)
    if (f == "pdf")  args$device <- if (isTRUE(capabilities("cairo"))) cairo_pdf else grDevices::pdf
    if (f == "tiff") args$compression <- "lzw"   # lossless; uncompressed 600 dpi TIFFs run to tens of MB
    do.call(ggsave, args)
    msg(sprintf("wrote %s (%.2f x %.2f in)", fn, width, height))
  }
}

# height of one forest panel with n rows, scaled with the text size
panel_height <- function(n, base = base_size) (0.28 * n + 1.1) * base / 11

# -----------------------------------------------------------------------------
# Panel A: protein -> AKI
# -----------------------------------------------------------------------------
aki <- read_req("00_summary_primary_estimates.csv") %>%
  filter(family == "primary (non-UKB)") %>% label_protein() %>%
  transmute(lab, protein, source, est = OR, lo = OR_lo, hi = OR_hi, fdr,
            txt = fmt_ci(OR, OR_lo, OR_hi))
aki$lab <- factor(aki$lab, levels = order_levels(aki, "est"))
p12a <- forest(aki, lab_aki_fwd, ref = 1, log_x = TRUE)
save_fig(p12a, "mr_protein_to_aki", width_in, panel_height(nrow(aki)))

# -----------------------------------------------------------------------------
# Panel B: protein -> eGFR
# -----------------------------------------------------------------------------
egf <- read_req("egfr/forward/00_forward_egfr_summary.csv") %>%
  filter(family == "primary (non-UKB)") %>% label_protein() %>%
  transmute(lab, protein, source, est = pct_change, lo = pct_lo, hi = pct_hi, fdr,
            txt = fmt_ci(pct_change, pct_lo, pct_hi, suffix = "%"))
# same protein order as panel A; any protein not in panel A goes to the bottom (rather than becoming NA)
egf$lab <- factor(egf$lab, levels = c(rev(sort(setdiff(unique(egf$lab), levels(aki$lab)))),
                                      levels(aki$lab)[levels(aki$lab) %in% egf$lab]))
p12b <- forest(egf, lab_egfr_fwd, ref = 0)
save_fig(p12b, "mr_protein_to_egfr", width_in, panel_height(nrow(egf)))

# -----------------------------------------------------------------------------
# Panel C: eGFR -> protein, both instrument sets
# -----------------------------------------------------------------------------
rev_e <- read_req("egfr/reverse/00_reverse_summary.csv") %>% label_protein() %>%
  transmute(lab, protein, source, set = factor(set_labels[set], levels = set_labels),
            est = b_scaled, lo = b_scaled_lo, hi = b_scaled_hi, fdr,
            txt = fmt_ci(b_scaled, b_scaled_lo, b_scaled_hi))
rev_e <- rev_e %>% filter(set %in% set_labels[fig13_sets])
if (nrow(rev_e) == 0) stop("No rows for fig13_sets = ", paste(fig13_sets, collapse = ", "),
                           " -- check the 'set' column in egfr/reverse/00_reverse_summary.csv")
rev_e$lab <- factor(rev_e$lab, levels = order_levels(filter(rev_e, set == set_labels[[fig13_sets[length(fig13_sets)]]]), "est"))
if (length(fig13_sets) == 1) {
  p13 <- forest(rev_e, lab_egfr_rev, ref = 0)
  save_fig(p13, "mr_egfr_to_protein", width_in, panel_height(nrow(rev_e)))
} else {
  # two facets: print estimates only for the right-hand set so the text doesn't overlap
  p13 <- forest(rev_e %>% mutate(txt = if_else(set == set_labels[[fig13_sets[length(fig13_sets)]]], txt, "")),
                lab_egfr_rev, ref = 0, facet = "set")
  if (show_estimates) p13 <- p13 + theme(panel.spacing = unit(1.5, "lines"))
  save_fig(p13, "mr_egfr_to_protein", 1.6 * width_in, panel_height(n_distinct(rev_e$lab)))
}

# -----------------------------------------------------------------------------
# Combined figure: A = protein -> AKI, B = protein -> eGFR, C = eGFR -> protein
# -----------------------------------------------------------------------------
# All three panels share one protein order (multi_orders), so each row is the same protein
# across A-C. multi_complete_only decides whether proteins missing from a panel are left out
# or kept as empty rows.
# "grouped" adds group labels down the left of panel A (every panel in the vertical layout).
# Horizontal: protein names on panel A only. Vertical: on every panel.
if (!requireNamespace("patchwork", quietly = TRUE)) {
  msg("patchwork not installed -- combined figure skipped. install.packages('patchwork')")
} else {
  n_sets   <- length(fig13_sets)
  last_set <- set_labels[[fig13_sets[n_sets]]]
  
  # one row per protein label, with its group
  key <- bind_rows(lapply(list(aki, egf, rev_e), function(d) tibble(lab = as.character(d$lab), protein = d$protein))) %>%
    distinct()
  grp_of <- setNames(rep(names(protein_groups), lengths(protein_groups)), unlist(protein_groups))
  key <- key %>% mutate(group = coalesce(unname(grp_of[protein]), "Other"))
  grp_levels <- c(names(protein_groups), if (any(key$group == "Other")) "Other")
  unknown <- setdiff(unlist(protein_groups), key$protein)
  if (length(unknown)) msg("protein_groups entries not found in the results (check spelling): ",
                           paste(unknown, collapse = ", "))
  if (multi_complete_only) {
    complete <- Reduce(intersect, lapply(list(aki, egf, rev_e), function(d) unique(as.character(d$lab))))
    dropped  <- setdiff(key$lab, complete)
    if (length(dropped)) msg("combined figure: left out (not estimated in all three panels): ",
                             paste(dropped, collapse = ", "))
    key <- key %>% filter(lab %in% complete)
  }
  all_labs <- key$lab
  
  by_est <- function(d) d %>% mutate(lab = as.character(lab)) %>% group_by(lab) %>%
    summarise(v = mean(est), .groups = "drop") %>% arrange(v) %>% pull(lab)
  
  # factor levels, bottom to top
  shared_order <- function(o) {
    ord <- switch(o,
                  A = by_est(aki), B = by_est(egf), C = by_est(filter(rev_e, set == last_set)),
                  alphabetical = rev(sort(all_labs)),
                  grouped = {
                    top <- unlist(lapply(grp_levels, function(g) {
                      if (g == "Other") sort(key$lab[key$group == "Other"])
                      else key$lab[match(protein_groups[[g]], key$protein)]
                    }))
                    rev(unique(top[!is.na(top)]))
                  },
                  stop("unknown multi_orders entry '", o, "' -- use grouped, A, B, C or alphabetical"))
    ord <- ord[ord %in% all_labs]
    c(rev(sort(setdiff(all_labs, ord))), ord)   # anything not covered goes to the bottom
  }
  
  mp <- function(d, xlab, ref, lv, grouped, log_x = FALSE, facet = NULL, show_groups = TRUE) {
    d <- d %>% filter(as.character(lab) %in% lv) %>%
      mutate(lab = factor(as.character(lab), levels = lv))
    # every protein gets a row in every panel (empty if not estimated there), so rows line up
    rows <- tibble(lab = factor(lv, levels = lv))
    if (grouped) {
      gl <- function(l) factor(key$group[match(as.character(l), key$lab)], levels = grp_levels)
      d$group <- gl(d$lab); rows$group <- gl(rows$lab)
    }
    p <- forest(d, xlab, ref, log_x, facet = if (grouped) NULL else facet,
                base = multi_base_size, estimates = multi_show_estimates) +
      geom_blank(data = rows, aes(y = lab), inherit.aes = FALSE)
    if (grouped) {
      p <- p + facet_grid(rows = vars(group), cols = if (!is.null(facet)) vars(set) else NULL,
                          scales = "free_y", space = "free_y", switch = "y") +
        theme(strip.placement = "outside", panel.spacing.y = unit(0.6, "lines"),
              strip.text.y.left = if (show_groups) element_text(angle = 0, hjust = 1, face = "bold")
              else element_blank())
    } else {
      p <- p + scale_y_discrete(limits = lv, drop = FALSE)
    }
    p
  }
  
  c_dat <- if (n_sets > 1) rev_e %>% mutate(txt = if_else(set == last_set, txt, "")) else rev_e
  c_facet <- if (n_sets > 1) "set" else NULL
  no_y    <- theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
  tags    <- patchwork::plot_annotation(tag_levels = "A")
  tag_thm <- theme(plot.tag = element_text(face = "bold", size = multi_base_size + 2))
  
  for (o in multi_orders) {
    lv      <- shared_order(o)
    grouped <- identical(o, "grouped")
    ht      <- panel_height(length(lv), multi_base_size) +
      if (grouped) 0.1 * (n_distinct(key$group) - 1) else 0
    for (lay in multi_layouts) {
      if (lay == "horizontal") {
        # narrow panels: wrap long x-axis titles onto two lines
        wr <- function(x) str_wrap(x, width = 28)
        p <- patchwork::wrap_plots(
          mp(aki,   wr(lab_aki_fwd),  ref = 1, lv, grouped, log_x = TRUE),
          mp(egf,   wr(lab_egfr_fwd), ref = 0, lv, grouped, show_groups = FALSE) + no_y,
          mp(c_dat, wr(lab_egfr_rev), ref = 0, lv, grouped, facet = c_facet, show_groups = FALSE) + no_y,
          nrow = 1, widths = c(1, 1, n_sets)) + tags & tag_thm
        w <- multi_width_h
        h <- ht + 0.3 + if (n_sets > 1) 0.2 else 0
      } else if (lay == "vertical") {
        p <- patchwork::wrap_plots(
          mp(aki,   lab_aki_fwd,  ref = 1, lv, grouped, log_x = TRUE),
          mp(egf,   lab_egfr_fwd, ref = 0, lv, grouped),
          mp(c_dat, lab_egfr_rev, ref = 0, lv, grouped, facet = c_facet),
          ncol = 1) + tags & tag_thm
        w <- multi_width_v
        h <- 3 * ht + if (n_sets > 1) 0.2 else 0
      } else stop("multi_layouts must be 'horizontal' and/or 'vertical', not '", lay, "'")
      if (h > 9.5) msg("note: ", o, "/", lay, " combined figure is ", round(h, 1),
                       " in tall -- taller than most journal pages; lower multi_base_size or use the other layout")
      save_fig(p, paste0("mr_combined_", o, "_", lay), w, h)
    }
  }
}

# -----------------------------------------------------------------------------
# Reverse MR: AKI -> protein
# -----------------------------------------------------------------------------
rev_a <- read_req("reverse/00_reverse_summary.csv") %>% label_protein() %>%
  transmute(lab, protein, source, est = b_scaled, lo = b_scaled_lo, hi = b_scaled_hi, fdr,
            txt = fmt_ci(b_scaled, b_scaled_lo, b_scaled_hi, digits = 3))
rev_a$lab <- factor(rev_a$lab, levels = order_levels(rev_a, "est"))
ps4 <- forest(rev_a, lab_aki_rev, ref = 0)
save_fig(ps4, "mr_aki_to_protein", width_in, panel_height(nrow(rev_a)))

msg("Done. Figures in ", fig_dir)