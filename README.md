# Longitudinal perioperative multiomics for AKI and AF after cardiac surgery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24756638.svg)](https://doi.org/10.5281/zenodo.24756638)

Analysis code for:

> Armstrong RA, Yousefi P, Gibbison B, Khandaker GM, Gaunt TR. *Using longitudinal perioperative multiomics to predict acute kidney injury and atrial fibrillation after cardiac surgery.* [journal, year, DOI to follow]

The study uses 230 patients from the OMACS cardiac surgery biobank (University Hospitals Bristol and Weston). Serum proteomics (Olink Target 96), untargeted metabolomics (Metabolon) and targeted NMR metabolomics (Nightingale Health) were measured before and after surgery. The code:

1. describes how the proteome and metabolome respond to surgery, and whether that response differs in patients who develop postoperative acute kidney injury (AKI) or atrial fibrillation (AF);
2. trains prediction models for AKI and AF from clinical, omic and combined features at baseline, postoperatively and on the perioperative change ("delta"), and compares them with existing risk scores;
3. tests whether the proteins that predict AKI are likely to be causal, using two-sample Mendelian randomisation (MR).

## Repository layout

```
├── run_all.py                  runs stages 01-06 in order (one command reproduces the paper)
├── omacs_data_loader.py        shared code: data loading, preprocessing, model pipelines, paths
├── scripts/
│   ├── 01_scores/              Cleveland Clinic Score and POAF score for each patient
│   ├── 02_cohort/              participant flow, Table 1
│   ├── 03_surgery_response/    change in each feature with surgery; case-control differences; volcano plots
│   ├── 04_models/              prediction models, one script per omic platform
│   ├── 05_evaluation/          model comparison, risk-score benchmark, ROC, calibration, decision curves, SHAP, final model, protein patterns
│   ├── 06_sensitivity/         bypass adjustment, creatinine leakage check
│   └── 07_mendelian_randomisation/   MR (R; run separately, on public summary statistics)
├── data/mr/                    gene windows for the MR proteins (public coordinates)
├── requirements.txt            Python packages, pinned to the versions used
└── .env.example                paths to the data
```

### Naming

- Stage folders are numbered in run order. Scripts inside them are named for what they do.
- Platforms are always called `prot` (Olink proteins), `metabolon`, `nightingale`, `multi_metabolon` (proteins + Metabolon) and `multi_nightingale` (proteins + Nightingale). The same name is used for the script, the `run_all.py` step and the output folder, for example `scripts/04_models/models_prot.py` → step `models_prot` → `results_<date>/models_prot/`.
- Every script starts with a header giving its purpose, what it reads, what it writes and its `run_all.py` step.

## How the pieces connect

```mermaid
flowchart LR
  D[(OMACS data<br/>data.bris)] --> S[01 scores]
  D --> C[02 cohort]
  D --> R[03 surgery response]
  D --> M[04 models]
  D --> X[06 sensitivity]
  S --> E[05 evaluation]
  M --> E
  E -- MR protein set<br/>(protein_patterns.py) --> MR[07 Mendelian<br/>randomisation]
  G[(public GWAS<br/>summary statistics)] --> MR
```

All data loading and preprocessing goes through `omacs_data_loader.py`, so every analysis uses the same samples, covariates and transformations. The scripts communicate only through files in the results directory: each one writes to its own folder, and the evaluation scripts read the `models_<platform>/` folders.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.6.8 was used
cp .env.example .env                     # then fill in the data paths
python3 run_all.py --dry-run             # print the 37 steps; run nothing
python3 run_all.py --quick               # end-to-end check: 1 cross-validation repeat instead of 20
python3 run_all.py                       # the analyses as in the paper, into results_<date>/
```

The full run takes about 2.5 hours with `--jobs 84`. It stops at the first failing step; resume with `python3 run_all.py --root results_<date> --resume --from <step>`. Each step writes a log to `results_<date>/logs/`, and `manifest.json` records the git commit, package versions, settings and input file dates (no patient data).

The primary analysis is adjusted for cardiopulmonary bypass, as in the paper (`OMACS_CPB_ADJUST=1`, set by `run_all.py`):

- **case-control tests** (stage 03): procedure type (CABG vs other) and on- vs off-pump, plus bypass minutes for the postoperative and delta comparisons;
- **prediction models** (stage 04): on- vs off-pump added to the clinical covariates at every timepoint (procedure type is already one), plus bypass and cross-clamp minutes for postoperative and delta models.

Off-pump patients have 0 bypass and cross-clamp minutes. `--unadjusted` runs everything without these variables. Stage 06 `bypass_adjustment.py` is a separate check of the protein results with and without adjustment.

To run one script on its own, run it from the repository root after the steps it depends on. Set the same environment as `run_all.py`: the results directory, the bypass adjustment, and the shared module on the path.

```bash
OUTPUT_ROOT=results_<date> OMACS_CPB_ADJUST=1 PYTHONPATH=. python3 scripts/05_evaluation/decision_curves.py
```

## Headline models

Stage 05 compares every model setting (`compare_<platform>.py`, on exact mean cross-validated AUC). The post hoc analyses (risk-score benchmark, ROC, decision curves, calibration, severity, selection consistency, SHAP and the final model) then use the headline proteomic models set in `HEADLINE_MODELS` in `omacs_data_loader.py`:

| Outcome | Timepoint | Combined model | Clinical comparator |
|---|---|---|---|
| AKI (primary) | postoperative (`24hr`) | elastic net, k = 5 | random forest |
| AKI | `delta` | random forest, k = 10 | random forest |
| AF | `delta` | elastic net, k = 5 | elastic net |

Each combined model is the best setting at its timepoint, and each is compared with the best clinical model at the same timepoint. `compare_prot.py` warns if a rerun picks a different setting. Outputs of the post hoc analyses carry the timepoint in their names.

## What each script produces

Paper item numbers follow the submitted manuscript.

| Step | Script | Output (in `results_<date>/`) | Paper |
|---|---|---|---|
| **01 scores** | | | |
| | `cleveland_score.py` | `risk_scores/` | Supp. Table 2 (mapping) |
| | `poaf_score.py` | `risk_scores/` | Supp. Table 3 (mapping) |
| **02 cohort** | | | |
| | `participant_flow.py` | `participant_flow/` | Figure 1 |
| | `table_one.R` | `table_one/` | Table 1; Supp. Tables 5–6 |
| | `table_one_detailed.R` | `table_one/` | Table 1 with every category shown |
| **03 surgery response** | | | |
| | `response_prot.py` | `surgery_response_prot/` | Figure 3; Supp. Tables 8, 11 |
| | `response_metabolon.py` | `surgery_response_metabolon/` | Supp. Tables 9, 12 |
| | `response_nightingale.py` | `surgery_response_nightingale/` | Supp. Tables 10, 14 |
| | `pathway_enrichment.py` | `surgery_response_metabolon/` | Supp. Table 13 |
| | `volcano_combined.py` | `volcano_combined_*.png/.tiff` | Figure 2 |
| **04 models** | | | |
| | `models_prot.py`, `models_metabolon.py`, `models_nightingale.py`, `models_multi_metabolon.py`, `models_multi_nightingale.py` | `models_<platform>/` | inputs to stage 05 |
| **05 evaluation** | | | |
| | `compare_<platform>.py` | `final_pipeline_comparison_stats_*.csv` | Supp. Tables 15–19 |
| | `forest_prot.py` | `dotplot_comparison_metrics_*_prot.png` | Figure 5 |
| | `benchmark_risk_scores.py` | `models_prot/<score>_vs_models_*.csv`, `models_prot/<score>_<timepoint>_cv_*.csv` | CCS and POAF comparisons (text) |
| | `roc_curves.py` | `roc_comparison_<outcome>_<timepoint>.png` | Figures 4 and 9 |
| | `aki_severity.py` | `probability_density_distribution_<timepoint>.png`, `aki_severity_<timepoint>.csv` | Figure 6 |
| | `selection_consistency.py` | `consistency_*`, `consistency_headline_kidneyinj_<timepoint>_k<k>.csv` | Supp. Table 20; headline-model selection (new supp. table) |
| | `decision_curves.py` | `dca_plot_combined_<timepoint>_adj.png`, `dca_net_benefit_kidneyinj.csv` | Figure 8 |
| | `calibration.py` | `models_prot/calibration/` | Supp. Figure 1 |
| | `shap_importance.py` | `shap_<pipeline>_<timepoint>.png`, `shap_importance/` (bypass variables as one feature; per-variable values in `*_ungrouped.csv`) | Supp. Figure 2 |
| | `final_model.py` | `final_models/` | final elastic-net model: coefficients and bootstrap stability (new supp. table) |
| | `protein_patterns.py` | `protein_patterns_scatter_kidneyinj.png/.tiff`, `protein_patterns_kidneyinj.csv` | Figure 7; per protein: AKI case-control difference before surgery, after surgery and in change, selection by timepoint, and the protein sets (`in_best_model`, `in_figure`, `mr_set`: the proteins taken to MR) |
| | `af_nominal_table.py` | `supp_table21_af_nominal.csv` (rounded), `supp_table21_af_nominal_unrounded.csv` | Supp. Table 21: AF case-control differences in change at unadjusted p < 0.05, all three platforms |
| **06 sensitivity** | | | |
| | `bypass_adjustment.py` | `bypass_adjustment/<outcome>/` | unadjusted vs bypass-adjusted protein deltas; effect of bypass on each protein (Discussion) |
| | `bypass_table.py` | `supp_table_bypass_sensitivity_kidneyinj.csv` (rounded), `..._unrounded.csv` | bypass sensitivity analysis of the AKI protein results (new supp. table) |
| | `bypass_descriptives.py` | `bypass_descriptives/` | bypass sensitivity analysis (text) |
| | `creatinine_leakage.py` | `creatinine_leakage/` | Supp. Table 27 |
| **07 Mendelian randomisation** | | | |
| | `mr_analysis.R` | `results_mr/filtered/` | Supp. Tables 23–26 |
| | `mr_instrument_table.R` | `results_mr/filtered/supp_table22_instruments.csv` | Supp. Table 22 (instruments and F-statistics) |
| | `mr_figures.R` | `results_mr/filtered/figures/` | Figure 10 |

Supplementary Tables 1, 4 (variables and hyperparameters) and 7 (QC removals, from the data deposit) are not produced by this code.

## Input data

**This repository contains no patient data.** The OMACS clinical data and the quality-controlled proteomic and metabolomic data are available to bona fide researchers from the University of Bristol data repository, data.bris: [DOI to follow]. The data-preparation and QC scripts (metaboprep) are deposited with the data.

Set each directory in `.env`:

| Directory | File | Contents |
|---|---|---|
| `WORKINGDIR` | `outcomes_predictors.csv`, `outcomes_predictors_230.csv` | outcomes and clinical predictors (all patients; 230-patient cohort) |
| `WORKINGDIR` | `metabolon_data.tsv` | QC'd Metabolon data |
| `WORKINGDIR` | `metabolon_features.tsv` | Metabolon feature annotation |
| `OLINKDIR` | `olink_sample_key.csv` | Olink sample barcode to study ID |
| `METABOPREP_OLINK` | `qc/data.tsv`, `qc/features.tsv` | QC'd Olink data |
| `NGHDIR` | `data.tsv`, `features.tsv`, `nightingale_sample_key.csv` | QC'd Nightingale Health data and sample key |
| `CLINICALDIR` | `omacs_database.xlsx` | OMACS database, including the bypass variables (on/off pump, bypass and cross-clamp times) |
| `CLINICALDIR` | `risk_score_variables.xlsx` | variables for the risk scores |
| `CLINICALDIR` | `sample_barcodes.xlsx` | sample barcodes (participant flow) |
| `CLINICALDIR` | `creatinine.csv` | postoperative creatinine |

`participant_flow.py` also reads the pre-QC files (the metaboprep `input/` folder for each platform: `WORKINGDIR/input/`, `METABOPREP_OLINK/input/`, `NGHDIR/input/`) to count the samples removed by QC.

**The results directory contains patient-level files** (for example out-of-fold predictions and analysis samples). Keep it inside the secure environment. `.gitignore` excludes `results*/`.

## Mendelian randomisation

MR uses public summary statistics and runs separately from `run_all.py`:

- postoperative AKI GWAS (UK Biobank): https://doi.org/10.5523/bris.3fx0cqayhj7c72p32pe1at43wq
- SCALLOP inflammatory proteins: GWAS Catalog GCST90274758–GCST90274848 (the 13 accessions used are listed in `mr_analysis.R`)
- deCODE FGF-23: https://www.decode.com/summarydata/
- CKDGen eGFR (Stanzick et al. 2021): https://ckdgen.imbi.uni-freiburg.de/datasets/stanzick-et-al-2021/

Set the paths as environment variables (for example in `~/.Renviron`; see `.env.example`), then run from the repository root:

```bash
Rscript scripts/07_mendelian_randomisation/mr_analysis.R   # forward and reverse MR, AKI and eGFR
Rscript scripts/07_mendelian_randomisation/mr_figures.R    # figures from the summary CSVs
Rscript scripts/07_mendelian_randomisation/mr_instrument_table.R   # Supp. Table 22, from the instruments used
```

The settings (thresholds, instrument rules, optional sensitivity analyses) are at the top of `mr_analysis.R`. The bootstrap seed is fixed. Proxy lookups need an LDlink token (`LDPROXY_TOKEN`). LD clumping uses the OpenGWAS API (`OPENGWAS_JWT`) unless you set `plink_bfile`. Cis instruments are derived from the full SCALLOP and deCODE summary statistics; `data/mr/` holds only the gene coordinates (GRCh37 and GRCh38) that define each protein's cis window.

## Software versions used for the paper

- **Python 3.6.8:** pandas 1.1.5, numpy 1.19.5, scikit-learn 0.24.2, scipy 1.5.4, statsmodels 0.12.2, shap 0.41.0, seaborn 0.11.2, matplotlib 3.3.4, adjustText 0.7.3, python-dotenv 0.20.0, openpyxl 3.1.3, Pillow 8.4.0
- **R 4.5.3 (Table 1):** tidyverse 2.0.0, readr 2.1.6, readxl 1.4.5, gt 1.3.0, gtsummary 2.5.0, dotenv 1.0.3
- **R 4.5.0 (MR):** TwoSampleMR 0.6.25, ieugwasr 1.1.0, LDlinkR 1.4.0, data.table 1.17.8, patchwork 1.3.2

## Licence

MIT.
