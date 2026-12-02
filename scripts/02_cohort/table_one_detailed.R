# --------------------------------------------------------------------------------------------------
# scripts/02_cohort/table_one_detailed.R
#
# Table 1 with every category of each variable kept (no collapsing), whole cohort and by outcome.
#
# Reads:  as table_one.R
# Writes: table_one/
# Step:   table_one_detailed (run_all.py)
# --------------------------------------------------------------------------------------------------

# Table 1 for the N = 230 cohort with every category kept: multi-category granularity for NYHA dyspnoea, CCS angina, diabetes management,
# heart rhythm, operative urgency, procedure types, EuroSCORE, and operative timings.

library(tidyverse)
library(gtsummary)
library(gt)
library(readr)
library(dotenv)

# 1. Load environment variables & paths
dotenv::load_dot_env(file = ".env")
METABOLON_DIR <- Sys.getenv("METABOLONDIR")
OLINK_DIR <- Sys.getenv("OLINKDIR")
WORKING_DIR <- Sys.getenv("WORKINGDIR")
METABOPREP_OLINK_DIR <- Sys.getenv("METABOPREP_OLINK")
CLINICAL_DIR <- Sys.getenv("CLINICALDIR")

output_dir <- file.path(Sys.getenv("OUTPUT_ROOT", "."), "table_one")  # $OUTPUT_ROOT, default: current directory
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

message("=" %>% rep(75) %>% paste(collapse = ""))
message("DETAILED TABLE 1 (N = 230 COHORT)")
message("=" %>% rep(75) %>% paste(collapse = ""))

# 2. Locate 230-participant predictors dataset
pred_candidates <- c(
  Sys.getenv("OUTCOMES_FILE"),  # set by the re-run; empty (skipped) otherwise
  file.path("participant_flow", "outcomes_predictors_230.csv"),
  file.path(WORKING_DIR, "outcomes_predictors_230.csv"),
  file.path(METABOLON_DIR, "outcomes_predictors_230.csv"),
  file.path(WORKING_DIR, "outcomes_predictors.csv"),
  file.path(METABOLON_DIR, "outcomes_predictors.csv")
)
pred_path <- pred_candidates[file.exists(pred_candidates)][1]
message(paste("[INFO] Loading clinical predictors from:", pred_path))
outcomes_raw <- read_csv(pred_path, show_col_types = FALSE)

clean_id <- function(x) sub("^0+", "", trimws(as.character(x)))
outcomes_raw <- outcomes_raw %>% mutate(studyid = clean_id(studyid))

# 3. Check and join postop_creatinine if needed
if (!"postop_creatinine" %in% names(outcomes_raw)) {
  creat_candidates <- c(
    file.path(CLINICAL_DIR, "creatinine.csv"),
    file.path(WORKING_DIR, "creatinine.csv"),
    file.path(METABOLON_DIR, "creatinine.csv")
  )
  creat_path <- creat_candidates[file.exists(creat_candidates)][1]
  if (!is.na(creat_path)) {
    message(paste("[INFO] Joining post-op creatinine from:", creat_path))
    creat_df <- readr::read_csv(creat_path, show_col_types = FALSE)
    id_col_creat <- intersect(c("studyid", "study_id", "STUDYID"), names(creat_df))[1]
    post_col <- if ("measurement_2" %in% names(creat_df)) "measurement_2" else if ("postop_creatinine" %in% names(creat_df)) "postop_creatinine" else names(creat_df)[2]
    outcomes_raw <- outcomes_raw %>%
      left_join(creat_df %>% mutate(studyid = clean_id(.data[[id_col_creat]])) %>% select(studyid, postop_creatinine = all_of(post_col)), by = "studyid")
  }
}

# 4. Omics data availability flags
key_path <- file.path(OLINK_DIR, "olink_sample_key.csv")
olink_path <- file.path(METABOPREP_OLINK_DIR, "qc/data.tsv")
prot_ids <- c()
if (file.exists(key_path) && file.exists(olink_path)) {
  key <- read_csv(key_path, show_col_types = FALSE)
  olink_qc <- read_tsv(olink_path, show_col_types = FALSE)
  prot <- key %>% mutate(barcode = as.integer(barcode)) %>% right_join(olink_qc, by = c("barcode" = "sample_id"))
  prot_ids <- unique(clean_id(prot$studyid))
}

metab_path <- file.path(WORKING_DIR, "metabolon_data.tsv")
metab_ids <- if (file.exists(metab_path)) unique(clean_id(read_tsv(metab_path, show_col_types = FALSE)$studyid)) else c()

# Nightingale ids: data.tsv sample_id starts "<Plate>_<Well>"; the plate key links that to studyid (as omacs_data_loader.py does)
ngh_dir <- Sys.getenv("NGHDIR")
ngh_data_path <- file.path(ngh_dir, "data.tsv")
ngh_key_path <- file.path(ngh_dir, "nightingale_sample_key.csv")
ngh_ids <- if (file.exists(ngh_data_path) && file.exists(ngh_key_path)) {
  ngh_wells <- sub("^([^_]+_[^_]+).*$", "\\1", read_tsv(ngh_data_path, show_col_types = FALSE)$sample_id)
  ngh_key <- read_csv(ngh_key_path, show_col_types = FALSE)
  unique(ngh_key$studyid[paste(ngh_key$Plate, ngh_key$Well, sep = "_") %in% ngh_wells])
} else c()
ngh_ids <- unique(clean_id(ngh_ids))

master_df <- outcomes_raw %>%
  mutate(
    has_prot  = ifelse(studyid %in% prot_ids, 1, 0),
    has_metab = ifelse(studyid %in% metab_ids, 1, 0),
    has_ngh   = ifelse(studyid %in% ngh_ids, 1, 0),
    has_both  = ifelse(has_prot == 1 & has_metab == 1, 1, 0),
    has_all   = ifelse(has_prot == 1 & has_metab == 1 & has_ngh == 1, 1, 0)
  )

# 5. Detailed Feature Engineering (Preserving all categories)
detailed_data <- master_df %>%
  mutate(
    # Demographics
    sex = case_when(
      sex %in% c("1", "Male", "M") ~ "Male",
      sex %in% c("2", "Female", "F") ~ "Female",
      !is.na(sex) ~ as.character(sex),
      TRUE ~ NA_character_
    ),
    bmi = as.numeric(a238weight) / ((as.numeric(a237height) / 100)^2),
    ethnicgroup = if ("ethnicgroup_cicu" %in% names(.)) ethnicgroup_cicu else if ("ethnicgroup" %in% names(.)) ethnicgroup else NA_character_,

    # Full NYHA Dyspnoea Class (Not condensed to binary)
    nyha_class = case_when(
      grepl("^0", a202dyspnoeastatuspresurgery) ~ "Class I (No limitation)",
      grepl("^1", a202dyspnoeastatuspresurgery) ~ "Class I (Mild limitation with strenuous exertion)",
      grepl("^2", a202dyspnoeastatuspresurgery) ~ "Class II (Slight limitation with ordinary activity)",
      grepl("^3", a202dyspnoeastatuspresurgery) ~ "Class III (Marked limitation with less than ordinary activity)",
      grepl("^4", a202dyspnoeastatuspresurgery) ~ "Class IV (Symptoms at rest)",
      !is.na(a202dyspnoeastatuspresurgery) ~ as.character(a202dyspnoeastatuspresurgery),
      TRUE ~ NA_character_
    ),

    # Full CCS Angina Class (Not condensed to binary)
    angina_class = case_when(
      grepl("^0", a201anginastatuspresurgery) ~ "Class 0 (No angina)",
      grepl("^1", a201anginastatuspresurgery) ~ "Class I (Strenuous activity only)",
      grepl("^2", a201anginastatuspresurgery) ~ "Class II (Slight limitation of ordinary activity)",
      grepl("^3", a201anginastatuspresurgery) ~ "Class III (Marked limitation of ordinary activity)",
      grepl("^4", a201anginastatuspresurgery) ~ "Class IV (Inability to carry out activity without discomfort)",
      !is.na(a201anginastatuspresurgery) ~ as.character(a201anginastatuspresurgery),
      TRUE ~ NA_character_
    ),

    # Full Diabetes Management Status (Not condensed to binary insulin)
    diabetes_status = case_when(
      grepl("^0", a209diabetesmanagement) ~ "No diabetes",
      grepl("^1", a209diabetesmanagement) ~ "Diet managed",
      grepl("^2", a209diabetesmanagement) ~ "Oral hypoglycaemics",
      grepl("^3", a209diabetesmanagement) ~ "Insulin treated",
      !is.na(a209diabetesmanagement) ~ as.character(a209diabetesmanagement),
      TRUE ~ NA_character_
    ),

    # Pre-operative Heart Rhythm (Sinus vs AF/Flutter vs Other)
    preop_rhythm = case_when(
      grepl("^0", a218preoperativeheartrhythm) | grepl("sinus", tolower(a218preoperativeheartrhythm)) ~ "Sinus rhythm",
      grepl("^1", a218preoperativeheartrhythm) | grepl("af|flutter|fibrill", tolower(a218preoperativeheartrhythm)) ~ "Atrial fibrillation / flutter",
      !is.na(a218preoperativeheartrhythm) ~ "Other / Paced",
      TRUE ~ NA_character_
    ),

    # LVEF Category
    lvef_cat = case_when(
      grepl("> 50%|good", tolower(a228ejectionfractioncategory)) ~ "Good (>50%)",
      grepl("31 - 50%|30 - 50%|moderate|fair", tolower(a228ejectionfractioncategory)) ~ "Moderate (31-50%)",
      grepl("< 30%|<21%|poor", tolower(a228ejectionfractioncategory)) ~ "Poor (<30%)",
      !is.na(a228ejectionfractioncategory) ~ as.character(a228ejectionfractioncategory),
      TRUE ~ NA_character_
    ),

    # Operative Urgency (Elective vs Urgent vs Emergency/Salvage)
    urgency = case_when(
      grepl("^1", a235operativeurgency) | grepl("elective", tolower(a235operativeurgency)) ~ "Elective",
      grepl("^2", a235operativeurgency) | grepl("urgent", tolower(a235operativeurgency)) ~ "Urgent",
      grepl("^3|^4", a235operativeurgency) | grepl("emerg|salvage", tolower(a235operativeurgency)) ~ "Emergency / Salvage",
      !is.na(a235operativeurgency) ~ as.character(a235operativeurgency),
      TRUE ~ NA_character_
    ),

    # Detailed Procedure Type
    procedure_type = case_when(
      grepl("cabg", tolower(optype_cabg_oth)) & grepl("valv", tolower(optype_cabg_oth)) ~ "CABG + Valve",
      grepl("cabg", tolower(optype_cabg_oth)) ~ "Isolated CABG",
      grepl("valv", tolower(optype_cabg_oth)) ~ "Isolated Valve",
      !is.na(optype_cabg_oth) ~ "Aortic / Other complex",
      TRUE ~ NA_character_
    ),

    # Smoking history
    smoking = case_when(
      grepl("never", tolower(a211cigarettesmokinghistory)) ~ "Never smoked",
      grepl("ex|past|former", tolower(a211cigarettesmokinghistory)) ~ "Ex-smoker",
      grepl("current", tolower(a211cigarettesmokinghistory)) ~ "Current smoker",
      !is.na(a211cigarettesmokinghistory) ~ as.character(a211cigarettesmokinghistory),
      TRUE ~ NA_character_
    ),

    # Previous Cardiac Surgery & Extracardiac Arteriopathy
    previous_surgery = if_else(grepl("^0", a207previouscardiacsurgery), "No", "Yes", missing = NA_character_),
    extracardiac_arteriopathy = if_else(grepl("^0", a217extracardiacarteriopathy), "No", "Yes", missing = NA_character_),
    pulmonary_dis = if_else(grepl("^1", a213historyofpulmonarydisease), "Yes", "No", missing = NA_character_),
    htn = if_else(grepl("^1", a210historyofhypertension), "Yes", "No", missing = NA_character_),

    # Previous MI interval
    previous_mi = case_when(
      grepl("^0", a204intervalbetweensurgeryandlas) ~ "No previous MI",
      grepl("<|less|recent", tolower(a204intervalbetweensurgeryandlas)) ~ "Recent MI (<90 days)",
      !is.na(a204intervalbetweensurgeryandlas) ~ "Previous MI (>=90 days)",
      TRUE ~ NA_character_
    ),

    # Continuous variables
    creatinine_pre = if ("a21a20actualcreatinineattimeofsu" %in% names(.)) as.numeric(a21a20actualcreatinineattimeofsu) else if ("creatinine_pre" %in% names(.)) as.numeric(creatinine_pre) else NA_real_,
    creatinine_post = if ("postop_creatinine" %in% names(.)) as.numeric(postop_creatinine) else if ("creatinine_post" %in% names(.)) as.numeric(creatinine_post) else NA_real_,
    creatinine_delta = creatinine_post - creatinine_pre,

    cpb_time = if ("cpb_time" %in% names(.)) as.numeric(cpb_time) else if ("a385cumulativebypasstime" %in% names(.)) as.numeric(a385cumulativebypasstime) else NA_real_,
    xc_time = if ("xc_time" %in% names(.)) as.numeric(xc_time) else if ("a386cumulativecrossclamptime" %in% names(.)) as.numeric(a386cumulativecrossclamptime) else NA_real_,
    rbc_intraop = if ("rbc_intraop" %in% names(.)) as.numeric(rbc_intraop) else NA_real_,
    euroscore = if ("logisticeuroscore_final" %in% names(.)) as.numeric(logisticeuroscore_final) else if ("logisticeuroscore_raw" %in% names(.)) as.numeric(logisticeuroscore_raw) else NA_real_,

    # Clinical outcomes (0 / 1)
    kidneyinj_2plus = ifelse(kidneyinj_stage > 1, 1, 0),
    kidneyinj_2plus = ifelse(is.na(kidneyinj_2plus), 0, kidneyinj_2plus),
    kidneyinj = ifelse(str_to_lower(as.character(kidneyinj)) %in% c("yes", "1", "true"), 1, 0),
    af2 = ifelse(str_to_lower(as.character(af2)) %in% c("yes", "1", "true"), 1, 0),
    delirium = ifelse(as.character(delirium) %in% c("TRUE", "1", "yes"), 1, 0),
    death_yr1 = ifelse(as.character(death_yr1) %in% c("1", "yes", "TRUE"), 1, 0)
  )

# Select standardized variables for detailed presentation
tab_vars <- detailed_data %>%
  select(
    studyid,
    age, sex, bmi, ethnicgroup,
    nyha_class,
    angina_class,
    lvef_cat,
    preop_rhythm,
    diabetes_status,
    htn,
    pulmonary_dis,
    extracardiac_arteriopathy,
    smoking,
    previous_mi,
    previous_surgery,
    procedure_type,
    urgency,
    euroscore,
    cpb_time,
    xc_time,
    rbc_intraop,
    creatinine_pre,
    creatinine_post,
    creatinine_delta,
    has_metab, has_prot, has_ngh, has_both, has_all,
    kidneyinj_2plus, kidneyinj, af2, delirium, death_yr1
  )

message(paste("[INFO] Prepared detailed dataset with N =", nrow(tab_vars), "participants."))

# 6. Overall Table 1
detailed_table <- tab_vars %>%
  select(-studyid, -kidneyinj_2plus, -kidneyinj, -af2, -delirium, -death_yr1) %>%
  tbl_summary(
    by = NULL,
    statistic = list(
      all_continuous() ~ "{mean} ({sd})",
      creatinine_pre   ~ "{median} ({p25}, {p75})",
      creatinine_post  ~ "{median} ({p25}, {p75})",
      creatinine_delta ~ "{median} ({p25}, {p75})",
      cpb_time         ~ "{median} ({p25}, {p75})",
      xc_time          ~ "{median} ({p25}, {p75})",
      euroscore        ~ "{median} ({p25}, {p75})"
    ),
    digits = all_continuous() ~ 1,
    label = list(
      age ~ "Age (years)",
      sex ~ "Sex",
      bmi ~ "BMI (kg/m²)",
      ethnicgroup ~ "Ethnic group",
      nyha_class ~ "NYHA Dyspnoea Class",
      angina_class ~ "CCS Angina Class",
      lvef_cat ~ "Left ventricular ejection fraction",
      preop_rhythm ~ "Baseline heart rhythm",
      diabetes_status ~ "Diabetes status",
      htn ~ "Hypertension",
      pulmonary_dis ~ "Pulmonary disease / COPD",
      extracardiac_arteriopathy ~ "Extracardiac arteriopathy",
      smoking ~ "Smoking history",
      previous_mi ~ "Previous myocardial infarction",
      previous_surgery ~ "Previous cardiac surgery",
      procedure_type ~ "Surgical procedure type",
      urgency ~ "Operative urgency",
      euroscore ~ "Logistic EuroSCORE (%)",
      cpb_time ~ "Cardiopulmonary bypass time (min)",
      xc_time ~ "Aortic cross-clamp time (min)",
      rbc_intraop ~ "Intraoperative RBC transfused (units)",
      creatinine_pre ~ "Baseline creatinine (µmol/L)",
      creatinine_post ~ "Post-operative creatinine (µmol/L)",
      creatinine_delta ~ "Creatinine change from baseline (µmol/L)",
      has_metab ~ "Metabolon Profiling Complete",
      has_prot ~ "Proteomics Profiling Complete",
      has_ngh ~ "Nightingale Profiling Complete",
      has_both ~ "Metabolon + Proteomics Complete",
      has_all ~ "All Three Omics Complete"
    )
  ) %>%
  bold_labels()

# Save Overall Detailed Table
out_csv <- file.path(output_dir, "table1_detailed_overall_230.csv")
out_html <- file.path(output_dir, "table1_detailed_overall_230.html")
as_tibble(detailed_table) %>% write_csv(out_csv)
detailed_table %>% as_gt() %>% gtsave(out_html)
message(paste("[SUCCESS] Saved detailed overall Table 1 to:", out_csv))
message(paste("[SUCCESS] Saved detailed overall Table 1 HTML to:", out_html))

# 7. Stratified Tables By Outcome
outcomes_to_test <- c("kidneyinj_2plus", "af2", "kidneyinj", "delirium", "death_yr1")

for (out_col in outcomes_to_test) {
  comp_tab <- tab_vars %>%
    select(-studyid, -one_of(setdiff(outcomes_to_test, out_col))) %>%
    tbl_summary(
      by = !!sym(out_col),
      statistic = list(
        all_continuous() ~ "{mean} ({sd})",
        creatinine_pre   ~ "{median} ({p25}, {p75})",
        creatinine_post  ~ "{median} ({p25}, {p75})",
        creatinine_delta ~ "{median} ({p25}, {p75})",
        cpb_time         ~ "{median} ({p25}, {p75})",
        xc_time          ~ "{median} ({p25}, {p75})",
        euroscore        ~ "{median} ({p25}, {p75})"
      ),
      digits = all_continuous() ~ 1,
      label = list(
        age ~ "Age (years)",
        sex ~ "Sex",
        bmi ~ "BMI (kg/m²)",
        ethnicgroup ~ "Ethnic group",
        nyha_class ~ "NYHA Dyspnoea Class",
        angina_class ~ "CCS Angina Class",
        lvef_cat ~ "Left ventricular ejection fraction",
        preop_rhythm ~ "Baseline heart rhythm",
        diabetes_status ~ "Diabetes status",
        htn ~ "Hypertension",
        pulmonary_dis ~ "Pulmonary disease / COPD",
        extracardiac_arteriopathy ~ "Extracardiac arteriopathy",
        smoking ~ "Smoking history",
        previous_mi ~ "Previous myocardial infarction",
        previous_surgery ~ "Previous cardiac surgery",
        procedure_type ~ "Surgical procedure type",
        urgency ~ "Operative urgency",
        euroscore ~ "Logistic EuroSCORE (%)",
        cpb_time ~ "Cardiopulmonary bypass time (min)",
        xc_time ~ "Aortic cross-clamp time (min)",
        rbc_intraop ~ "Intraoperative RBC transfused (units)",
        creatinine_pre ~ "Baseline creatinine (µmol/L)",
        creatinine_post ~ "Post-operative creatinine (µmol/L)",
        creatinine_delta ~ "Creatinine change from baseline (µmol/L)",
        has_metab ~ "Metabolon Profiling Complete",
        has_prot ~ "Proteomics Profiling Complete",
        has_ngh ~ "Nightingale Profiling Complete",
        has_both ~ "Metabolon + Proteomics Complete",
        has_all ~ "All Three Omics Complete"
      )
    ) %>%
    add_p(
      test = list(
        creatinine_pre ~ "wilcox.test",
        creatinine_post ~ "wilcox.test",
        creatinine_delta ~ "wilcox.test",
        cpb_time ~ "wilcox.test",
        xc_time ~ "wilcox.test",
        euroscore ~ "wilcox.test"
      )
    ) %>%
    bold_p() %>%
    bold_labels()

  fname <- paste0("table1_detailed_by_", out_col, "_230")
  as_tibble(comp_tab) %>% write_csv(file.path(output_dir, paste0(fname, ".csv")))
  comp_tab %>% as_gt() %>% gtsave(file.path(output_dir, paste0(fname, ".html")))
  message(paste("[SUCCESS] Saved stratified detailed table:", fname))
}

message("\nAll detailed tables successfully generated in 'table_one/' directory!")
