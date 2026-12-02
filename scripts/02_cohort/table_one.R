# --------------------------------------------------------------------------------------------------
# scripts/02_cohort/table_one.R
#
# Table 1 (whole cohort) and case-control comparisons for AKI and AF.
#
# Reads:  OUTCOMES_FILE, CLINICALDIR/creatinine.csv, omic data (availability flags),
#         CLINICALDIR/omacs_database.xlsx (or CPB_FILE)
# Writes: table_one/
# Step:   table_one (run_all.py)
# --------------------------------------------------------------------------------------------------

# Load libraries
library(tidyverse)
library(gtsummary)
library(gt)
library(readr)
library(readxl)
library(dotenv)

dotenv::load_dot_env(file = ".env")
METABOLON_DIR <- Sys.getenv("METABOLONDIR")
OLINK_DIR <- Sys.getenv("OLINKDIR")
WORKING_DIR <- Sys.getenv("WORKINGDIR")
METABOPREP_OLINK_DIR <- Sys.getenv("METABOPREP_OLINK")
CLINICAL_DIR <- Sys.getenv("CLINICALDIR")

output_dir <- file.path(Sys.getenv("OUTPUT_ROOT", "."), "table_one")  # $OUTPUT_ROOT, default: current directory
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

# --- 1. Load Data ---
# The 230-participant predictors file; falls back to the original 228-participant file
pred_230_candidates <- c(
  Sys.getenv("OUTCOMES_FILE"),  # set by the re-run; empty (skipped) otherwise
  file.path("participant_flow", "outcomes_predictors_230.csv"),
  file.path(WORKING_DIR, "outcomes_predictors_230.csv"),
  file.path(METABOLON_DIR, "outcomes_predictors_230.csv")
)
pred_path <- pred_230_candidates[file.exists(pred_230_candidates)][1]
if (is.na(pred_path)) {
  pred_path <- file.path(METABOLON_DIR, "outcomes_predictors.csv")
}
message(paste("[INFO] Generating Table 1 using:", pred_path))
outcomes_raw <- read_csv(pred_path, show_col_types = FALSE)

# Check and join postop_creatinine if not present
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
    post_col <- if ("measurement_2" %in% names(creat_df)) "measurement_2" else if ("postop_creatinine" %in% names(creat_df)) "postop_creatinine" else names(creat_df)[2]
    outcomes_raw <- outcomes_raw %>%
      left_join(creat_df %>% select(studyid, postop_creatinine = all_of(post_col)), by = "studyid")
  } else {
    outcomes_raw$postop_creatinine <- NA_real_
  }
}

# Sort prots
key <- read_csv(file.path(OLINK_DIR, "olink_sample_key.csv"), show_col_types = FALSE)
olink_qc = read_tsv(file.path(METABOPREP_OLINK_DIR, "qc/data.tsv"), show_col_types = FALSE)

prot <- key %>% 
  mutate(barcode = as.integer(barcode)) %>%
  right_join(olink_qc, by = c("barcode" = "sample_id"))

# Metabolon data (has a studyid column)
metab_raw    <- read_tsv(file.path(WORKING_DIR, "metabolon_data.tsv"), show_col_types = FALSE) 

# Optional Nightingale data
# Nightingale ids: data.tsv sample_id starts "<Plate>_<Well>"; the plate key links that to studyid (as omacs_data_loader.py does)
ngh_dir <- Sys.getenv("NGHDIR")
ngh_data_path <- file.path(ngh_dir, "data.tsv")
ngh_key_path <- file.path(ngh_dir, "nightingale_sample_key.csv")
ngh_ids <- if (file.exists(ngh_data_path) && file.exists(ngh_key_path)) {
  ngh_wells <- sub("^([^_]+_[^_]+).*$", "\\1", read_tsv(ngh_data_path, show_col_types = FALSE)$sample_id)
  ngh_key <- read_csv(ngh_key_path, show_col_types = FALSE)
  unique(ngh_key$studyid[paste(ngh_key$Plate, ngh_key$Well, sep = "_") %in% ngh_wells])
} else c()

# --- 2. Determine Data Availability (The Omics Flags) ---
clean_id <- function(x) sub("^0+", "", trimws(as.character(x)))
prot_ids  <- unique(clean_id(prot$studyid))
metab_ids <- unique(clean_id(metab_raw$studyid))
ngh_ids   <- unique(clean_id(ngh_ids))

master_df <- outcomes_raw %>%
  mutate(studyid = clean_id(studyid)) %>%
  mutate(
    has_prot  = ifelse(studyid %in% prot_ids, 1, 0),
    has_metab = ifelse(studyid %in% metab_ids, 1, 0),
    has_ngh   = ifelse(studyid %in% ngh_ids, 1, 0),
    has_both  = ifelse(has_prot == 1 & has_metab == 1, 1, 0),
    has_all   = ifelse(has_prot == 1 & has_metab == 1 & has_ngh == 1, 1, 0)
  )

# --- 2b. Bypass (same file and rules as omacs_data_loader.load_cpb) ---
cpb_path <- Sys.getenv("CPB_FILE", file.path(CLINICAL_DIR, "omacs_database.xlsx"))
if (!file.exists(cpb_path)) stop(paste("CPB file not found:", cpb_path))
cpb_raw <- if (grepl("\\.xlsx?$", cpb_path, ignore.case = TRUE)) {
  read_excel(cpb_path, guess_max = 100000)
} else {
  read_csv(cpb_path, show_col_types = FALSE, guess_max = 100000)
}
names(cpb_raw) <- trimws(names(cpb_raw))
cpb <- cpb_raw %>%
  transmute(studyid = clean_id(studyid), pump = trimws(pump),
            cpb_time = suppressWarnings(as.numeric(cpb_time)), xc_time = suppressWarnings(as.numeric(xc_time))) %>%
  distinct(studyid, .keep_all = TRUE) %>%
  mutate(
    # off-pump recorded but CPB time > 0: treat as on bypass (conversion / miscoding)
    bypass_on = case_when(pump == "On pump" | (pump == "Off pump" & !is.na(cpb_time) & cpb_time > 0) ~ 1,
                          pump == "Off pump" ~ 0, TRUE ~ NA_real_),
    # times are summarised for on-pump patients only
    bypass_min = ifelse(bypass_on == 1, cpb_time, NA_real_),
    clamp_min = ifelse(bypass_on == 1, xc_time, NA_real_)
  ) %>%
  select(studyid, bypass_on, bypass_min, clamp_min)
master_df <- master_df %>% left_join(cpb, by = "studyid")

# --- 3. Cleaning & Feature Engineering ---
# Same coding as get_covariates() in omacs_data_loader.py
table1_data <- master_df %>%
  mutate(
    # BMI Calculation
    bmi = a238weight / ((a237height / 100)^2),
    
    # Sex
    sex = as.factor(sex),
    
    # Angina
    angina_status = ifelse(a201anginastatuspresurgery == "4. Symptoms at rest or minimal activity", 1, 0),
    
    # Dyspnoea (Combine 3 and 4)
    nyha_class = ifelse(a202dyspnoeastatuspresurgery == "4. Symptoms at rest or minimal activity", 
                        "3. Marked limitation", a202dyspnoeastatuspresurgery),
    
    nyha_class = ifelse(str_starts(nyha_class, "3"), 1, 0),
    
    # Diabetes (Insulin dependent)
    diabetes_insulin = ifelse(a209diabetesmanagement == "3. Insulin", 1, 0),
    
    # Pulmonary Disease (Starts with 1)
    pulmonary_dis = ifelse(grepl("^1", a213historyofpulmonarydisease), 1, 0),

    # Hypertension
    htn = ifelse(str_starts(a210historyofhypertension, "1"), 1, 0),
    
    # Heart Rhythm (Sinus vs Other)
    preop_rhythm = ifelse(grepl("^0", a218preoperativeheartrhythm), 'Sinus', 'Other'),
    
    # LVEF Categorization
    lvef_cat = case_when(
      a228ejectionfractioncategory %in% c('1. Good (LVEF > 50%)') ~ ">50%",
      a228ejectionfractioncategory %in% c('2. Moderate (LVEF 31 - 50%)', '2. Fair (LVEF 30 - 50%)') ~ "30-50%",
      a228ejectionfractioncategory %in% c('3. Poor (LVEF < 30%)', '3. Poor (LVEF 21 - 30%)', '4. Very Poor (LVEF <21%)') ~ "<30%",
      TRUE ~ NA_character_
    ),
    
    previous_surgery = ifelse(str_starts(a207previouscardiacsurgery, "0"), 0, 1),
    
    extracardiac_arteriopathy = ifelse(str_starts(a217extracardiacarteriopathy, "0"), 0, 1),

    # Get everything after the first space (e.g., "Never smoked")
    smoking = word(a211cigarettesmokinghistory, 2, -1),

    previous_mi = word(a204intervalbetweensurgeryandlas, 2, -1), # Get everything after the first space (e.g., "No previous MI")

    urgency = if_else(str_starts(a235operativeurgency, "1"), 1, 0), # Elective vs Non-elective

    # Kidney Injury Stage 2+
    kidneyinj_2plus = ifelse(kidneyinj_stage > 1, 1, 0),
    kidneyinj_2plus = ifelse(is.na(kidneyinj_2plus), 0, kidneyinj_2plus), # Treat NA as 0 for this outcome

    # make outcome columns 0/1
    delirium = ifelse(delirium == "TRUE", 1, 0),
    death_yr1 = ifelse(death_yr1 == 1, 1, 0),
    kidneyinj_2plus = ifelse(kidneyinj_2plus == 1, 1, 0),
    kidneyinj = ifelse(str_to_lower(kidneyinj) == "yes", 1, 0),
    af2 = ifelse(str_to_lower(af2) == "yes", 1, 0),
    
    # Columns whose names differ between file versions
    ethnicgroup = if ("ethnicgroup_cicu" %in% names(.)) ethnicgroup_cicu else if ("ethnicgroup" %in% names(.)) ethnicgroup else NA_character_,
    creatinine_pre = if ("a21a20actualcreatinineattimeofsu" %in% names(.)) as.numeric(a21a20actualcreatinineattimeofsu) else if ("creatinine_pre" %in% names(.)) as.numeric(creatinine_pre) else NA_real_,
    creatinine_post = if ("postop_creatinine" %in% names(.)) as.numeric(postop_creatinine) else if ("creatinine_post" %in% names(.)) as.numeric(creatinine_post) else NA_real_
  ) %>%
  # Select columns for display
  select(
    studyid, age, sex, bmi, 
    ethnicgroup,
    creatinine_pre,
    creatinine_post,
    smoking,
    diabetes_insulin, preop_rhythm, lvef_cat, angina_status, nyha_class, pulmonary_dis, htn,
    optype_cabg_oth, urgency,
    bypass_on, bypass_min, clamp_min,
    previous_mi, previous_surgery, 
    extracardiac_arteriopathy,
    has_prot, has_metab, has_ngh, has_both, has_all,
    af2, death_yr1, delirium, kidneyinj, kidneyinj_2plus
  )

# --- 4. Table 1: OVERALL COHORT ---
overall_table <- table1_data %>%
  select(-studyid) %>%
  tbl_summary(
    by = NULL, # No groups, just the whole cohort
    statistic = list(
      all_continuous() ~ "{mean} ({sd})",
      creatinine_pre   ~ "{median} ({p25}, {p75})",
      creatinine_post  ~ "{median} ({p25}, {p75})",
      bypass_min       ~ "{median} ({p25}, {p75})",
      clamp_min        ~ "{median} ({p25}, {p75})"
    ),
    label = list(
      age ~ "Age (years)",
      sex ~ "Sex",
      bmi ~ "BMI (kg/m2)",
      ethnicgroup ~ "Ethnic group",
      smoking ~ "Smoking status",
      creatinine_pre ~ "Baseline creatinine (u mol/L)",
      creatinine_post ~ "Post-operative creatinine (u mol/L)",
      diabetes_insulin ~ "Diabetes (insulin dependent)",
      preop_rhythm ~ "Pre-operative heart rhythm",
      lvef_cat ~ "LVEF category",
      angina_status ~ "CCS angina class 4",  
      nyha_class ~ "NYHA class 3/4",
      pulmonary_dis ~ "History of pulmonary disease",
      htn ~ "History of hypertension",
      optype_cabg_oth ~ "Procedure type",
      urgency ~ "Elective surgery",
      bypass_on ~ "Cardiopulmonary bypass (on-pump)",
      bypass_min ~ "Bypass time, on-pump patients (min)",
      clamp_min ~ "Cross-clamp time, on-pump patients (min)",
      previous_mi ~ "Previous MI",
      previous_surgery ~ "Previous cardiac surgery",
      extracardiac_arteriopathy ~ "Extracardiac arteriopathy",
      has_both ~ "Complete Multi-omics Data"
    )
  ) %>%
  bold_labels()

# Save Overall
as_tibble(overall_table) %>% write_csv(file.path(output_dir, "table1_overall_cohort.csv"))

overall_table %>% as_gt() %>% gtsave(file.path(output_dir, "table1_overall_cohort.html"))

# --- 5. Table 1: BY OUTCOME (With Stats) ---
outcomes_to_test <- c("af2", "death_yr1", "delirium", "kidneyinj_2plus", "kidneyinj")

for (out_col in outcomes_to_test) {
  
  comp_table <- table1_data %>%
    # Remove other outcomes from the specific comparison table for clarity
    select(-one_of(setdiff(outcomes_to_test, out_col)), -studyid) %>%
    tbl_summary(
      by = !!sym(out_col), # Split by current outcome
      statistic = list(
        all_continuous() ~ "{mean} ({sd})",
        creatinine_pre   ~ "{median} ({p25}, {p75})",
        creatinine_post  ~ "{median} ({p25}, {p75})",
        bypass_min       ~ "{median} ({p25}, {p75})",
        clamp_min        ~ "{median} ({p25}, {p75})"
      ),
      label = list(
        age ~ "Age (years)",
        sex ~ "Sex",
        bmi ~ "BMI (kg/m2)",
        ethnicgroup ~ "Ethnic group",
        smoking ~ "Smoking status",
        creatinine_pre ~ "Baseline creatinine (u mol/L)",
        creatinine_post ~ "Post-operative creatinine (u mol/L)",
        diabetes_insulin ~ "Diabetes (insulin dependent)",
        preop_rhythm ~ "Pre-operative heart rhythm",
        lvef_cat ~ "LVEF category",
        angina_status ~ "CCS angina class 4",  
        nyha_class ~ "NYHA class 3/4",
        pulmonary_dis ~ "History of pulmonary disease",
        htn ~ "History of hypertension",
        optype_cabg_oth ~ "Procedure type",
        urgency ~ "Elective surgery",
        bypass_on ~ "Cardiopulmonary bypass (on-pump)",
        bypass_min ~ "Bypass time, on-pump patients (min)",
        clamp_min ~ "Cross-clamp time, on-pump patients (min)",
        previous_mi ~ "Previous MI",
        previous_surgery ~ "Previous cardiac surgery",
        extracardiac_arteriopathy ~ "Extracardiac arteriopathy",
        has_both ~ "Complete Multi-omics Data"
    )
    ) %>%
    add_p(
      # Automatically chooses T-test/ANOVA for Mean/SD and Wilcoxon for Median/IQR
      test = list(creatinine_pre ~ "wilcox.test", creatinine_post ~ "wilcox.test",
                  bypass_min ~ "wilcox.test", clamp_min ~ "wilcox.test") 
    ) %>%
    bold_p() %>%
    italicize_levels()
  
  # Save individual table
  file_name <- paste0("table1_comparison_", out_col)
  as_tibble(comp_table) %>% write_csv(file.path(output_dir, paste0(file_name, ".csv")))
  comp_table %>% as_gt() %>% gtsave(file.path(output_dir, paste0(file_name, ".html")))
  message(paste("Saved:", file_name))
}