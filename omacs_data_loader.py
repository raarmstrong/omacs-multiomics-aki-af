# omacs_data_loader.py
import os
import re
import pandas as pd
import numpy as np
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        pass
from scipy import stats
from scipy.stats import rankdata, norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import recall_score, precision_score, f1_score, balanced_accuracy_score


def is_dry_run():
    """OMACS_DRY_RUN=1 runs one CV repeat instead of 20, to check paths and imports quickly. Off by default."""
    return os.environ.get("OMACS_DRY_RUN", "0") not in ("", "0")


def get_cv_strategy():
    """Repeated stratified 3-fold CV, 20 repeats (1 in a dry run), seed 42."""
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1 if is_dry_run() else 20, random_state=42)


def n_jobs():
    """Parallel CV workers: $N_JOBS, default 20 as before. Does not change results."""
    return int(os.environ.get("N_JOBS", "20"))


def output_path(*parts):
    """Path for results: under $OUTPUT_ROOT when set, otherwise relative to the current directory as before."""
    return os.path.join(os.environ.get("OUTPUT_ROOT", "."), *parts)


def target_prevalence(outcome):
    """Population incidence in the OMACS registry, used to recalibrate probabilities and weight net benefit."""
    return 0.25 if "kidneyinj" in outcome else 0.35  # AKI 25%, AF 35%


EN, RF = "ElasticNet Logistic Regression", "Random Forest"

# Proteomic models carried into the post hoc analyses (ROC, decision curve, calibration, severity, benchmark
# scores, feature importance, final model); the first per outcome is the primary one. Combined: the best setting
# at that timepoint by exact mean CV AUC (compare_prot.py). Clinical comparator: the best clinical model at that
# timepoint, as in Supplementary Table 14 (clinical models run at k=5 only). Chosen 2026-11-30 from the
# bypass-adjusted run; compare_prot.py warns if its table picks a different Combined setting.
HEADLINE_MODELS = {
    "kidneyinj": [
        {"timepoint": "24hr", "model": EN, "k": 5, "clinical_model": RF},
        {"timepoint": "delta", "model": RF, "k": 10, "clinical_model": RF},
    ],
    "af2": [
        {"timepoint": "delta", "model": EN, "k": 5, "clinical_model": EN},
    ],
}


def prot_file(kind, pipeline, model, outcome, timepoint, k):
    """A per-model file written by models_prot.py; kind is 'dca_data', 'nested_cv_results_pipeline' or
    'feature_consistency'. Clinical models exist at k=5 only."""
    return output_path("models_prot", f"{kind}_{pipeline}_{model}_{outcome}_{timepoint}_{int(k)}.csv")


def exact_cv_summary(summary, results_dir):
    """The models_*.py summaries round every mean and SD to 2 dp. Replace them with exact values from the
    per-fold files, so that choosing the best setting does not depend on rounding."""
    s = summary.copy()
    k_col = "k" if "k" in s.columns else "k_val"
    for i, r in s.iterrows():
        f = os.path.join(results_dir, f"nested_cv_results_pipeline_{r['pipeline']}_{r['model']}_{r['outcome']}_"
                                      f"{r['timepoint']}_{int(r[k_col])}.csv")
        if not os.path.exists(f):
            print(f"[WARNING] per-fold file not found, keeping the rounded summary values: {os.path.basename(f)}")
            continue
        folds = pd.read_csv(f)
        for col in [c for c in folds.columns if c.startswith("test_") and f"{c}_mean" in s.columns]:
            s.at[i, f"{col}_mean"] = folds[col].mean()
            s.at[i, f"{col}_std"] = folds[col].std()
    return s


def olink_names():
    """Olink feature id -> assay name, from $METABOPREP_OLINK/qc/features.tsv ({} if not found)."""
    load_dotenv()
    path = os.path.join(os.environ.get("METABOPREP_OLINK", "."), "qc/features.tsv")
    if not os.path.exists(path):
        return {}
    names = pd.read_csv(path, sep="\t")
    return dict(zip(names["feature_id"], names["Assay"]))


def cpb_adjust():
    """OMACS_CPB_ADJUST=1 adjusts every analysis for cardiopulmonary bypass, as in the paper. run_all.py sets it
    (unless --unadjusted); a script run on its own without it is unadjusted.
    Models: on/off-pump at all timepoints; CPB and cross-clamp minutes after surgery (get_features_for_timepoint).
    Case-control tests: see cpb_test_covariates()."""
    return os.environ.get("OMACS_CPB_ADJUST", "0") not in ("", "0")


CPB_EXTRA_COLS = ["cabg", "cpb_time", "xc_time"]  # carried to the delta rows with the covariates


def cpb_file():
    """OMACS database with pump / cpb_time / xc_time: $CPB_FILE, else CLINICALDIR/omacs_database.xlsx."""
    load_dotenv()
    return os.environ.get("CPB_FILE") or os.path.join(os.environ.get("CLINICALDIR", "."), "omacs_database.xlsx")


def load_cpb(path):
    if path.lower().endswith((".xlsx", ".xls")):
        clin = pd.read_excel(path, engine="openpyxl")
    else:
        clin = pd.read_csv(path, low_memory=False)
    clin.columns = clin.columns.astype(str).str.strip()
    need = ["studyid", "pump", "cpb_time", "xc_time"]
    missing = [c for c in need if c not in clin.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    c = clin[need].drop_duplicates("studyid").copy()
    for col in ["cpb_time", "xc_time"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    on = c["pump"].eq("On pump")
    off = c["pump"].eq("Off pump")
    # off-pump recorded but CPB time > 0: treat as on bypass (conversion / miscoding)
    converted = off & (c["cpb_time"] > 0)
    c["on_pump"] = np.where(on | converted, 1, np.where(off, 0, np.nan))
    # off-pump: no bypass, so 0 minutes (structurally zero, not missing)
    c.loc[c["on_pump"] == 0, ["cpb_time", "xc_time"]] = 0
    return c[["studyid", "on_pump", "cpb_time", "xc_time"]], c.loc[converted, "studyid"].tolist()


def cpb_test_covariates(timepoint):
    """Covariates for the case-control tests when adjusting for bypass: CABG vs other and on/off-pump,
    plus CPB minutes after surgery (as M2 in bypass_adjustment.py; cross-clamp minutes are its sensitivity analysis).
    Empty when not adjusting, so the original tests run unchanged."""
    if not cpb_adjust():
        return []
    return ["cabg", "on_pump"] + ([] if timepoint == "bl" else ["cpb_time"])


def ols(y, X):
    """OLS with intercept (numpy only). Returns dict of {term: (beta, se, p)} and n."""
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    n = len(d)
    if n < X.shape[1] + 3:
        return None, n
    yv = d["_y"].to_numpy(float)
    Xv = np.column_stack([np.ones(n), d[X.columns].to_numpy(float)])
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ beta
    dof = n - Xv.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.pinv(Xv.T @ Xv)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    names = ["const"] + list(X.columns)
    return {nm: (b, s, pv) for nm, b, s, pv in zip(names, beta, se, p)}, n



def logit(y, X, max_iter=50):
    """Logistic regression with intercept by Newton-Raphson (numpy only). Returns {term: (beta, se, p)} and n,
    or None if it does not converge (e.g. perfect separation)."""
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    n = len(d)
    yv = d["_y"].to_numpy(float)
    Xv = np.column_stack([np.ones(n), d[X.columns].to_numpy(float)])
    beta = np.zeros(Xv.shape[1])
    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-(Xv @ beta)))
        H = Xv.T @ (Xv * (mu * (1 - mu))[:, None])
        try:
            step = np.linalg.solve(H, Xv.T @ (yv - mu))
        except np.linalg.LinAlgError:
            return None, n
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    else:
        return None, n
    if np.max(np.abs(beta)) > 15:  # separation: estimates diverge
        return None, n
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    p = 2 * norm.sf(np.abs(beta / se))
    names = ["const"] + list(X.columns)
    return {nm: (b, s_, pv) for nm, b, s_, pv in zip(names, beta, se, p)}, n


def adjusted_group_p(data, feature, outcome, covars, binary=False):
    """p-value for the outcome coefficient: OLS of the feature on outcome + covars (logistic regression for
    a binary feature), complete cases. NaN if the model cannot be fitted."""
    d = data[[feature, outcome] + covars].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < len(covars) + 5 or d[outcome].nunique() < 2 or d[feature].nunique() < 2:
        return np.nan
    fit, _ = (logit if binary else ols)(d[feature], d[[outcome] + covars])
    return float(fit[outcome][2]) if fit else np.nan


def recalibrate_probabilities(y_prob, rho_train=0.5, rho_target=0.25):
    """
    Recalibrates probabilities from a training prevalence to a target prevalence
    using the odds-ratio adjustment method.
    """
    # Prevent division by zero or log of zero
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    
    adj_factor = (rho_target / rho_train) / ((1 - rho_target) / (1 - rho_train))
    y_prob_adj = (y_prob * adj_factor) / (y_prob * adj_factor + (1 - y_prob))
    return y_prob_adj


def outcomes_file():
    """Outcomes + clinical predictors file: $OUTCOMES_FILE when set, else WORKINGDIR/outcomes_predictors.csv."""
    load_dotenv()
    working_dir = os.environ.get("WORKINGDIR", ".")
    return os.environ.get("OUTCOMES_FILE") or os.path.join(working_dir, "outcomes_predictors.csv")


def enrich_outcomes_with_creatinine(outcomes_df):
    load_dotenv()
    CLINICAL_DIR = os.environ.get("CLINICALDIR", ".")
    creatinine_path = os.path.join(CLINICAL_DIR, "creatinine.csv")
    
    if os.path.exists(creatinine_path):
        creatinine_df = pd.read_csv(creatinine_path)
        
        # Handle different potential column names for postop creatinine
        postop_col = None
        if 'measurement_2' in creatinine_df.columns:
            postop_col = 'measurement_2'
        elif 'creatinine_postop_arrival' in creatinine_df.columns:
            postop_col = 'creatinine_postop_arrival'
            
        if postop_col:
            # Select and rename to standard internal name
            creatinine_df = creatinine_df[['studyid', postop_col]].rename(columns={postop_col: 'postop_creatinine'})
            
            # Merge, but don't duplicate column if it already exists
            if 'postop_creatinine' in outcomes_df.columns:
                outcomes_df = outcomes_df.drop(columns=['postop_creatinine'])
                
            outcomes_df = pd.merge(outcomes_df, creatinine_df, on='studyid', how='left')
        else:
            print(f"Warning: Neither 'measurement_2' nor 'creatinine_postop_arrival' found in {creatinine_path}.")
    else:
        print(f"Warning: {creatinine_path} not found. postop_creatinine will not be added.")
    
    return outcomes_df

def load_prot_data():
    load_dotenv()
    OLINK_DIR = os.environ.get("OLINKDIR", ".")
    METABOPREP_OLINK = os.environ.get("METABOPREP_OLINK", ".")
    WORKING_DIR = os.environ.get("WORKINGDIR", ".")
    
    olink_key_path = os.path.join(OLINK_DIR, "olink_sample_key.csv")
    olink_path = os.path.join(METABOPREP_OLINK, "qc/data.tsv")
    outcomes_path = outcomes_file()
    
    olink_qc = pd.read_csv(olink_path, sep="\t")
    key = pd.read_csv(olink_key_path)
    outcomes = pd.read_csv(outcomes_path)
    
    # Enrich with post-op creatinine directly in Python
    outcomes = enrich_outcomes_with_creatinine(outcomes)
    
    # Preprocess key and merge
    key = key[key["barcode"].apply(lambda x: str(x).isdigit())]
    key["barcode"] = key["barcode"].astype(int)
    prot = olink_qc.merge(key, left_on="sample_id", right_on="barcode", how="left")
    prot.rename(columns={"time_point": "SAMPLE_DESCRIPTION"}, inplace=True)
    prot.drop(columns=["sample_id", "barcode"], inplace=True)
    
    # Normalize timepoints
    prot["SAMPLE_DESCRIPTION"] = prot["SAMPLE_DESCRIPTION"].replace({
        "Pre-Op": "bl",
        "24hr": "24hr"
    })
    
    exclude_cols = ["studyid", "SAMPLE_DESCRIPTION"]
    return prot, outcomes, exclude_cols

def load_data(omics_type="metab"):
    load_dotenv()
    WORKING_DIR = os.environ.get("WORKINGDIR", ".")
    
    if omics_type == "metab":
        omics_path = os.path.join(WORKING_DIR, "metabolon_data.tsv")
        omics_df = pd.read_csv(omics_path, sep="\t")
        exclude_cols_omics = ["studyid", "sample_id", "CLIENT_IDENTIFIER", "SAMPLE_DESCRIPTION"]
    elif omics_type == "ngh":
        NGH_DIR = os.environ.get("NGHDIR", ".")
        ngh_path = os.path.join(NGH_DIR, "data.tsv")
        omics_df = pd.read_csv(ngh_path, sep="\t")
        exclude_cols_omics = ["studyid", "sample_id", "CLIENT_IDENTIFIER", "SAMPLE_DESCRIPTION", "barcode", "Unnamed: 4", "Plate", "Well"]

        # take out ratios/percentages
        pct_cols = [col for col in omics_df.columns if '%' in col.lower()]
        omics_df.drop(columns=pct_cols, inplace=True, errors='ignore')

        # need to merge in studyid and timepoints for this dataset
        key_path = os.path.join(NGH_DIR, "nightingale_sample_key.csv")
        if os.path.exists(key_path):
            key_df = pd.read_csv(key_path)
            key_df['sample_id'] = key_df.apply(lambda x: str(x['Plate']) + '_' + str(x['Well']), axis=1)
            omics_df['sample_id'] = omics_df['sample_id'].apply(lambda x: str(x).split('_')[0] + '_' + str(x).split('_')[1])
            omics_df = omics_df.merge(key_df, on="sample_id", how="left")
            omics_df.rename(columns={"time_point": "SAMPLE_DESCRIPTION"}, inplace=True)

    elif omics_type == "prot":
        return load_prot_data()
    else:
        raise ValueError("Unsupported omics_type")
        
    outcomes_path = outcomes_file()
    outcomes_df = pd.read_csv(outcomes_path)
    
    # Enrich with post-op creatinine directly in Python
    outcomes_df = enrich_outcomes_with_creatinine(outcomes_df)
    
    return omics_df, outcomes_df, exclude_cols_omics

def preprocess_omics(omics_df, exclude_cols):
    omics_cols = [col for col in omics_df.columns if col not in exclude_cols]
    
    # Missingness recategorisation (>20% missing -> binary)
    missing_frac = omics_df[omics_cols].isnull().mean()
    to_bin_cols = missing_frac[missing_frac > 0.2].index.tolist()
    if to_bin_cols:
        omics_df[to_bin_cols] = omics_df[to_bin_cols].notnull().astype(int)
        
    # High correlation removal (r>0.9)
    corr_matrix = omics_df[omics_cols].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.9)]
    omics_df.drop(columns=to_drop, inplace=True)

    if to_bin_cols:
        print(f"Preprocessing: {len(to_bin_cols)} columns converted to binary due to >20% missingness.")
    if to_drop:
        print(f"Preprocessing: {len(to_drop)} columns removed due to high correlation.")

    final_omics_cols = [col for col in omics_cols if col not in to_drop]
    return omics_df, final_omics_cols, to_bin_cols

def get_covariates(df):
    covar_cols = [
        'age', 'sex', 'optype_cabg_oth', 'a201anginastatuspresurgery', 
        'a202dyspnoeastatuspresurgery', 'a204intervalbetweensurgeryandlas',
        'a210historyofhypertension', 'a211cigarettesmokinghistory',
        'a21a20actualcreatinineattimeofsu', 'a213historyofpulmonarydisease', 
        'a217extracardiacarteriopathy', 'a218preoperativeheartrhythm', 
        'a228ejectionfractioncategory', 'a235operativeurgency', 
        'a237height', 'a238weight', 'ethnicgroup_cicu'
    ]
    
    # Cleaning
    df['a201anginastatuspresurgery'] = df['a201anginastatuspresurgery'].apply(
        lambda x: 1 if x == '4. Symptoms at rest or minimal activity' else 0
    ).astype('str')
    df['a202dyspnoeastatuspresurgery'] = df['a202dyspnoeastatuspresurgery'].apply(
        lambda x: '3. Marked limitation of ordinary physical activity' if x == '4. Symptoms at rest or minimal activity' else x
    ).astype('str')
    df['a209diabetesmanagement'] = df.get('a209diabetesmanagement', pd.Series([np.nan]*len(df))).apply(
        lambda x: 1 if x == '3. Insulin' else 0
    ).astype('str')
    df['a213historyofpulmonarydisease'] = df['a213historyofpulmonarydisease'].apply(
        lambda x: 1 if str(x).startswith('1') else (0 if str(x).startswith('0') else np.nan)
    ).astype('str')
    df['a218preoperativeheartrhythm'] = df['a218preoperativeheartrhythm'].apply(
        lambda x: 0 if str(x).startswith('0') else 1
    ).astype('str')

    def categorize_lvef(x):
        if x in ['1. Good (LVEF > 50%)']: return 'good'
        elif x in ['2. Moderate (LVEF 31 - 50%)', '2. Fair (LVEF 30 - 50%)']: return 'moderate'
        elif x in ['3. Poor (LVEF < 30%)', '3. Poor (LVEF 21 - 30%)', '4. Very Poor (LVEF <21%)']: return 'poor_very_poor'
        else: return np.nan
    df['a228ejectionfractioncategory'] = df['a228ejectionfractioncategory'].apply(categorize_lvef)
    df['ethnicgroup_cicu'] = df['ethnicgroup_cicu'].replace('99', np.nan)

    if cpb_adjust():
        cpb, _ = load_cpb(cpb_file())
        df = df.drop(columns=[c for c in cpb.columns if c != "studyid" and c in df.columns])
        df = df.merge(cpb, on="studyid", how="left")
        df["cabg"] = df["optype_cabg_oth"].map({"CABG": 1, "Other": 0})
        ids = df.drop_duplicates("studyid")
        print(f"CPB adjustment: {len(ids)} patients; missing on/off-pump {int(ids['on_pump'].isnull().sum())}, "
              f"CPB minutes {int(ids['cpb_time'].isnull().sum())}, cross-clamp minutes {int(ids['xc_time'].isnull().sum())}")
        covar_cols = covar_cols + ["on_pump"]  # planned before surgery

    return df, covar_cols

def get_outcomes(df):
    outcome_cols = [
        'af2', 'kidneyinj', 'kidneyinj_stage', 'stroke2', 'death_yr1', 
        'afakistud', 'delirium', 'cam_icu_abnormal'
    ]
    df['kidneyinj_2plus'] = df['kidneyinj_stage'].apply(lambda x: 1 if x > 1 else 0)
    outcome_cols.append('kidneyinj_2plus')
    return df, outcome_cols

def create_delta_timepoint(df, omics_feature_cols, outcome_cols, covar_cols, post_op_timepoint='2hr'):
    df_bl = df[df['SAMPLE_DESCRIPTION'] == 'bl'].copy()
    df_post = df[df['SAMPLE_DESCRIPTION'] == post_op_timepoint].copy()
    
    df_bl_indexed = df_bl.set_index('studyid')[omics_feature_cols]
    df_post_indexed = df_post.set_index('studyid')[omics_feature_cols]
    
    df_delta = df_post_indexed - df_bl_indexed
    df_delta.reset_index(inplace=True)
    df_delta = df_delta[(df_delta['studyid'].isin(df_bl['studyid'])) & (df_delta['studyid'].isin(df_post['studyid']))]
    df_delta['SAMPLE_DESCRIPTION'] = 'delta'
    
    # Merge outcomes and clinical covariates back
    missing_cols = [col for col in (outcome_cols + covar_cols + ['postop_creatinine'] + CPB_EXTRA_COLS) if col in df.columns and col not in df_delta.columns]
    df_delta = pd.merge(df_delta, df_bl[['studyid'] + missing_cols], on='studyid', how='left')
    
    return pd.concat([df, df_delta], ignore_index=True)

def get_multi_data(metab_type="metab"):
    # Load metabolomics (dynamically switches between 'metab' and 'ngh')
    metab, _, exclude_metab = load_data(omics_type=metab_type)
    if metab_type == "ngh":
        # as in models_nightingale.py: Nightingale features are not binarised or correlation-filtered
        final_metab_cols, to_bin_metab = [col for col in metab.columns if col not in exclude_metab], []
    else:
        metab, final_metab_cols, to_bin_metab = preprocess_omics(metab, exclude_metab)
    
    # Load proteomics
    prot, outcomes, exclude_prot = load_data(omics_type="prot")
    prot, final_prot_cols, _ = preprocess_omics(prot, exclude_prot)
    
    # Normalize timepoints for multi-omics
    # Both 'metab' and 'ngh' use '2hr', while 'prot' uses '24hr'
    metab["timepoint_group"] = metab["SAMPLE_DESCRIPTION"].replace({"bl": "bl", "2hr": "post_op"})
    prot["timepoint_group"] = prot["SAMPLE_DESCRIPTION"].replace({"bl": "bl", "24hr": "post_op"})
    
    # Merge Omics (added ngh-specific metadata columns to the ignore drop list)
    omics_df = pd.merge(
        metab.drop(columns=["SAMPLE_DESCRIPTION", "sample_id", "CLIENT_IDENTIFIER", "barcode", "Plate", "Well", "Unnamed: 4"], errors='ignore'),
        prot.drop(columns=["SAMPLE_DESCRIPTION"], errors='ignore'),
        on=["studyid", "timepoint_group"],
        how="inner"
    )
    
    df = pd.merge(omics_df, outcomes, on="studyid", how="inner")
    df, base_covar_cols = get_covariates(df)
    df, outcome_cols = get_outcomes(df)
    
    # Define subsets
    binary_metab_cols = [col for col in to_bin_metab if col in final_metab_cols]
    cont_metab_cols = [col for col in final_metab_cols if col not in binary_metab_cols]
    
    # Create delta
    df_bl = df[df['timepoint_group'] == 'bl'].copy()
    df_post = df[df['timepoint_group'] == 'post_op'].copy()
    
    all_omics_cols = final_metab_cols + final_prot_cols
    df_bl_indexed = df_bl.set_index('studyid')[all_omics_cols]
    df_post_indexed = df_post.set_index('studyid')[all_omics_cols]
    
    df_delta = df_post_indexed - df_bl_indexed
    df_delta.dropna(how='all', inplace=True)
    df_delta.reset_index(inplace=True)
    df_delta['timepoint_group'] = 'delta'
    
    missing_cols = [col for col in (outcome_cols + base_covar_cols + ['postop_creatinine'] + CPB_EXTRA_COLS) if col in df.columns and col not in df_delta.columns]
    df_delta = pd.merge(df_delta, df_bl[['studyid'] + missing_cols], on='studyid', how='left')
    
    df = pd.concat([df, df_delta], ignore_index=True)
    
    return df, final_metab_cols, cont_metab_cols, binary_metab_cols, final_prot_cols, base_covar_cols, outcome_cols

def get_features_for_timepoint(base_covars, timepoint):
    """
    Returns the list of clinical covariates to include for a given timepoint.
    Baseline ('bl') only includes pre-operative variables.
    Postoperative and Delta include 'postop_creatinine', and CPB and cross-clamp minutes when adjusting for bypass.
    """
    cols = base_covars.copy()
    if timepoint in ['2hr', '24hr', 'post_op', 'delta']:
        if 'postop_creatinine' not in cols:
            cols.append('postop_creatinine')
        if cpb_adjust():
            cols += [c for c in ['cpb_time', 'xc_time'] if c not in cols]
    return cols


# Proteomic models as built by models_prot.py, for scripts that refit them (shap_importance.py,
# final_model.py). final_model.py checks that these reproduce models_prot.py's per-fold AUCs.
KEEP_CLINICAL = ['a21a20actualcreatinineattimeofsu', 'postop_creatinine', 'on_pump', 'cpb_time', 'xc_time']


def prot_model_data():
    """(df with bl, 24hr and delta rows, protein columns, clinical covariates), as in models_prot.py."""
    prot, outcomes, exclude_cols = load_data(omics_type="prot")
    prot, final_prot_cols, _ = preprocess_omics(prot, exclude_cols)
    df = pd.merge(prot, outcomes, on="studyid", how="inner")
    df, base_covar_cols = get_covariates(df)
    df, outcome_cols = get_outcomes(df)
    df = create_delta_timepoint(df, final_prot_cols, outcome_cols, base_covar_cols, post_op_timepoint='24hr')
    return df, final_prot_cols, base_covar_cols


def prot_design(df, final_prot_cols, base_covar_cols, outcome_col, timepoint):
    """X, y, studyids, clinical numeric and categorical columns for one outcome and timepoint, as in models_prot.py
    (clinical variables > 10% missing dropped except KEEP_CLINICAL; patients > 80% missing dropped)."""
    df_tp = df[df['SAMPLE_DESCRIPTION'] == timepoint].copy()
    covars = get_features_for_timepoint(base_covar_cols, timepoint)
    missing = df_tp[covars].isnull().mean()
    covars = [c for c in covars if missing[c] <= 0.1 or c in KEEP_CLINICAL]
    if outcome_col == 'delirium':
        y = df_tp[outcome_col].apply(lambda x: 1 if x is True else 0)
    elif outcome_col in ['death_yr1', 'kidneyinj_2plus']:
        y = df_tp[outcome_col]
    else:
        y = df_tp[outcome_col].apply(lambda x: 1 if x == 'yes' else 0)
    X = df_tp[final_prot_cols + covars]
    keep = X.isnull().mean(axis=1) <= 0.8
    X, y = X.loc[keep], y.loc[keep]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return (X, y, df_tp.loc[keep, 'studyid'],
            [c for c in covars if c in num_cols], [c for c in covars if c in cat_cols])


def prot_pipeline(pipeline, model, k, final_prot_cols, clin_num_cols, clin_cat_cols, n_samples):
    """Unfitted 'Combined', 'Clinical' or 'Prot' pipeline with model EN or RF, as in models_prot.py."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.preprocessing import QuantileTransformer

    num_pipeline = Pipeline([
        ("imputer", IterativeImputer(estimator=BayesianRidge(), max_iter=10, min_value=0.0,
                                     imputation_order='ascending', random_state=42)),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(drop='first'))
    ])
    prot_select_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('ranknorm', QuantileTransformer(output_distribution='normal', n_quantiles=min(n_samples, 1000),
                                         subsample=100000, random_state=42)),  # 1e5 in models_prot.py
        ("select", SelectKBest(score_func=f_classif, k=k))
    ])
    parts = {
        "Combined": [("prot_select", prot_select_pipeline, final_prot_cols), ("num", num_pipeline, clin_num_cols),
                     ("cat", cat_pipeline, clin_cat_cols)],
        "Clinical": [("num", num_pipeline, clin_num_cols), ("cat", cat_pipeline, clin_cat_cols)],
        "Prot": [("prot_select", prot_select_pipeline, final_prot_cols)],
    }[pipeline]
    if model == RF:
        clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=1, max_depth=10,
                                     class_weight="balanced", max_features="sqrt", max_samples=0.8,
                                     min_samples_leaf=5, min_samples_split=10)
    elif model == EN:
        clf = LogisticRegression(penalty="elasticnet", solver="saga", random_state=42, max_iter=10000,
                                 l1_ratio=0.5, C=1, class_weight="balanced")
    else:
        raise ValueError(f"unknown model: {model}")
    return make_pipeline(ColumnTransformer(parts, remainder="drop"), clf)


def transformed_feature_names(fitted_pipe, final_prot_cols, clin_num_cols, clin_cat_cols):
    """Names of the columns entering the classifier of a fitted prot_pipeline(): selected proteins, then clinical
    numeric, then one-hot clinical categories."""
    ct = fitted_pipe.steps[0][1]
    names = []
    if "prot_select" in ct.named_transformers_:
        mask = ct.named_transformers_["prot_select"].named_steps["select"].get_support()
        names += list(np.array(final_prot_cols)[mask])
    if "num" in ct.named_transformers_ and clin_num_cols:
        names += list(clin_num_cols)
    if "cat" in ct.named_transformers_ and clin_cat_cols:
        enc = ct.named_transformers_["cat"].named_steps["encoder"]
        names += list(enc.get_feature_names_out(clin_cat_cols) if hasattr(enc, "get_feature_names_out")
                      else enc.get_feature_names(clin_cat_cols))  # scikit-learn < 1.0
    return names


# Short display names for clinical features (labels in figures and tables only)
SHORT_NAMES = {
    'age': 'Age', 'sex': 'Sex', 'optype_cabg_oth': 'Procedure', 'a201anginastatuspresurgery': 'CCS angina class 4',
    'a202dyspnoeastatuspresurgery': 'Dyspnoea', 'a204intervalbetweensurgeryandlas': 'Previous MI',
    'a210historyofhypertension': 'Hypertension', 'a211cigarettesmokinghistory': 'Smoking',
    'a21a20actualcreatinineattimeofsu': 'Preop creatinine', 'a213historyofpulmonarydisease': 'Pulmonary disease',
    'a217extracardiacarteriopathy': 'Extracardiac arteriopathy', 'a218preoperativeheartrhythm': 'Non-sinus rhythm',
    'a228ejectionfractioncategory': 'LVEF', 'a235operativeurgency': 'Urgency', 'a237height': 'Height',
    'a238weight': 'Weight', 'ethnicgroup_cicu': 'Ethnic group', 'postop_creatinine': 'Postop creatinine',
    'on_pump': 'On bypass', 'cpb_time': 'Bypass time', 'xc_time': 'Cross-clamp time',
}


def feature_label(name, oid_to_name=None, max_len=30):
    """'a202dyspnoeastatuspresurgery_3. Marked limitation ...' -> 'Dyspnoea: Marked limitation ...' (max_len chars);
    an Olink id becomes its assay name when oid_to_name is given."""
    if oid_to_name and name in oid_to_name:
        return oid_to_name[name]  # Olink id -> assay name
    if name in SHORT_NAMES:
        return SHORT_NAMES[name]
    col = max((c for c in SHORT_NAMES if name.startswith(c + '_')), key=len, default=None)
    if col is None:
        return name
    cat = name[len(col) + 1:].strip()
    if cat in ('1', '1.0'):
        return SHORT_NAMES[col]  # binary flags coded 0/1
    if cat in ('nan', 'missing'):
        return f"{SHORT_NAMES[col]}: missing"
    cat = re.sub(r'^\d+\.\s*', '', cat)  # NACSA numbering, e.g. '3. Marked ...'
    for long, short in [(' of ordinary physical activity', ''), (' of physical activity', ''), ('_', ' ')]:
        cat = cat.replace(long, short)
    label = f"{SHORT_NAMES[col]}: {cat}"
    return label if len(label) <= max_len else label[:max_len - 1].rstrip() + '…'


class RankInverseNormalTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = pd.DataFrame(X)
        X_rint = X.apply(lambda col: norm.ppf((rankdata(col, method='average') - 0.5) / len(col)) if np.issubdtype(col.dtype, np.number) else col, axis=0)
        return X_rint.values

class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        # Convert to DataFrame if it's a numpy array to allow column indexing
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        return X[self.columns]

def get_pipelines(cont_metab_cols, non_metab_num_cols, non_metab_cat_cols):
    cont_metab_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rint", RankInverseNormalTransformer())
    ])
    non_metab_num_pipe = Pipeline([
        ("imputer", IterativeImputer(
                estimator=BayesianRidge(), 
                max_iter=10, 
                min_value=0.0, 
                imputation_order='ascending', 
                random_state=42)),
        ("scaler", StandardScaler())
    ])
    non_metab_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(drop='first'))
    ])
    return cont_metab_pipe, non_metab_num_pipe, non_metab_cat_pipe

def get_calibrated_scorers(rho_target):
    """
    Returns a dictionary of scorers that recalibrate probabilities 
    and evaluate predictions at the target prevalence threshold (rho_target).
    """
    def calibrated_predict(estimator, X, rho_train=0.5, rho_target=rho_target):
        probs = estimator.predict_proba(X)[:, 1]
        probs_cal = recalibrate_probabilities(probs, rho_train, rho_target)
        # Decision threshold aligned to population prevalence
        return (probs_cal >= rho_target).astype(int)

    return {
        "recall": lambda est, X, y: recall_score(y, calibrated_predict(est, X), zero_division=0),
        "precision": lambda est, X, y: precision_score(y, calibrated_predict(est, X), zero_division=0),
        "f1": lambda est, X, y: f1_score(y, calibrated_predict(est, X), zero_division=0),
        "balanced_accuracy": lambda est, X, y: balanced_accuracy_score(y, calibrated_predict(est, X)),
        "roc_auc": "roc_auc", 
        "average_precision": "average_precision"
    }

def generate_dca_data(pipe, X, y, studyids, cv_strategy, target_rho=None, fitted_estimators=None):
    """
    Manually iterates through CV splits to calculate stable averaged probabilities for DCA.
    Optional recalibration to target_rho if provided.
    fitted_estimators: the per-fold models from cross_validate(..., return_estimator=True) on the
    same cv_strategy, in split order; reusing them gives the same probabilities without refitting.
    """
    n_samples = X.shape[0]
    proba_sum = np.zeros(n_samples)
    prediction_counts = np.zeros(n_samples)

    for fold, (train_index, test_index) in enumerate(cv_strategy.split(X, y)):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, _ = y.iloc[train_index], y.iloc[test_index]
        
        if fitted_estimators is None:
            model = pipe.fit(X_train, y_train)
        else:
            model = fitted_estimators[fold]
        probs = model.predict_proba(X_test)[:, 1]
        
        proba_sum[test_index] += probs
        prediction_counts[test_index] += 1

    y_probs_averaged = proba_sum / prediction_counts
    
    if target_rho is not None:
        y_probs_averaged = recalibrate_probabilities(y_probs_averaged, rho_train=0.5, rho_target=target_rho)
        
    return pd.DataFrame({
        'studyid': studyids,
        'y_true': y.values,
        'y_prob': y_probs_averaged
    })
