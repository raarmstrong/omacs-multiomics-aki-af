# --------------------------------------------------------------------------------------------------
# scripts/03_surgery_response/response_prot.py
#
# Olink proteins: change from before to 24 h after surgery across the cohort (paired t-tests, BH-FDR),
# and AKI/AF case-control differences in that change, adjusted for procedure type and bypass; trajectories of
# the proteins with FDR < 0.05 for AKI.
#
# Reads:  Olink data via omacs_data_loader (OLINKDIR, METABOPREP_OLINK), OUTCOMES_FILE
# Writes: surgery_response_prot/ (global_surgery_response.csv, <outcome>_differential_delta.csv, trajectory plot)
# Step:   response_prot (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel, ttest_ind
from statsmodels.stats.multitest import multipletests
import warnings

# Import custom data loader
from omacs_data_loader import (
    output_path,
    load_data, preprocess_omics, get_covariates, get_outcomes, 
    create_delta_timepoint, cpb_test_covariates, adjusted_group_p
)

warnings.filterwarnings("ignore")

# --- Load and Preprocess Data ---
# Load proteomics data
prot, outcomes, exclude_cols = load_data(omics_type="prot")

# In characterization, we want the friendly names
load_dotenv = __import__('dotenv').load_dotenv
load_dotenv()
METABOPREP_OLINK = os.environ.get("METABOPREP_OLINK", ".")
olink_names_path = os.path.join(METABOPREP_OLINK, "qc/features.tsv")
if os.path.exists(olink_names_path):
    olink_names = pd.read_csv(olink_names_path, sep="\t")
    oid_to_name = dict(zip(olink_names["feature_id"], olink_names["Assay"]))
    prot.rename(columns=oid_to_name, inplace=True)

prot, final_prot_cols, _ = preprocess_omics(prot, exclude_cols)

df = pd.merge(prot, outcomes, on="studyid", how="inner")
df, base_covar_cols = get_covariates(df)
df, outcome_cols = get_outcomes(df)

# Create delta timepoint (using 24hr for proteomics)
df = create_delta_timepoint(df, final_prot_cols, outcome_cols, base_covar_cols, post_op_timepoint='24hr')

# Convert outcomes to 1/0 for analysis
analysis_outcomes = ['af2', 'kidneyinj']
for outcome_col in analysis_outcomes:
    df[outcome_col] = df[outcome_col].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)

# Identify filtered columns for analysis
missing_feature_cols = df[final_prot_cols].isnull().mean()
prot_cols_filtered = [col for col in final_prot_cols if missing_feature_cols[col] <= 0.1]

df_bl = df[df['SAMPLE_DESCRIPTION'] == 'bl']
df_24hr = df[df['SAMPLE_DESCRIPTION'] == '24hr']
df_delta = df[df['SAMPLE_DESCRIPTION'] == 'delta']

# --- SECTION 1: GLOBAL RESPONSE ---
print("\n--- Analyzing Global Response (Pre-Op vs 24hr) ---")
common_ids = list(set(df_bl['studyid']) & set(df_24hr['studyid']))
global_stats = []

for prot_name in prot_cols_filtered:
    pre_values = df_bl.set_index('studyid').loc[common_ids, prot_name]
    post_values = df_24hr.set_index('studyid').loc[common_ids, prot_name]
    
    t_stat, p_val = ttest_rel(post_values, pre_values, nan_policy='omit')
    mean_diff = post_values.mean() - pre_values.mean()
    
    global_stats.append({
        'protein': prot_name,
        'p_value': p_val,
        'mean_delta': mean_diff,
        'direction': 'Increased' if mean_diff > 0 else 'Decreased'
    })

global_df = pd.DataFrame(global_stats)
global_df['p_adj'] = multipletests(global_df['p_value'].fillna(1), method='fdr_bh')[1]
global_df = global_df.sort_values('p_adj')

# --- SECTION 2: DIFFERENTIAL RESPONSE ---
def analyze_differential_response(outcome_name):
    print(f"\n--- Analyzing Differential Delta for {outcome_name} ---")
    diff_stats = []
    covars = cpb_test_covariates('delta')  # bypass covariates when OMACS_CPB_ADJUST=1, else none
    for prot_name in prot_cols_filtered:
        cases = df_delta[df_delta[outcome_name] == 1][prot_name]
        controls = df_delta[df_delta[outcome_name] == 0][prot_name]
        
        if covars:
            p_val = adjusted_group_p(df_delta, prot_name, outcome_name, covars)
        else:
            t_stat, p_val = ttest_ind(cases, controls, nan_policy='omit')
        diff_stats.append({
            'protein': prot_name,
            'p_value': p_val,
            'delta_case_mean': cases.mean(),
            'delta_control_mean': controls.mean(),
            'diff_in_deltas': cases.mean() - controls.mean()
        })
    diff_df = pd.DataFrame(diff_stats)
    diff_df['p_adj'] = multipletests(diff_df['p_value'].fillna(1), method='fdr_bh')[1]
    if covars:
        diff_df['adjusted_for'] = '+'.join(covars)
    return diff_df.sort_values('p_adj')

# --- SECTION 3: VISUALIZATION ---
def plot_top_protein_grid(full_df, diff_results_df, outcome_name, top_n=6):
    top_proteins = diff_results_df.head(top_n)['protein'].tolist()
    plot_df = full_df[full_df['SAMPLE_DESCRIPTION'].isin(['bl', '24hr'])].copy()
    n_cols = 3
    n_rows = math.ceil(top_n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten()
    
    for i, prot_name in enumerate(top_proteins):
        sns.lineplot(
            data=plot_df, x='SAMPLE_DESCRIPTION', y=prot_name, hue=outcome_name, 
            ax=axes[i], marker='o', ci=95, err_style="bars", 
            palette={1: 'firebrick', 0: 'steelblue'}, legend=False  # colours are given in the figure caption
        )
        p_adj = diff_results_df.loc[diff_results_df['protein'] == prot_name, 'p_adj'].values[0]
        p_txt = "< 0.0001" if p_adj < 0.0001 else f"= {p_adj:.4f}"
        axes[i].set_title(f"{prot_name}\n(FDR p {p_txt})")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Normalized Level")
    
    for j in range(i + 1, len(axes)): fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/top_{top_n}_trajectories_{outcome_name}.png", dpi=300)

# --- SECTION 4: CASE/CONTROL TABLES WITH POSTOP CREATININE ---
def compare_at_timepoint(full_df, timepoint_label, outcome_name):
    print(f"\n--- Case/Control at {timepoint_label} for {outcome_name} ---")
    df_tp = full_df[full_df['SAMPLE_DESCRIPTION'] == timepoint_label].copy()
    
    # Include clinical predictors like creatinine in the comparison
    clin_cols = ['a21a20actualcreatinineattimeofsu']
    if 'postop_creatinine' in df_tp.columns:
        clin_cols.append('postop_creatinine')
    
    stats_cols = prot_cols_filtered + clin_cols
    tp_stats = []
    covars = cpb_test_covariates(timepoint_label)
    for col in stats_cols:
        cases = df_tp[df_tp[outcome_name] == 1][col]
        controls = df_tp[df_tp[outcome_name] == 0][col]
        if len(cases.dropna()) > 1 and len(controls.dropna()) > 1:
            if covars:
                p = adjusted_group_p(df_tp, col, outcome_name, covars)
            else:
                _, p = ttest_ind(cases, controls, nan_policy='omit')
            tp_stats.append({
                'feature': col, 'mean_cases': cases.mean(), 'mean_controls': controls.mean(),
                'difference': cases.mean() - controls.mean(), 'p_value': p
            })
    res_df = pd.DataFrame(tp_stats)
    res_df['p_adj'] = multipletests(res_df['p_value'].fillna(1), method='fdr_bh')[1]
    if covars:
        res_df['adjusted_for'] = '+'.join(covars)
    return res_df.sort_values('p_value')

# --- EXECUTION ---
output_dir = output_path("surgery_response_prot")
os.makedirs(output_dir, exist_ok=True)

global_df.to_csv(f"{output_dir}/global_surgery_response.csv", index=False)

for outcome in analysis_outcomes:
    diff_df = analyze_differential_response(outcome)
    diff_df.to_csv(f"{output_dir}/{outcome}_differential_delta.csv", index=False)
    n_sig = int((diff_df['p_adj'] < 0.05).sum())
    plot_top_protein_grid(df, diff_df, outcome, top_n=n_sig if n_sig else 12)  # all FDR-significant proteins (Figure 5); top 12 if none
    
    compare_at_timepoint(df, 'bl', outcome).to_csv(f"{output_dir}/{outcome}_baseline_comparison.csv", index=False)
    compare_at_timepoint(df, '24hr', outcome).to_csv(f"{output_dir}/{outcome}_postop_comparison.csv", index=False)

print(f"\nCharacterization complete. Results saved to {output_dir}/")
