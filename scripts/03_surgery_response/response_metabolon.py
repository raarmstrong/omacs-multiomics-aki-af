# --------------------------------------------------------------------------------------------------
# scripts/03_surgery_response/response_metabolon.py
#
# Metabolon metabolites: as response_prot.py (2 h timepoint), plus sub-pathway summaries; xenobiotics
# analysed as detected/not detected.
#
# Reads:  Metabolon data via omacs_data_loader (WORKINGDIR), WORKINGDIR/metabolon_features.tsv, OUTCOMES_FILE
# Writes: surgery_response_metabolon/
# Step:   response_metabolon (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel, ttest_ind, chi2_contingency, ttest_1samp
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
metab, outcomes, exclude_cols = load_data(omics_type="metab")

# Map friendly names if features.tsv exists
load_dotenv = __import__('dotenv').load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKINGDIR", ".")
features_tsv_path = os.path.join(WORKING_DIR, "metabolon_features.tsv")
name_map = {}
if os.path.exists(features_tsv_path):
    features_df = pd.read_csv(features_tsv_path, sep="\t")
    features_df['feature_id'] = features_df['feature_id'].astype(str)  # metabolite columns are matched as strings
    name_map = dict(zip(features_df['feature_id'], features_df['CHEMICAL_NAME']))

metab, final_metab_cols, to_bin_cols = preprocess_omics(metab, exclude_cols)

df = pd.merge(metab, outcomes, on="studyid", how="inner")
df, base_covar_cols = get_covariates(df)
df, outcome_cols = get_outcomes(df)

# Identify filtered columns
binary_metab_cols = [col for col in to_bin_cols if col in final_metab_cols]
cont_metab_cols = [col for col in final_metab_cols if col not in binary_metab_cols]

# Log2 transform continuous features so delta = log2 fold change
for col in cont_metab_cols:
    df[col] = np.log2(df[col].astype(float).replace(0, np.nan))

# Create delta
df = create_delta_timepoint(df, final_metab_cols, outcome_cols, base_covar_cols, post_op_timepoint='2hr')

# Convert outcomes
analysis_outcomes = ['af2', 'kidneyinj']
for outcome_col in analysis_outcomes:
    df[outcome_col] = df[outcome_col].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)

df_bl = df[df['SAMPLE_DESCRIPTION'] == 'bl']
df_2hr = df[df['SAMPLE_DESCRIPTION'] == '2hr']
df_delta = df[df['SAMPLE_DESCRIPTION'] == 'delta']

# --- SECTION 1: GLOBAL RESPONSE ---
print("\n--- Analyzing Global Response (Pre-Op vs 2hr) ---")
common_ids = list(set(df_bl['studyid']) & set(df_2hr['studyid']))
global_stats = []

for m in cont_metab_cols:
    pre_values = df_bl.set_index('studyid').loc[common_ids, m]
    post_values = df_2hr.set_index('studyid').loc[common_ids, m]
    
    if len(pre_values.dropna()) > 1 and len(post_values.dropna()) > 1:
        t_stat, p_val = ttest_rel(post_values, pre_values, nan_policy='omit')
        mean_diff = post_values.mean() - pre_values.mean()
        
        global_stats.append({
            'metabolite': str(m),
            'type': 'continuous',
            'p_value': p_val,
            'mean_delta': mean_diff,
            'direction': 'Increased' if mean_diff > 0 else 'Decreased'
        })

global_df = pd.DataFrame(global_stats)
global_df['p_adj'] = multipletests(global_df['p_value'].fillna(1), method='fdr_bh')[1]
global_df = global_df.sort_values('p_adj')

if name_map:
    global_df['CHEMICAL_NAME'] = global_df['metabolite'].map(name_map)

# --- SECTION 2: DIFFERENTIAL RESPONSE ---
def analyze_differential_response(outcome_name):
    print(f"\n--- Analyzing Differential Delta for {outcome_name} ---")
    results = []
    covars = cpb_test_covariates('delta')  # bypass covariates when OMACS_CPB_ADJUST=1, else none
    for m in cont_metab_cols:
        cases = df_delta[df_delta[outcome_name] == 1][m]
        controls = df_delta[df_delta[outcome_name] == 0][m]
        if len(cases.dropna()) > 1 and len(controls.dropna()) > 1:
            if covars:
                p = adjusted_group_p(df_delta, m, outcome_name, covars)
            else:
                _, p = ttest_ind(cases, controls, nan_policy='omit')
            results.append({
                'metabolite': str(m), 'type': 'continuous', 'p_raw': p, 
                'delta_case_mean': cases.mean(), 'delta_control_mean': controls.mean(),
                'diff_in_deltas': cases.mean() - controls.mean()
            })
    
    covars_2hr = cpb_test_covariates('2hr')
    for m in binary_metab_cols:
        if covars_2hr:
            p = adjusted_group_p(df_2hr, m, outcome_name, covars_2hr, binary=True)
        else:
            tab = pd.crosstab(df_2hr[outcome_name], df_2hr[m])
            p = chi2_contingency(tab)[1] if tab.shape == (2,2) else np.nan
        results.append({'metabolite': str(m), 'type': 'binary', 'p_raw': p})

    res_df = pd.DataFrame(results).dropna(subset=['p_raw'])
    res_df['p_adj'] = multipletests(res_df['p_raw'], method='fdr_bh')[1]
    if covars:
        res_df['adjusted_for'] = '+'.join(covars)
    return res_df.sort_values('p_raw')

# --- SUBPATHWAY ANALYSES ---
def analyze_subpathway_robust(delta_df, features_df, outcome_name):
    print(f"\n--- Consolidating Sub-Pathways for {outcome_name} ---")
    # Only melt the actual metabolite features, ignoring covariates/metadata
    metab_vars = [col for col in final_metab_cols if col in delta_df.columns]
    long_delta = delta_df.melt(id_vars=['studyid', outcome_name], 
                               value_vars=metab_vars,
                               var_name='feature_id', value_name='delta_val')
    long_delta['delta_val'] = pd.to_numeric(long_delta['delta_val'], errors='coerce')
    long_delta['feature_id'] = long_delta['feature_id'].astype(str)
    features_df['feature_id'] = features_df['feature_id'].astype(str)
    
    merged = pd.merge(long_delta, features_df[['feature_id', 'SUB_PATHWAY']], on='feature_id', how='left')
    merged['SUB_PATHWAY'] = merged['SUB_PATHWAY'].fillna('Unclassified / Unnamed')
    
    pathway_scores = merged.groupby(['studyid', outcome_name, 'SUB_PATHWAY'])['delta_val'].mean().reset_index()
    covars = cpb_test_covariates('delta')
    if covars:
        pathway_scores = pathway_scores.merge(delta_df[['studyid'] + covars].drop_duplicates('studyid'), on='studyid', how='left')
    
    path_results = []
    sub_paths = pathway_scores['SUB_PATHWAY'].unique()
    for path in sub_paths:
        path_data = pathway_scores[pathway_scores['SUB_PATHWAY'] == path]
        cases = path_data[path_data[outcome_name] == 1]['delta_val'].dropna()
        controls = path_data[path_data[outcome_name] == 0]['delta_val'].dropna()
        if len(cases) > 3 and len(controls) > 3:
            if covars:
                p = adjusted_group_p(path_data, 'delta_val', outcome_name, covars)
            else:
                t_stat, p = ttest_ind(cases, controls)
            path_results.append({
                'SUB_PATHWAY': path, 
                'n_metabolites': merged[merged['SUB_PATHWAY']==path]['feature_id'].nunique(),
                'n_cases': len(cases),
                'n_controls': len(controls),
                'p_raw': p,
                'mean_delta_case': cases.mean()
            })
            
    res_df = pd.DataFrame(path_results)
    if not res_df.empty:
        valid_mask = res_df['p_raw'].notnull()
        res_df.loc[valid_mask, 'p_adj'] = multipletests(res_df.loc[valid_mask, 'p_raw'], method='fdr_bh')[1]
    return res_df.sort_values('p_raw')

def analyze_global_subpathway(global_df, features_df):
    print("\n--- Analyzing Global Sub-Pathway Response to Surgery ---")
    global_df['metabolite'] = global_df['metabolite'].astype(str)
    features_df['feature_id'] = features_df['feature_id'].astype(str)
    
    merged = pd.merge(
        global_df, 
        features_df[['feature_id', 'SUB_PATHWAY', 'SUPER_PATHWAY']], 
        left_on='metabolite', 
        right_on='feature_id', 
        how='left'
    )
    merged['SUB_PATHWAY'] = merged['SUB_PATHWAY'].fillna('Unclassified')

    path_results = []
    for path, data in merged.groupby('SUB_PATHWAY'):
        deltas = data['mean_delta'].dropna()
        if len(deltas) >= 3:
            t_stat, p_val = ttest_1samp(deltas, 0)
            path_results.append({
                'SUB_PATHWAY': path,
                'SUPER_PATHWAY': data['SUPER_PATHWAY'].iloc[0],
                'n_metabolites': len(data),
                'mean_delta': deltas.mean(),
                'pct_individually_sig': (data['p_adj'] < 0.05).mean() * 100,
                'p_raw_pathway': p_val
            })

    path_df = pd.DataFrame(path_results)
    if not path_df.empty:
        path_df['p_adj_pathway'] = multipletests(path_df['p_raw_pathway'], method='fdr_bh')[1]
    return path_df.sort_values('p_raw_pathway')

# --- SECTION 3: VISUALIZATION ---
def plot_metab_grid(full_df, results_df, outcome_name, top_n=12):
    top_cont = results_df[results_df['type'] == 'continuous'].head(top_n)['metabolite'].tolist()
    plot_df = full_df[full_df['SAMPLE_DESCRIPTION'].isin(['bl', '2hr'])].copy()
    
    n_cols = 3
    n_rows = math.ceil(top_n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten()

    for i, m_id in enumerate(top_cont):
        sns.lineplot(
            data=plot_df, x='SAMPLE_DESCRIPTION', y=m_id, hue=outcome_name, 
            ax=axes[i], marker='o', ci=95, err_style="bars", 
            palette={1: 'firebrick', 0: 'steelblue'}, legend=(i == 0)
        )
        display_name = name_map.get(m_id, m_id)
        p_adj = results_df.loc[results_df['metabolite'] == m_id, 'p_adj'].values[0]
        axes[i].set_title(f"{display_name[:30]}\n(FDR p = {p_adj:.4f})")
    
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
    
    stats_cols = cont_metab_cols + clin_cols
    tp_stats = []
    covars = cpb_test_covariates(timepoint_label)
    
    for col in stats_cols:
        if col in df_tp.columns:
            cases = df_tp[df_tp[outcome_name] == 1][col]
            controls = df_tp[df_tp[outcome_name] == 0][col]
            if len(cases.dropna()) > 1 and len(controls.dropna()) > 1:
                if covars:
                    p = adjusted_group_p(df_tp, col, outcome_name, covars)
                else:
                    _, p = ttest_ind(cases, controls, nan_policy='omit')
                tp_stats.append({
                    'metabolite': col, 'type': 'continuous/clinical', 
                    'mean_cases': cases.mean(), 'mean_controls': controls.mean(),
                    'difference': cases.mean() - controls.mean(), 'p_raw': p
                })
                
    for m in binary_metab_cols:
        if m in df_tp.columns:
            if covars:
                p = adjusted_group_p(df_tp, m, outcome_name, covars, binary=True)
            else:
                tab = pd.crosstab(df_tp[outcome_name], df_tp[m])
                p = chi2_contingency(tab)[1] if tab.shape == (2,2) else np.nan
            if not np.isnan(p):
                tp_stats.append({'metabolite': str(m), 'type': 'binary', 'p_raw': p})
            
    res_df = pd.DataFrame(tp_stats).dropna(subset=['p_raw'])
    res_df['p_adj'] = multipletests(res_df['p_raw'], method='fdr_bh')[1]
    if covars:
        res_df['adjusted_for'] = '+'.join(covars)
    return res_df.sort_values('p_raw')

# --- EXECUTION ---
output_dir = output_path("surgery_response_metabolon")
os.makedirs(output_dir, exist_ok=True)

global_df.to_csv(f"{output_dir}/global_surgery_response.csv", index=False)

if 'features_df' in locals():
    # Export READABLE global response
    global_readable = pd.merge(global_df, features_df[['feature_id', 'SUPER_PATHWAY', 'SUB_PATHWAY']], 
                               left_on='metabolite', right_on='feature_id', how='left')
    global_readable = global_readable[['CHEMICAL_NAME', 'SUPER_PATHWAY', 'SUB_PATHWAY', 'mean_delta', 'direction', 'p_adj']].sort_values('p_adj')
    global_readable.to_csv(f"{output_dir}/global_surgery_response_READABLE.csv", index=False)
    
    # Analyze global pathways
    global_pathways = analyze_global_subpathway(global_df, features_df)
    global_pathways.to_csv(f"{output_dir}/global_pathway_response_to_surgery.csv", index=False)

for outcome in analysis_outcomes:
    diff_df = analyze_differential_response(outcome)
    
    if name_map:
        diff_df['CHEMICAL_NAME'] = diff_df['metabolite'].map(name_map)
    diff_df.to_csv(f"{output_dir}/{outcome}_differential_delta.csv", index=False)
    
    if 'features_df' in locals():
        # Export READABLE diff delta
        diff_readable = pd.merge(diff_df, features_df[['feature_id', 'SUPER_PATHWAY', 'SUB_PATHWAY']], 
                                 left_on='metabolite', right_on='feature_id', how='left')
        diff_readable.to_csv(f"{output_dir}/{outcome}_diff_delta_READABLE.csv", index=False)
        
        # Analyze outcome pathways
        outcome_pathways = analyze_subpathway_robust(df_delta, features_df, outcome)
        outcome_pathways.to_csv(f"{output_dir}/{outcome}_subpathway_results.csv", index=False)
    
    plot_metab_grid(df, diff_df, outcome, top_n=12)
    
    bl_df = compare_at_timepoint(df, 'bl', outcome)
    postop_df = compare_at_timepoint(df, '2hr', outcome)
    
    if name_map:
        bl_df['CHEMICAL_NAME'] = bl_df['metabolite'].map(name_map)
        postop_df['CHEMICAL_NAME'] = postop_df['metabolite'].map(name_map)
        
    bl_df.to_csv(f"{output_dir}/{outcome}_baseline_comparison.csv", index=False)
    postop_df.to_csv(f"{output_dir}/{outcome}_postop_comparison.csv", index=False)

print(f"\nMetabolomics characterization complete. Results saved to {output_dir}/")
