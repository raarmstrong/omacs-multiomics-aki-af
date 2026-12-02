# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/compare_multi_nightingale.py
#
# Best configuration for each outcome, timepoint and feature set (highest mean AUC with mean sensitivity
# >= 0.10), and combined vs clinical model by the corrected resampled t-test, BH-FDR across timepoints. Proteins + Nightingale models.
# Means are exact, from the per-fold files; ties broken on sensitivity, then average precision.
#
# Reads:  models_multi_nightingale/
# Writes: final_pipeline_comparison_stats_multiomics_ngh.csv
# Step:   compare_multi_nightingale (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
from omacs_data_loader import output_path, get_cv_strategy, exact_cv_summary
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

# --- Configuration ---
WORKING_DIR = output_path()  # results root ($OUTPUT_ROOT, default: current directory)
RESULTS_DIR = os.path.join(WORKING_DIR, "models_multi_nightingale")
SUMMARY_FILE = os.path.join(RESULTS_DIR, "summary_results_multiomics_ngh_all_k.csv")
RECALL_THRESHOLD = 0.10

# Nadeau and Bengio constants for 3-fold CV repeated 20 times
N_FOLDS = get_cv_strategy().get_n_splits()  # 60 (3 folds x 20 repeats); 3 in a dry run
N_TEST_OVER_N_TRAIN = 1 / 2 # In 3-fold CV, train is 2/3, test is 1/3. Ratio is 1/2.

def corrected_paired_t_test(diff_array):
    """
    Computes the Nadeau and Bengio corrected paired t-test for cross-validation.
    diff_array: numpy array of differences between model A and model B across folds.
    """
    mean_diff = np.mean(diff_array)
    var_diff = np.var(diff_array, ddof=1)
    
    # Corrected variance formula
    corrected_var = var_diff * ((1 / N_FOLDS) + N_TEST_OVER_N_TRAIN)
    
    if corrected_var == 0:
        return 0.0, 1.0 # If identical, p-value is 1.0
        
    t_stat = mean_diff / np.sqrt(corrected_var)
    
    # Two-tailed p-value
    p_val = stats.t.sf(np.abs(t_stat), df=N_FOLDS - 1) * 2
    return t_stat, p_val

def load_fold_data(pipeline, model_name, outcome, timepoint, k):
    """Reconstructs the filename and loads the fold data."""
    # Ensure k is treated as an integer for the filename reconstruction
    k_int = int(k) if pd.notnull(k) else "nan"
    filename = f"nested_cv_results_pipeline_{pipeline}_{model_name}_{outcome}_{timepoint}_{k_int}.csv"
    filepath = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(filepath):
        print(f"[WARNING] File not found: {filename}")
        return None
    return pd.read_csv(filepath)

# --- Phase 1: Constrained Model Selection ---

# 1. Load summary data
df_summary = exact_cv_summary(pd.read_csv(SUMMARY_FILE), RESULTS_DIR)  # exact means, not the 2 dp summary

# 2. Apply Recall Floor
df_viable = df_summary[df_summary['test_recall_mean'] >= RECALL_THRESHOLD].copy()

# 3. Find the best configuration (Max AUC) for each Outcome + Timepoint + Pipeline
# We sort by AUC descending, then drop duplicates to keep the top one
best_models = df_viable.sort_values(by=['test_roc_auc_mean', 'test_recall_mean', 'test_average_precision_mean'],
                                      ascending=False)\
                       .drop_duplicates(subset=['outcome', 'timepoint', 'pipeline'])

# --- Phase 2 & 3: Extraction, Calculation, and Statistical Testing ---

outcomes = df_summary['outcome'].unique()
timepoints = df_summary['timepoint'].unique()
pipelines = ['Clinical', 'Multi', 'Combined']

results_list = []

for outcome in outcomes:
    for timepoint in timepoints:
        
        row_data = {
            'Outcome': outcome,
            'Timepoint': timepoint
        }
        
        fold_dict = {}
        
        # Extract data for all three pipelines for this outcome/timepoint
        for pipe in pipelines:
            # Check if a viable model exists for this pipeline
            pipe_best = best_models[(best_models['outcome'] == outcome) & 
                                    (best_models['timepoint'] == timepoint) & 
                                    (best_models['pipeline'] == pipe)]
            
            if pipe_best.empty:
                # No model passed the recall threshold
                row_data[f'{pipe}_Model'] = "Failed Recall Filter"
                row_data[f'{pipe}_k'] = np.nan
                row_data[f'{pipe}_AUC'] = np.nan
                row_data[f'{pipe}_Recall'] = np.nan
                row_data[f'{pipe}_Specificity'] = np.nan
                fold_dict[pipe] = None
                continue
                
            pipe_best = pipe_best.iloc[0]
            model_name = pipe_best['model']
            # the multi-omic summaries call the k column 'k_val'
            k_val = pipe_best['k_val'] if 'k_val' in pipe_best else pipe_best['k']
            
            # Record summary stats
            row_data[f'{pipe}_Model'] = model_name
            row_data[f'{pipe}_k'] = k_val
            
            # FORMATTING: mean (std)
            auc_mean = pipe_best['test_roc_auc_mean']
            auc_std = pipe_best['test_roc_auc_std']
            row_data[f'{pipe}_AUC'] = f"{auc_mean:.3f} ({auc_std:.3f})"
            
            recall_mean = pipe_best['test_recall_mean']
            recall_std = pipe_best['test_recall_std']
            row_data[f'{pipe}_Recall'] = f"{recall_mean:.3f} ({recall_std:.3f})"
            
            # Load fold data to calculate specificity and run tests
            folds = load_fold_data(pipe, model_name, outcome, timepoint, k_val)
            
            if folds is not None:
                # Calculate Specificity array
                folds['derived_specificity'] = (2 * folds['test_balanced_accuracy']) - folds['test_recall']
                
                # Calculate Mean and SD for Specificity
                spec_mean = folds['derived_specificity'].mean()
                spec_std = folds['derived_specificity'].std()
                row_data[f'{pipe}_Specificity'] = f"{spec_mean:.3f} ({spec_std:.3f})"
                
                # Store AUC fold scores for statistical testing
                fold_dict[pipe] = folds['test_roc_auc'].values
            else:
                row_data[f'{pipe}_Specificity'] = np.nan
                fold_dict[pipe] = None

        # --- Run the Corrected Paired t-test (Clinical vs Combined) ---
        if fold_dict.get('Clinical') is not None and fold_dict.get('Combined') is not None:
            # Ensure arrays are the same length (60 folds)
            if len(fold_dict['Clinical']) == N_FOLDS and len(fold_dict['Combined']) == N_FOLDS:
                # diff = Combined - Clinical (Positive diff means Combined is better)
                diff = fold_dict['Combined'] - fold_dict['Clinical']
                t_stat, p_val = corrected_paired_t_test(diff)
                row_data['Raw_P_Value'] = p_val
            else:
                row_data['Raw_P_Value'] = np.nan
        else:
            row_data['Raw_P_Value'] = np.nan
            
        results_list.append(row_data)

# --- Phase 4: Outcome-Specific FDR Correction ---

final_df = pd.DataFrame(results_list)
final_df['FDR_P_Value'] = np.nan

# Group by outcome and apply Benjamini-Hochberg FDR
for outcome in final_df['Outcome'].unique():
    # Get mask for current outcome where p-values are not null
    mask = (final_df['Outcome'] == outcome) & (final_df['Raw_P_Value'].notnull())
    
    p_vals = final_df.loc[mask, 'Raw_P_Value']
    
    if not p_vals.empty:
        # Apply BH correction
        reject, pvals_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')
        final_df.loc[mask, 'FDR_P_Value'] = pvals_corrected

# Format p-values for clean output
final_df['Raw_P_Value'] = final_df['Raw_P_Value'].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "N/A")
final_df['FDR_P_Value'] = final_df['FDR_P_Value'].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "N/A")

col_order = [
    'Outcome', 'Timepoint',
    'Clinical_Model', 'Clinical_AUC', 'Clinical_Recall', 'Clinical_Specificity',
    'Multi_Model', 'Multi_k', 'Multi_AUC', 'Multi_Recall', 'Multi_Specificity',
    'Combined_Model', 'Combined_k', 'Combined_AUC', 'Combined_Recall', 'Combined_Specificity',
    'Raw_P_Value', 'FDR_P_Value'
]
final_df = final_df[[col for col in col_order if col in final_df.columns]]

# Save to CSV
output_path = os.path.join(WORKING_DIR, "final_pipeline_comparison_stats_multiomics_ngh.csv")
final_df.to_csv(output_path, index=False)

print(f"\nAnalysis complete. Results saved to {output_path}")
print(final_df[['Outcome', 'Timepoint', 'Clinical_AUC', 'Combined_AUC', 'Raw_P_Value', 'FDR_P_Value']].to_string(index=False))