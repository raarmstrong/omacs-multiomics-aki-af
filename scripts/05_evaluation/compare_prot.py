# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/compare_prot.py
#
# Best configuration for each outcome, timepoint and feature set (highest mean AUC with mean sensitivity
# >= 0.10), and combined vs clinical model by the corrected resampled t-test, BH-FDR across timepoints. Proteomic models.
# Means are exact, from the per-fold files. Warns if the picks differ from HEADLINE_MODELS (omacs_data_loader.py).
#
# Reads:  models_prot/
# Writes: final_pipeline_comparison_stats_prot.csv
# Step:   compare_prot (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
from omacs_data_loader import output_path, get_cv_strategy, exact_cv_summary, HEADLINE_MODELS
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

# --- Configuration ---
WORKING_DIR = output_path()  # results root ($OUTPUT_ROOT, default: current directory)
RESULTS_DIR = os.path.join(WORKING_DIR, "models_prot") 
SUMMARY_FILE = os.path.join(RESULTS_DIR, "summary_results_prot_all_k.csv") 
RECALL_THRESHOLD = 0.10

# Nadeau and Bengio constants
N_FOLDS = get_cv_strategy().get_n_splits()  # 60 (3 folds x 20 repeats); 3 in a dry run
N_TEST_OVER_N_TRAIN = 1 / 2 

def corrected_paired_t_test(diff_array):
    mean_diff = np.mean(diff_array)
    var_diff = np.var(diff_array, ddof=1)
    corrected_var = var_diff * ((1 / N_FOLDS) + N_TEST_OVER_N_TRAIN)
    if corrected_var == 0: return 0.0, 1.0 
    t_stat = mean_diff / np.sqrt(corrected_var)
    p_val = stats.t.sf(np.abs(t_stat), df=N_FOLDS - 1) * 2
    return t_stat, p_val

def load_fold_data(pipeline, model_name, outcome, timepoint, k):
    filename = f"nested_cv_results_pipeline_{pipeline}_{model_name}_{outcome}_{timepoint}_{int(k)}.csv"
    filepath = os.path.join(RESULTS_DIR, filename)
    return pd.read_csv(filepath) if os.path.exists(filepath) else None

# --- Execution ---
if not os.path.exists(SUMMARY_FILE):
    print(f"Summary file not found: {SUMMARY_FILE}")
else:
    df_summary = exact_cv_summary(pd.read_csv(SUMMARY_FILE), RESULTS_DIR)  # exact means, not the 2 dp summary
    df_viable = df_summary[df_summary['test_recall_mean'] >= RECALL_THRESHOLD].copy()
    best_models = df_viable.sort_values(by=['test_roc_auc_mean', 
                            'test_recall_mean', 
                            'test_average_precision_mean'], 
                            ascending=False)\
                           .drop_duplicates(subset=['outcome', 'timepoint', 'pipeline'])

    results_list = []
    for outcome in df_summary['outcome'].unique():
        for timepoint in df_summary['timepoint'].unique():
            row = {'Outcome': outcome, 'Timepoint': timepoint}
            folds_dict = {}
            
            for pipe in ['Clinical', 'Prot', 'Combined']:
                best = best_models[(best_models['outcome'] == outcome) & 
                                   (best_models['timepoint'] == timepoint) & 
                                   (best_models['pipeline'] == pipe)]
                
                if best.empty:
                    for m in ['Model', 'k', 'AUC', 'Recall', 'Specificity']: row[f'{pipe}_{m}'] = np.nan
                    continue
                    
                best = best.iloc[0]
                row[f'{pipe}_Model'] = best['model']
                row[f'{pipe}_k'] = best['k']
                row[f'{pipe}_AUC'] = f"{best['test_roc_auc_mean']:.3f} ({best['test_roc_auc_std']:.3f})"
                row[f'{pipe}_Recall'] = f"{best['test_recall_mean']:.3f} ({best['test_recall_std']:.3f})"
                
                folds = load_fold_data(pipe, best['model'], outcome, timepoint, best['k'])
                if folds is not None:
                    spec = (2 * folds['test_balanced_accuracy']) - folds['test_recall']
                    row[f'{pipe}_Specificity'] = f"{spec.mean():.3f} ({spec.std():.3f})"
                    folds_dict[pipe] = folds['test_roc_auc'].values

            if 'Clinical' in folds_dict and 'Combined' in folds_dict:
                _, p = corrected_paired_t_test(folds_dict['Combined'] - folds_dict['Clinical'])
                row['Raw_P_Value'] = p
            else:
                row['Raw_P_Value'] = np.nan
            results_list.append(row)

    final_df = pd.DataFrame(results_list)
    # FDR Correction per outcome
    for outcome in final_df['Outcome'].unique():
        mask = (final_df['Outcome'] == outcome) & final_df['Raw_P_Value'].notnull()
        if mask.any():
            final_df.loc[mask, 'FDR_P_Value'] = multipletests(final_df.loc[mask, 'Raw_P_Value'], method='fdr_bh')[1]

    output_path = os.path.join(WORKING_DIR, "final_pipeline_comparison_stats_prot.csv")
    final_df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    # The post hoc analyses use HEADLINE_MODELS (omacs_data_loader.py); say if this table now picks other settings
    for outcome, headlines in HEADLINE_MODELS.items():
        for h in headlines:
            row = final_df[(final_df['Outcome'] == outcome) & (final_df['Timepoint'] == h['timepoint'])]
            if row.empty:
                continue
            row = row.iloc[0]
            table = (row['Combined_Model'], row['Combined_k'], row['Clinical_Model'])
            if (table[0], int(table[1]) if pd.notnull(table[1]) else None, table[2]) != (h['model'], h['k'], h['clinical_model']):
                print(f"[WARNING] {outcome} {h['timepoint']}: the table picks Combined {table[0]} k={table[1]} and "
                      f"Clinical {table[2]}; HEADLINE_MODELS has Combined {h['model']} k={h['k']} and Clinical {h['clinical_model']}")
