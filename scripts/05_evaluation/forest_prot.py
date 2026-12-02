# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/forest_prot.py
#
# Dot plot of AUC, sensitivity and specificity of the best clinical, omic-only and combined proteomic models.
#
# Reads:  final_pipeline_comparison_stats_prot.csv
# Writes: dotplot_comparison_metrics_<outcome>_prot.png
# Step:   forest_prot (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
from omacs_data_loader import output_path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# --- Configuration ---
WORKING_DIR = output_path()  # results root ($OUTPUT_ROOT, default: current directory)
RESULTS_DIR = os.path.join(WORKING_DIR, "models_prot") 
STATS_FILE = os.path.join(WORKING_DIR, "final_pipeline_comparison_stats_prot.csv") 
OMIC_NAME = 'Prot' 

def parse_mean_sd(val):
    """Mean and SD from a "mean (SD)" string; NaN, NaN if missing or failed."""
    original_val = str(val) # Keep original for printing
    
    if pd.isna(val) or "Failed" in original_val or "nan" in original_val.lower():
        return np.nan, np.nan
    
    # Extract all decimal numbers or integers
    matches = re.findall(r"[-+]?\d*\.\d+|\d+", original_val)
    
    try:
        if len(matches) >= 2:
            mean = float(matches[0])
            std = float(matches[1])
            print(f"  [SUCCESS] Read '{original_val}' -> Mean: {mean}, SD: {std}")
            return mean, std
        elif len(matches) == 1:
            mean = float(matches[0])
            print(f"  [WARNING] Only found ONE number in '{original_val}' -> Mean: {mean}, SD: 0.0")
            return mean, 0.0
        else:
            print(f"  [ERROR] Found ZERO numbers in '{original_val}'")
            return np.nan, np.nan
    except Exception as e:
        print(f"  [CRASH] Failed to parse '{original_val}': {e}")
        return np.nan, np.nan

def generate_dot_plots():
    if not os.path.exists(STATS_FILE):
        print(f"[FATAL ERROR] Could not find {STATS_FILE}")
        return

    df = pd.read_csv(STATS_FILE)
    print("--- Starting Data Extraction ---")

    # dict to recode timepoints
    timepoint_recode = {
        'bl': 'Preoperative',
        '2hr': '2 Hours',
        '24hr': 'Postoperative',
        'delta': 'Delta'
    }

    records = []
    for _, row in df.iterrows():
        outcome = row['Outcome']
        tp = row['Timepoint']
        for pipe in ['Clinical', OMIC_NAME, 'Combined']:
            for metric in ['AUC', 'Recall', 'Specificity']:
                col_name = f"{pipe}_{metric}"
                if col_name in df.columns:
                    mean, std = parse_mean_sd(row[col_name])
                    
                    records.append({
                        'Outcome': outcome,
                        'Timepoint': tp,
                        'Pipeline': pipe,
                        'Metric': metric,
                        'Mean': mean,
                        'SD': std
                    })
                    
    plot_df = pd.DataFrame(records)
    print("--- Data Extraction Complete ---\n")
    
    # --- Check Extracted Data ---
    print("--- Verifying Standard Deviations in Dataframe ---")
    sd_zeros = plot_df[plot_df['SD'] == 0.0]
    sd_nans = plot_df[plot_df['SD'].isna()]
    
    print(f"Total valid data points: {len(plot_df.dropna(subset=['Mean']))}")
    print(f"Points with SD = 0.0: {len(sd_zeros)}")
    print(f"Points with SD = NaN: {len(sd_nans)}")
    
    if len(sd_zeros) > 0:
         print("\n[WARNING] Some points have SD = 0.0, so their error bars will not show.")
         print("Sample of 0.0 SD points:")
         print(sd_zeros.head())

    # --- Plotting Setup ---
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        plt.style.use('seaborn-whitegrid')
    
    styles = {
        'Clinical': {'color': '#7f7f7f', 'marker': 's', 'size': 9, 'label': 'Clinical'},
        OMIC_NAME:  {'color': '#1f77b4', 'marker': 'o', 'size': 9, 'label': OMIC_NAME},
        'Combined': {'color': '#2ca02c', 'marker': 'D', 'size': 9, 'label': 'Combined'}
    }
    
    outcomes = plot_df['Outcome'].unique()
    raw_tps = plot_df['Timepoint'].unique()
    timepoints = [tp for tp in ['bl', '2hr', '24hr', 'delta'] if tp in raw_tps] 
    
    metrics = ['Specificity', 'Recall', 'AUC'] 
    pipelines = ['Clinical', OMIC_NAME, 'Combined'] 
    
    y_positions = {}
    y_ticks = []
    y_tick_labels = []
    
    current_y = 0
    for metric in metrics:
        group_center = current_y + 1 
        y_ticks.append(group_center)
        y_tick_labels.append(metric)
        
        for pipe in pipelines:
            y_positions[(metric, pipe)] = current_y
            current_y += 1
        current_y += 1.5 

    # --- Generate Plots ---
    for outcome in outcomes:
        out_df = plot_df[plot_df['Outcome'] == outcome]
        
        fig, axes = plt.subplots(1, len(timepoints), figsize=(12, 6), sharey=True)
        #fig.suptitle(f"Model Performance Comparison - Outcome: {outcome.upper()}", fontsize=16, fontweight='bold', y=1.02)
        
        if len(timepoints) == 1:
            axes = [axes]
            
        for i, tp in enumerate(timepoints):
            ax = axes[i]
            tp_df = out_df[out_df['Timepoint'] == tp]
            
            if tp_df.dropna(subset=['Mean']).empty:
                ax.set_title(f"{timepoint_recode.get(tp, tp.upper())} (No Viable Models)", fontsize=12)
                continue
                
            # Plot the points and horizontal error lines
            for metric in metrics:
                for pipe in pipelines:
                    row = tp_df[(tp_df['Metric'] == metric) & (tp_df['Pipeline'] == pipe)]
                    if not row.empty and pd.notnull(row['Mean'].values[0]):
                        mean = row['Mean'].values[0]
                        std = row['SD'].values[0]
                        y_pos = y_positions[(metric, pipe)]
                        style = styles[pipe]
                        
                        # horizontal error bar
                        ax.errorbar(
                            x=mean, y=y_pos, xerr=std, 
                            fmt='none', ecolor=style['color'], 
                            capsize=4, elinewidth=2, capthick=2, zorder=2
                        )
                        
                        # marker on top
                        ax.plot(
                            mean, y_pos, 
                            marker=style['marker'], color=style['color'], 
                            markersize=style['size'], linestyle='None', 
                            markeredgecolor='white', markeredgewidth=1, zorder=3
                        )
                        
            # Subplot formatting
            ax.set_title(f"{timepoint_recode.get(tp, tp.upper())}", fontsize=13)
            ax.set_xlim(-0.05, 1.05)
            ax.set_xlabel("Score (Mean ± SD)", fontsize=12)
            
            for center in y_ticks:
                ax.axhspan(center - 1.5, center + 1.5, color='gray', alpha=0.05, zorder=1)

            ax.set_yticks(y_ticks)
            ax.set_yticklabels(y_tick_labels, fontsize=12, fontweight='bold')
            ax.grid(True, axis='x', linestyle='--', alpha=0.7, zorder=0)
            ax.grid(False, axis='y')
            
        handles = [plt.Line2D([0], [0], color=s['color'], marker=s['marker'], linestyle='None', 
                              markersize=s['size'], label=s['label']) for s in styles.values()]
        #fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=12)

        plt.tight_layout()
        
        output_filename = os.path.join(WORKING_DIR, f"dotplot_comparison_metrics_{outcome}_prot.png")
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved horizontal point plot: {output_filename}")

if __name__ == "__main__":
    generate_dot_plots()