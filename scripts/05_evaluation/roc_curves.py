# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/roc_curves.py
#
# ROC curves for each headline model (HEADLINE_MODELS in omacs_data_loader.py): risk score, best clinical model
# and combined proteomic model at that timepoint, for AKI (CCS) and AF (POAF).
#
# Reads:  models_prot/ (dca_data_*), risk score fold files from benchmark_risk_scores.py
# Writes: roc_comparison_<outcome>_<timepoint>.png
# Step:   roc_curves (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
from omacs_data_loader import output_path, prot_file, HEADLINE_MODELS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import shap

# --- Configuration ---
WORKING_DIR = output_path()  # results root ($OUTPUT_ROOT, default: current directory)
RESULTS_DIR = os.path.join(WORKING_DIR, "models_prot")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "calibration")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_roc_curves(outcome, baseline, timepoint, k, model_name, clinical_model):
    """ROC curves of the risk score, clinical and combined models for one headline model."""
    print(f"Generating ROC curves for {outcome} at {timepoint}...")
    
    # out-of-fold predictions written by models_prot.py
    combined_file = prot_file("dca_data", "Combined", model_name, outcome, timepoint, k)
    clinical_file = prot_file("dca_data", "Clinical", clinical_model, outcome, timepoint, 5)  # Clinical runs at k=5 only
    
    plt.figure(figsize=(8, 8))
    
    # 1. Plot Combined Model
    if os.path.exists(combined_file):
        df = pd.read_csv(combined_file)
        fpr, tpr, _ = roc_curve(df['y_true'], df['y_prob'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='firebrick', lw=2, label=f'Combined Model (AUC = {roc_auc:.2f})')
        
    # 2. Plot Clinical Model
    if os.path.exists(clinical_file):
        df = pd.read_csv(clinical_file)
        fpr, tpr, _ = roc_curve(df['y_true'], df['y_prob'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='steelblue', lw=2, linestyle='dashdot', label=f'Clinical Model (AUC = {roc_auc:.2f})')
        
    # 3. Plot Benchmark (Cleveland Score for AKI, POAF score for AF)
    baseline_file = os.path.join(RESULTS_DIR, f"{baseline}_{timepoint}_cv_stable_results.csv")  # benchmark_risk_scores.py
    if os.path.exists(baseline_file):
        df = pd.read_csv(baseline_file)
        # columns: studyid, y_true, <score>_avg_score
        fpr, tpr, _ = roc_curve(df['y_true'], df[f'{baseline}_avg_score'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='green', lw=2, linestyle='--', label=f'{baseline} Score (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    #plt.title(f'ROC Curve: {outcome} ({timepoint})')
    #plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(WORKING_DIR, f"roc_comparison_{outcome}_{timepoint}.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Headline models, as in the benchmark t-tests in benchmark_risk_scores.py: AKI (CCS) and AF (POAF score)
    for outcome, baseline in [("kidneyinj", "cleveland"), ("af2", "poaf")]:
        for h in HEADLINE_MODELS[outcome]:
            plot_roc_curves(outcome, baseline, h["timepoint"], h["k"], h["model"], h["clinical_model"])
    
    print(f"Paper-ready plots generated in {OUTPUT_DIR}")
