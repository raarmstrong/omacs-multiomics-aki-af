# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/decision_curves.py
#
# Decision curve analysis for AKI: each headline combined proteomic model (HEADLINE_MODELS in omacs_data_loader.py)
# against the best clinical model at its timepoint.
#
# Reads:  models_prot/ (dca_data_*)
# Writes: dca_plot_combined_<timepoint>_adj.png, dca_net_benefit_kidneyinj.csv (net benefit by threshold)
# Step:   decision_curves (run_all.py)
# --------------------------------------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from omacs_data_loader import output_path, target_prevalence, prot_file, HEADLINE_MODELS

def calculate_adjusted_net_benefit(y_true, y_prob, thresholds, target_prevalence):
    net_benefit = []
    for pt in thresholds:
        if pt == 1.0:
            net_benefit.append(0.0)
            continue
        tp = np.sum((y_prob >= pt) & (y_true == 1))
        fp = np.sum((y_prob >= pt) & (y_true == 0))
        fn = np.sum((y_prob < pt) & (y_true == 1))
        tn = np.sum((y_prob < pt) & (y_true == 0))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        nb = (sens * target_prevalence) - (fpr * (1 - target_prevalence) * (pt / (1 - pt)))
        net_benefit.append(nb)
    return np.array(net_benefit)

def recalibrate_probabilities(y_prob, rho_train, rho_target):
    """
    Recalibrates probabilities from a training prevalence to a target prevalence
    using the odds-ratio adjustment method.
    """
    # Prevent division by zero or log of zero
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    
    adj_factor = (rho_target / rho_train) / ((1 - rho_target) / (1 - rho_train))
    y_prob_adj = (y_prob * adj_factor) / (y_prob * adj_factor + (1 - y_prob))
    return y_prob_adj

results_dir = output_path("models_prot")
target_rho = target_prevalence("kidneyinj")  # OMACS population prevalence for AKI
train_rho = 0.50  # Training prevalence (balanced class weights / sampling)
thresholds = np.linspace(0, 1, 100)
working_dir = output_path()

outcome = "kidneyinj"
table_rows = []
for h in HEADLINE_MODELS[outcome]:  # the headline Combined model at each timepoint vs the best clinical model
    timepoint = h['timepoint']
    delta_file = prot_file("dca_data", "Combined", h['model'], outcome, timepoint, h['k'])
    clin_file = prot_file("dca_data", "Clinical", h['clinical_model'], outcome, timepoint, 5)

    if os.path.exists(delta_file) and os.path.exists(clin_file):
        df_delta = pd.read_csv(delta_file)
        df_clin = pd.read_csv(clin_file)

        # Probabilities in the DCA files are already recalibrated to target_rho by models_prot.py
        prob_delta_cal = df_delta['y_prob']
        prob_clin_cal = df_clin['y_prob']

        nb_delta = calculate_adjusted_net_benefit(df_delta['y_true'], prob_delta_cal, thresholds, target_rho)
        nb_clin = calculate_adjusted_net_benefit(df_clin['y_true'], prob_clin_cal, thresholds, target_rho)
        nb_all = target_rho - (1 - target_rho) * (thresholds / (1 - thresholds))
        nb_none = np.zeros(len(thresholds))

        report = np.round(np.arange(0.05, 0.61, 0.05), 2)
        for name, y_true, prob in [(f"Combined {h['model']} k={h['k']}", df_delta['y_true'], prob_delta_cal),
                                   (f"Clinical {h['clinical_model']}", df_clin['y_true'], prob_clin_cal)]:
            nb = calculate_adjusted_net_benefit(y_true, prob, report, target_rho)
            table_rows.append(dict({'timepoint': timepoint, 'model': name}, **{f"{pt:.2f}": v for pt, v in zip(report, nb)}))
        table_rows.append(dict({'timepoint': timepoint, 'model': 'Treat all'},
                               **{f"{pt:.2f}": target_rho - (1 - target_rho) * pt / (1 - pt) for pt in report}))

        plt.figure(figsize=(8, 6))
        plt.plot(thresholds, nb_delta, color='green', lw=2, label=f'Combined {timepoint}')
        plt.plot(thresholds, nb_clin, color='blue', lw=2, linestyle='--', label='Clinical')
        plt.plot(thresholds, nb_all, color='gray', lw=1, linestyle=':', label='Treat All')
        plt.plot(thresholds, nb_none, color='black', lw=1, label='Treat None')

        plt.xlim(0, 0.8)
        plt.ylim((-0.2, target_rho + 0.05))
        plt.xlabel('Threshold Probability')
        plt.ylabel('Net Benefit')
        #plt.title(f'DCA for AKI - {timepoint}')
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(working_dir, f"dca_plot_combined_{timepoint}_adj.png"), dpi=300)
        plt.close()

        print(f"DCA plot saved for {timepoint} to {working_dir} filename dca_plot_combined_{timepoint}_adj.png")
    else:
        print(f"Skipping DCA for {timepoint}: Files not found.")

if table_rows:
    table_path = os.path.join(working_dir, f"dca_net_benefit_{outcome}.csv")
    pd.DataFrame(table_rows).to_csv(table_path, index=False)
    print(f"Net benefit by threshold saved to {table_path}")
