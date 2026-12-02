#!/usr/bin/env python3
# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/calibration.py
#
# Out-of-fold calibration of the headline combined proteomic models (--headline; HEADLINE_MODELS in
# omacs_data_loader.py) and their clinical comparators: intercept, slope, Brier score, ECE.
#
# Reads:  models_prot/ (dca_data_*)
# Writes: models_prot/calibration/
# Step:   calibration (run_all.py)
# --------------------------------------------------------------------------------------------------

"""
calibration.py

Calibration of the out-of-fold predictions of the OMACS prediction models (TRIPOD-AI).

Features:
- Calibration Intercept (Calibration-in-the-large; ideal = 0.0)
- Calibration Slope (Spread; ideal = 1.0)
- Brier Score & Expected Calibration Error (ECE)
- AUROC / C-statistic
- Binomial proportion confidence intervals (Wilson score interval)
- Multi-model comparison plots (e.g., Combined vs Clinical vs Baseline)
- Single-model detailed plots with marginal risk distributions (histogram/rug)
- Automatic batch processing and summary table generation (CSV)

Usage:
    python calibration.py --help
    python calibration.py --results_dir models_prot --outcome kidneyinj_2plus
"""

import os
from omacs_data_loader import output_path, target_prevalence, HEADLINE_MODELS
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression


def recalibrate_probabilities(y_prob, rho_train=0.5, rho_target=0.25):
    """
    Recalibrates probabilities from a training prevalence to a target prevalence
    using the odds-ratio adjustment (Bayesian prior correction) method.
    """
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    adj_factor = (rho_target / rho_train) / ((1.0 - rho_target) / (1.0 - rho_train))
    y_prob_adj = (y_prob * adj_factor) / (y_prob * adj_factor + (1.0 - y_prob))
    return y_prob_adj


def invert_recalibration(y_prob_cal, rho_train=0.5, rho_target=0.20):
    """
    Mathematically inverts the Bayesian prior odds recalibration to recover
    the exact raw/uncalibrated probabilities:
        Odds_raw = Odds_cal / adj_factor
        p_raw = Odds_raw / (1 + Odds_raw)
    """
    y_prob_cal = np.clip(y_prob_cal, 1e-6, 1.0 - 1e-6)
    adj_factor = (rho_target / rho_train) / ((1.0 - rho_target) / (1.0 - rho_train))
    odds_cal = y_prob_cal / (1.0 - y_prob_cal)
    odds_raw = odds_cal / adj_factor
    p_raw = odds_raw / (1.0 + odds_raw)
    return p_raw


def wilson_score_interval(k, n, confidence=0.95):
    """
    Computes the Wilson score interval for binomial proportions.
    Returns: (ci_lower, ci_upper)
    """
    if n == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% confidence level
    p_hat = k / n
    denominator = 1.0 + (z ** 2) / n
    centre_adjusted_probability = (p_hat + (z ** 2) / (2 * n)) / denominator
    adjusted_std_error = (
        z * np.sqrt((p_hat * (1 - p_hat) + (z ** 2) / (4 * n)) / n)
    ) / denominator
    ci_lower = max(0.0, centre_adjusted_probability - adjusted_std_error)
    ci_upper = min(1.0, centre_adjusted_probability + adjusted_std_error)
    return ci_lower, ci_upper


def calculate_calibration_metrics(y_true, y_prob, n_bins=10):
    """
    Calibration metrics (TRIPOD-AI):
    1. Calibration Intercept (Calibration-in-the-large): alpha with slope fixed to 1.0
    2. Calibration Slope: beta from logit(P(Y=1)) = alpha + beta * logit(y_prob)
    3. Brier Score
    4. Expected Calibration Error (ECE)
    5. AUROC (Discrimination)
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    logit_prob = np.log(y_prob / (1.0 - y_prob))

    # 1. Calibration Slope & intercept from logistic regression
    # logit(P(Y=1)) = a + b * logit(p)
    try:
        lr = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
        lr.fit(logit_prob.reshape(-1, 1), y_true)
        slope = float(lr.coef_[0][0])
    except Exception:
        # Fallback if scikit-learn version requires C parameter
        lr = LogisticRegression(penalty='l2', C=1e6, solver='lbfgs', max_iter=1000)
        lr.fit(logit_prob.reshape(-1, 1), y_true)
        slope = float(lr.coef_[0][0])

    # 2. Calibration-in-the-large (Intercept with slope fixed to 1.0):
    # Solves sum_i [ y_i - sigmoid(alpha + logit_prob_i) ] = 0
    def intercept_loss(alpha):
        p_adj = 1.0 / (1.0 + np.exp(-(alpha + logit_prob)))
        return np.sum(y_true - p_adj)

    try:
        res = optimize.root_scalar(intercept_loss, bracket=[-10.0, 10.0], method='brentq')
        intercept = float(res.root) if res.converged else np.nan
    except Exception:
        obs_prev = np.clip(np.mean(y_true), 1e-6, 1 - 1e-6)
        pred_prev = np.clip(np.mean(y_prob), 1e-6, 1 - 1e-6)
        intercept = float(np.log(obs_prev / (1 - obs_prev)) - np.log(pred_prev / (1 - pred_prev)))

    # 3. Brier Score
    brier = float(brier_score_loss(y_true, y_prob))

    # 4. Discrimination (AUROC)
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = np.nan

    # 5. Expected Calibration Error (ECE, quantile-binned)
    quantiles = np.linspace(0, 1, n_bins + 1)
    bins = np.quantile(y_prob, quantiles)
    bins[0] = 0.0
    bins[-1] = 1.0
    bin_ids = np.digitize(y_prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_k = np.sum(mask)
        if n_k > 0:
            observed_freq = np.mean(y_true[mask])
            predicted_conf = np.mean(y_prob[mask])
            ece += (n_k / len(y_true)) * np.abs(observed_freq - predicted_conf)

    return {
        'slope': slope,
        'intercept': intercept,
        'brier': brier,
        'ece': ece,
        'auroc': auroc,
        'n_samples': len(y_true),
        'n_events': int(np.sum(y_true)),
        'event_rate': float(np.mean(y_true))
    }


def plot_single_calibration(df, label="Model", output_path=None, n_bins=10):
    """
    Two-panel TRIPOD calibration figure:
    Top: Calibration curve with 95% CIs and summary metrics box.
    Bottom: Distribution of predicted risks stratified by outcome (Cases vs Controls).
    """
    y_true = df['y_true'].values
    y_prob = df['y_prob'].values
    metrics = calculate_calibration_metrics(y_true, y_prob, n_bins=n_bins)

    # Binning for calibration points + Wilson 95% CIs
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(y_prob, quantiles)
    bin_edges[0] = 0.0
    bin_edges[-1] = 1.0

    bin_ids = np.digitize(y_prob, bin_edges) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    mean_pred = []
    obs_rate = []
    ci_lowers = []
    ci_uppers = []

    for b in range(n_bins):
        mask = bin_ids == b
        k = np.sum(y_true[mask])
        n = np.sum(mask)
        if n > 0:
            p_obs = k / n
            p_mean = np.mean(y_prob[mask])
            ci_l, ci_u = wilson_score_interval(k, n)
            mean_pred.append(p_mean)
            obs_rate.append(p_obs)
            ci_lowers.append(p_obs - ci_l)
            ci_uppers.append(ci_u - p_obs)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 8),
        gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.12},
        sharex=True
    )

    # Top: Calibration Plot
    ax1.plot([0, 1], [0, 1], linestyle='--', color='gray', lw=1.5, label='Ideal Calibration (Slope=1, Int=0)')
    ax1.errorbar(
        mean_pred, obs_rate, yerr=[ci_lowers, ci_uppers],
        fmt='s-', color='#8B0000', ecolor='#8B0000', elinewidth=1.2,
        capsize=3, markersize=5, lw=1.8, label=f"{label}"
    )

    ax1.set_ylabel('Observed Proportion', fontsize=10)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle=':', alpha=0.5)
    #ax1.get_legend().remove()
    #ax1.legend(loc='lower right', frameon=True, fontsize=10)
    #ax1.set_title(f"TRIPOD-AI Calibration: {label}", fontsize=13, fontweight='bold')

    # Bottom: Distribution Histogram
    ax2.hist(y_prob[y_true == 0], bins=25, range=(0, 1), alpha=0.55, color='steelblue', label='Controls (Y=0)', density=True)
    ax2.hist(y_prob[y_true == 1], bins=25, range=(0, 1), alpha=0.55, color='darkorange', label='Cases (Y=1)', density=True)
    ax2.set_xlabel('Predicted Probability', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)
    #ax2.get_legend().remove()
    #ax2.legend(loc='upper right', fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle=':', alpha=0.5)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[Saved] Single calibration plot: {output_path}")
    plt.close()

    return metrics


def plot_comparison_calibration(model_dfs, output_path=None, title="Model Calibration Comparison", n_bins=10):
    """
    Overlays multiple models on a single calibration plot (e.g., Combined vs Clinical vs Baseline),
    mirroring the style of the ROC comparison plots in roc_curves.py.
    """
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', lw=1.5, label='Ideal Calibration')

    palette = {
        'Combined': ('#8B0000', 's-'),       # Dark red
        'Clinical': ('#2b5c8f', '^-.'),     # Steel blue
        'Baseline': ('#2ca02c', 'o:'),      # Green
        'Prot':     ('#e377c2', 'd--')      # Pink/Purple
    }

    summary_rows = []

    for name, df in model_dfs.items():
        y_true = df['y_true'].values
        y_prob = df['y_prob'].values
        metrics = calculate_calibration_metrics(y_true, y_prob, n_bins=n_bins)
        metrics['Model'] = name
        summary_rows.append(metrics)

        # Quantile binning
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.quantile(y_prob, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0

        bin_ids = np.digitize(y_prob, bin_edges) - 1
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)

        mean_pred = []
        obs_rate = []
        for b in range(n_bins):
            mask = bin_ids == b
            if np.sum(mask) > 0:
                mean_pred.append(np.mean(y_prob[mask]))
                obs_rate.append(np.mean(y_true[mask]))

        color, fmt = palette.get(name, ('purple', 'x-'))
        legend_label = f"{name} (Slope: {metrics['slope']:.2f}, Int: {metrics['intercept']:+.2f})"
        plt.plot(mean_pred, obs_rate, fmt, color=color, lw=2, markersize=6, label=legend_label)

    plt.xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    plt.ylabel('Observed Event Rate', fontsize=12, fontweight='bold')
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, linestyle=':', alpha=0.6)
    #plt.legend_ = None
    #plt.legend(loc='lower right', frameon=True, fontsize=10)
    #plt.title(title, fontsize=14, fontweight='bold')

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[Saved] Comparison calibration plot: {output_path}")
    plt.close()

    return pd.DataFrame(summary_rows)


def run_batch_evaluation(results_dir, output_dir, outcome="kidneyinj", timepoint="delta", k=50, model_name="Random Forest",
                         invert_rho_target=None, rho_train=0.5, clinical_model=None):
    """
    Automatically discovers and processes DCA output files for a specified outcome/timepoint.
    invert_rho_target: if set, undo the recalibration to this prevalence and evaluate the raw probabilities.
    """
    os.makedirs(output_dir, exist_ok=True)
    combined_pattern = os.path.join(results_dir, f"dca_data_Combined_{model_name}_{outcome}_{timepoint}_{k}.csv")
    clinical_pattern = os.path.join(results_dir, f"dca_data_Clinical_{clinical_model or model_name}_{outcome}_{timepoint}_5.csv")  # Clinical runs at k=5 only

    combined_files = glob.glob(combined_pattern)
    clinical_files = glob.glob(clinical_pattern)

    model_dict = {}
    if combined_files:
        df_comb = pd.read_csv(combined_files[0])
        if invert_rho_target is not None:
            df_comb['y_prob'] = invert_recalibration(df_comb['y_prob'], rho_train=rho_train, rho_target=invert_rho_target)
        model_dict['Combined'] = df_comb
        plot_single_calibration(
            df_comb, label=f"Combined ({outcome} - {timepoint})",
            output_path=os.path.join(output_dir, f"calibration_single_Combined_{outcome}_{timepoint}.png")
        )

    if clinical_files:
        df_clin = pd.read_csv(clinical_files[0])
        if invert_rho_target is not None:
            df_clin['y_prob'] = invert_recalibration(df_clin['y_prob'], rho_train=rho_train, rho_target=invert_rho_target)
        model_dict['Clinical'] = df_clin
        plot_single_calibration(
            df_clin, label=f"Clinical ({outcome} - {timepoint})",
            output_path=os.path.join(output_dir, f"calibration_single_Clinical_{outcome}_{timepoint}.png")
        )

    if model_dict:
        summary_df = plot_comparison_calibration(
            model_dict,
            output_path=os.path.join(output_dir, f"calibration_comparison_{outcome}_{timepoint}.png"),
            title=f"TRIPOD Calibration: {outcome} ({timepoint})"
        )
        csv_path = os.path.join(output_dir, f"tripod_calibration_metrics_{outcome}_{timepoint}.csv")
        summary_df.to_csv(csv_path, index=False)
        print(f"[Saved] Metrics summary table: {csv_path}")
        print("\n--- Summary Table for Manuscript ---")
        print(summary_df[['Model', 'slope', 'intercept', 'brier', 'ece', 'auroc']].to_string(index=False))
    else:
        print(f"[Warning] No DCA files found matching pattern in {results_dir} for {outcome} / {timepoint}.")


def main():
    parser = argparse.ArgumentParser(description="TRIPOD-AI Calibration Evaluation & Plotting Tool")
    parser.add_argument("--results_dir", type=str, default=output_path("models_prot"), help="Directory containing dca_data_*.csv files")
    parser.add_argument("--output_dir", type=str, default=output_path("models_prot", "calibration"), help="Directory to save output figures and tables")
    parser.add_argument("--outcome", type=str, default="kidneyinj_2plus", help="Clinical outcome prefix (e.g., kidneyinj_2plus, af2)")
    parser.add_argument("--timepoint", type=str, default="delta", choices=["bl", "24hr", "delta"], help="Timepoint evaluated")
    parser.add_argument("--k", type=int, default=50, help="Feature selection k value")
    parser.add_argument("--model", type=str, default="Random Forest", help="Model name")
    parser.add_argument("--clinical_model", type=str, default=None, help="Clinical model to compare with (default: --model)")
    parser.add_argument("--headline", action="store_true",
                        help="Evaluate the headline models for --outcome (HEADLINE_MODELS in omacs_data_loader.py); "
                             "overrides --timepoint, --k, --model and --clinical_model")
    parser.add_argument("--single_file", type=str, default=None, help="Directly plot a single DCA CSV file")
    parser.add_argument("--label", type=str, default="Prediction Model", help="Label for single file plot")
    parser.add_argument("--recalibrate_target_rho", type=float, default=None, help="Apply Bayesian prior-odds recalibration to this target prevalence (e.g., 0.20)")
    parser.add_argument("--invert_recalibration", action="store_true", help="Invert Bayesian recalibration back to raw probabilities")
    parser.add_argument("--rho_target", type=float, default=None, help="Target prevalence that was used during recalibration (default: target_prevalence(outcome), 0.25 AKI / 0.35 AF)")
    parser.add_argument("--rho_train", type=float, default=0.50, help="Training prevalence prior used for model fitting (default: 0.50)")
    parser.add_argument("--save_raw_csv", type=str, default=None, help="Path to save the recovered raw predictions CSV")
    parser.add_argument("--compare_before_after", action="store_true", help="Plot Uncalibrated vs Recalibrated on the same figure")

    args = parser.parse_args()
    if args.rho_target is None:
        args.rho_target = target_prevalence(args.outcome)

    if args.single_file:
        df = pd.read_csv(args.single_file)
        
        # Handle inverting recalibration to recover raw predictions
        if args.invert_recalibration:
            df['y_prob'] = invert_recalibration(df['y_prob'], rho_train=args.rho_train, rho_target=args.rho_target)
            args.label += " (Raw Uncalibrated)"
            if args.save_raw_csv:
                df.to_csv(args.save_raw_csv, index=False)
                print(f"[Saved] Recovered raw predictions saved to: {args.save_raw_csv}")

        if args.compare_before_after and args.recalibrate_target_rho is not None:
            df_uncal = df.copy()
            df_cal = df.copy()
            df_cal['y_prob'] = recalibrate_probabilities(df_cal['y_prob'], rho_train=args.rho_train, rho_target=args.recalibrate_target_rho)
            comparison_dict = {
                f"{args.label} (Raw)": df_uncal,
                f"{args.label} (Recalibrated, rho={args.recalibrate_target_rho})": df_cal
            }
            out_png = os.path.join(args.output_dir, "calibration_before_after.png")
            summary_df = plot_comparison_calibration(comparison_dict, output_path=out_png, title=f"Recalibration Comparison: {args.label}")
            print("\n--- Calibration Before vs After Recalibration ---")
            print(summary_df[['Model', 'slope', 'intercept', 'brier', 'ece', 'auroc']].to_string(index=False))
        else:
            if args.recalibrate_target_rho is not None and not args.invert_recalibration:
                df['y_prob'] = recalibrate_probabilities(df['y_prob'], rho_train=args.rho_train, rho_target=args.recalibrate_target_rho)
                args.label += f" (Recalibrated rho={args.recalibrate_target_rho})"
            out_png = os.path.join(args.output_dir, "calibration_single.png")
            metrics = plot_single_calibration(df, label=args.label, output_path=out_png)
            print("\nTRIPOD Metrics:")
            for k_stat, v_stat in metrics.items():
                print(f"  {k_stat}: {v_stat}")
    else:
        configs = HEADLINE_MODELS[args.outcome] if args.headline else [
            {"timepoint": args.timepoint, "k": args.k, "model": args.model, "clinical_model": args.clinical_model}]
        for c in configs:
            run_batch_evaluation(
                results_dir=args.results_dir,
                output_dir=args.output_dir,
                outcome=args.outcome,
                timepoint=c["timepoint"],
                k=c["k"],
                model_name=c["model"],
                invert_rho_target=args.rho_target if args.invert_recalibration else None,
                rho_train=args.rho_train,
                clinical_model=c["clinical_model"]
            )


if __name__ == "__main__":
    main()
