# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/aki_severity.py
#
# Predicted AKI probabilities by severity (no AKI, stage 1, stage 2-3), for each headline AKI model
# (HEADLINE_MODELS in omacs_data_loader.py): Mann-Whitney U, Kruskal-Wallis, ROC and density plot.
#
# Reads:  models_prot/ (dca_data_*)
# Writes: roc_curves_<timepoint>.png, probability_density_distribution_<timepoint>.png, aki_severity_<timepoint>.csv
# Step:   aki_severity (run_all.py)
# --------------------------------------------------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
from omacs_data_loader import output_path, prot_file, HEADLINE_MODELS


def compute_stats(series):
    return pd.Series(
        {
            "N": len(series),
            "Mean": series.mean(),
            "SD": series.std(),
            "Median": series.median(),
            "IQR_25": series.quantile(0.25),
            "IQR_75": series.quantile(0.75),
        }
    )


def severity(timepoint, model, k):
    # 1. Load data: the all-AKI model's probabilities; the stage 2-3 file (same setting) supplies the severity labels
    df_1 = pd.read_csv(prot_file("dca_data", "Combined", model, "kidneyinj", timepoint, k))
    df_2 = pd.read_csv(prot_file("dca_data", "Combined", model, "kidneyinj_2plus", timepoint, k))
    print("#" * 65)
    print(f"HEADLINE MODEL: {timepoint}, Combined {model}, k={k}")

    df_1["studyid"] = df_1["studyid"].astype(int)
    df_2["studyid"] = df_2["studyid"].astype(int)

    # 2. Rename & merge
    df_1_clean = df_1[["studyid", "y_true", "y_prob"]].rename(
        columns={"y_true": "y_true_all", "y_prob": "y_prob_all"}
    )
    df_2_clean = df_2[["studyid", "y_true", "y_prob"]].rename(
        columns={"y_true": "y_true_severe", "y_prob": "y_prob_severe"}
    )

    df = pd.merge(df_1_clean, df_2_clean, on="studyid", how="inner")

    # 3. Define mutually exclusive clinical tiers
    conditions = [
        (df["y_true_all"] == 0) & (df["y_true_severe"] == 0),
        (df["y_true_all"] == 1) & (df["y_true_severe"] == 0),
        (df["y_true_all"] == 1) & (df["y_true_severe"] == 1),
    ]
    choices = ["No Injury (Control)", "Stage 1 (Mild)", "Stage 2+ (Severe)"]
    df["clinical_group"] = np.select(conditions, choices, default="Inconsistent")


    # 4. Summary statistics per clinical group (compute_stats above)

    summary_table = (
        df.groupby("clinical_group")["y_prob_all"]
        .apply(compute_stats)
        .unstack()
        .loc[choices]
    )
    print("=" * 65)
    print("SUMMARY STATISTICS: PREDICTED PROBABILITIES (y_prob_all)")
    print("=" * 65)
    print(summary_table.to_string())
    print("\n")


    # 5. Statistical Hypothesis Tests
    print("=" * 65)
    print("STATISTICAL TESTING SUITE")
    print("=" * 65)

    # Group slices
    control_probs = df[df["clinical_group"] == "No Injury (Control)"]["y_prob_all"]
    mild_probs = df[df["clinical_group"] == "Stage 1 (Mild)"]["y_prob_all"]
    severe_probs = df[df["clinical_group"] == "Stage 2+ (Severe)"]["y_prob_all"]

    all_cases_probs = df[df["y_true_all"] == 1]["y_prob_all"]
    non_severe_probs = df[df["y_true_severe"] == 0]["y_prob_all"]

    # A. 3-Group Omnibus Dose-Response Test (Kruskal-Wallis)
    kw_stat, kw_pval = stats.kruskal(control_probs, mild_probs, severe_probs)
    print(
        f"1. Kruskal-Wallis Omnibus (Control vs Mild vs Severe):\n"
        f"   H = {kw_stat:.3f}, p-value = {kw_pval:.4e}\n"
    )

    # B. Severity Stratification within Cases (Stage 1 vs Stage 2+)
    u_cases, p_cases = stats.mannwhitneyu(
        severe_probs, mild_probs, alternative="two-sided"
    )
    print(
        f"2. Severity Stratification (Stage 2+ vs Stage 1):\n"
        f"   Mann-Whitney U = {u_cases:.2f}, p-value = {p_cases:.4f}\n"
    )

    # C. All-Grade Discrimination (All Cases vs Controls)
    u_all, p_all = stats.mannwhitneyu(
        all_cases_probs, control_probs, alternative="two-sided"
    )
    print(
        f"3. All-Grade Discrimination (All Cases vs Controls):\n"
        f"   Mann-Whitney U = {u_all:.2f}, p-value = {p_all:.4e}\n"
    )

    # D. Severe Discrimination across Full Cohort (Stage 2+ vs Non-Severe)
    u_sev, p_sev = stats.mannwhitneyu(
        severe_probs, non_severe_probs, alternative="two-sided"
    )
    print(
        f"4. Severe Discrimination (Stage 2+ vs Everything Else):\n"
        f"   Mann-Whitney U = {u_sev:.2f}, p-value = {p_sev:.4e}\n"
    )


    # 6. ROC Metric Calculations
    auc_all = roc_auc_score(df["y_true_all"], df["y_prob_all"])
    auc_severe = roc_auc_score(df["y_true_severe"], df["y_prob_all"])

    fpr_all, tpr_all, _ = roc_curve(df["y_true_all"], df["y_prob_all"])
    fpr_severe, tpr_severe, _ = roc_curve(df["y_true_severe"], df["y_prob_all"])

    print("=" * 65)
    print("DISCRIMINATION METRICS (ROC-AUC)")
    print("=" * 65)
    print(f"AUC - All-Grade AKI (Cases: {len(all_cases_probs)}):   {auc_all:.3f}")
    print(f"AUC - Stage 2+ Severe (Cases: {len(severe_probs)}):     {auc_severe:.3f}")


    # 7. Plot & Save Figures
    # Panel 1: ROC Curves
    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr_all,
        tpr_all,
        label=f"All-Grade AKI (AUC = {auc_all:.3f})",
        color="#1f77b4",
        lw=2,
    )
    plt.plot(
        fpr_severe,
        tpr_severe,
        label=f"Stage 2+ Severe AKI (AUC = {auc_severe:.3f})",
        color="#d62728",
        lw=2,
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance (AUC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path(f"roc_curves_{timepoint}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Panel 2: Density Distribution
    palette = {
        "No Injury (Control)": "#2ca02c",
        "Stage 1 (Mild)": "#1f77b4",
        "Stage 2+ (Severe)": "#d62728",
    }

    plt.figure(figsize=(7, 5))
    sns.kdeplot(
        data=df,
        x="y_prob_all",
        hue="clinical_group",
        hue_order=choices,
        palette=palette,
        fill=True,
        common_norm=False,
        alpha=0.3,
        legend=False,  # colours are given in the figure caption
    )
    plt.xlabel("Predicted Probability")
    plt.ylabel("Density")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path(f"probability_density_distribution_{timepoint}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 8. Numbers for the text
    pd.DataFrame([{
        "timepoint": timepoint, "model": model, "k": k, "n": len(df),
        **{f"{g}_{s}": summary_table.loc[g, s] for g in choices for s in ["N", "Median", "IQR_25", "IQR_75"]},
        "kruskal_p": kw_pval, "stage2plus_vs_stage1_p": p_cases, "all_cases_vs_controls_p": p_all,
        "stage2plus_vs_rest_p": p_sev, "auc_all": auc_all, "auc_stage2plus": auc_severe,
    }]).to_csv(output_path(f"aki_severity_{timepoint}.csv"), index=False)



for h in HEADLINE_MODELS["kidneyinj"]:
    severity(h["timepoint"], h["model"], h["k"])
