# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/selection_consistency.py
#
# How often each protein is selected across the 60 cross-validation folds, compared across timepoints
# (scatter plot and table of proteins selected in all delta models, at k=50), and for each headline AKI model
# (HEADLINE_MODELS in omacs_data_loader.py) at its k.
#
# Reads:  models_prot/feature_consistency_*
# Writes: consistency_{scatter,bars,summary}_kidneyinj.*, consistency_headline_kidneyinj_<timepoint>_k<k>.csv
# Step:   selection_consistency (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
from omacs_data_loader import output_path, get_cv_strategy, prot_file, HEADLINE_MODELS
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings

# --- Configuration ---
WORKING_DIR = output_path()  # results root ($OUTPUT_ROOT, default: current directory)
RESULTS_DIR = os.path.join(WORKING_DIR, "models_prot")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "consistency_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Scatter: label the top N 'All timepoints' proteins, i.e. those selected in more than ALL_TP_MIN of
# preoperative, postoperative and delta models (environment variables override both, to try settings)
ALL_TP_MIN = float(os.environ.get("ALL_TP_MIN", 0.95))
ALL_TP_TOP_N = int(os.environ.get("ALL_TP_TOP_N", 10))

# Load Protein Names if available
load_dotenv = __import__('dotenv').load_dotenv
load_dotenv()
METABOPREP_OLINK = os.environ.get("METABOPREP_OLINK", ".")
olink_names_path = os.path.join(METABOPREP_OLINK, "qc/features.tsv")
oid_to_name = {}
if os.path.exists(olink_names_path):
    olink_names = pd.read_csv(olink_names_path, sep="\t")
    oid_to_name = dict(zip(olink_names["feature_id"], olink_names["Assay"]))

def summarize_consistency(k=50, outcome="kidneyinj", model="Random Forest"):
    """
    Aggregates feature selection consistency across timepoints and generates
    the paper's consistency plots.
    """
    conditions = ['bl', '24hr', 'delta']
    dfs = {}

    for cond in conditions:
        fname = f'feature_consistency_Combined_{model}_{outcome}_{cond}_{k}.csv'
        fpath = os.path.join(RESULTS_DIR, fname)

        if not os.path.exists(fpath):
            print(f"[WARNING] Consistency file not found: {fname}")
            continue

        # The CSV has index = feature name, and a 'count'
        df = pd.read_csv(fpath, index_col=0)
        df.columns = [f'count_{cond}']

        # calculate proportion of folds selected
        df[f'prop_{cond}'] = df[f'count_{cond}'] / get_cv_strategy().get_n_splits()  # 60 folds in total

        # Map to friendly names if they are OIDs
        df.index = [oid_to_name.get(idx, idx) for idx in df.index]
        dfs[cond] = df

    if 'delta' not in dfs:
        print("[ERROR] Delta consistency data missing. Aborting.")
        return

    # Merge
    merged = dfs['delta'][['prop_delta']].join(dfs['bl'][['prop_bl']], how='outer')
    merged = merged.join(dfs['24hr'][['prop_24hr']], how='outer').fillna(0)
    merged = merged.sort_values('prop_delta', ascending=False)

    # 1. Bar Chart (Top 20)
    top_n = merged.head(20)
    fig, ax = plt.subplots(figsize=(10, 12))
    y_pos = np.arange(len(top_n))
    height = 0.25

    ax.barh(y_pos + height, top_n['prop_delta'], height, label='Delta (Trajectory)', color='#6fb98f')
    ax.barh(y_pos, top_n['prop_bl'], height, label='Baseline (Pre)', color='#8da0cb')
    ax.barh(y_pos - height, top_n['prop_24hr'], height, label='Post-op (24hr)', color='#e78580')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_n.index)
    ax.set_xlabel('Selection Consistency (Proportion of 60 Folds)')
    ax.set_title(f'Top Protein Selection Consistency - {outcome}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(WORKING_DIR, f"consistency_bars_{outcome}.png"), dpi=300)

    # 2. Scatter Plot (Pre vs Post Selection Proportion)
    df_high = merged[merged['prop_delta'] >= 0.75].copy() # Filter for proteins relevant to Delta

    fig, ax = plt.subplots(figsize=(12, 9))

    # Jitter for visibility (seeded, so the figure is reproducible; JITTER_SEED overrides it to move labels)
    rng = np.random.RandomState(int(os.environ.get("JITTER_SEED", 17))) # or 3
    x_jit = df_high['prop_bl'] + rng.normal(0, 0.015, size=len(df_high))
    y_jit = df_high['prop_24hr'] + rng.normal(0, 0.015, size=len(df_high))

    sc = ax.scatter(x_jit, y_jit, s=df_high['prop_delta']**2 * 400, c=df_high['prop_delta'],
                    cmap='Blues', alpha=0.7, edgecolors='white', linewidth=0.5)
    cbar = fig.colorbar(sc)
    cbar.set_label('Delta selection proportion', rotation=270, labelpad=30)

    # Labeling
    for i, (idx, row) in enumerate(df_high.iterrows()):
        if ((row['prop_delta'] > 0.75) & (row['prop_bl'] <= 0.4) & (row['prop_24hr'] <= 0.5)) or \
           ((row['prop_delta'] > 0.75) & (row['prop_bl'] > 0.9) & (row['prop_24hr'] <= 0.5)) or \
           ((row['prop_delta'] > 0.75) & (row['prop_bl'] <= 0.5) & (row['prop_24hr'] > 0.9)):

                offset = (10, 10) if i % 2 == 0 else (10, -20)

                ax.annotate(str(idx),
                            (x_jit.iloc[i],
                             y_jit.iloc[i]),
                             xytext=offset,
                             textcoords='offset points',
                             fontsize=8,
                             fontweight='bold',
                             zorder=10,
                             clip_on=False,
                             arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.5))

    # Quadrant labels and layout as in the manuscript figure
    [
        ax.text(0.1, 0.85, 'Postoperative', fontsize=11, color='darkgrey', alpha=0.6, fontweight='bold'),
        ax.text(0.8, 0.85, 'All timepoints', fontsize=11, color='darkgrey', alpha=0.6, fontweight='bold'),
        ax.text(0.1, 0.15, 'Delta only', fontsize=11, color='darkgrey', alpha=0.6, fontweight='bold'),
        ax.text(0.8, 0.15, 'Preoperative', fontsize=11, color='darkgrey', alpha=0.6, fontweight='bold'),
    ]

    ax.set_xlabel('Preoperative selection proportion', fontsize=12)
    ax.set_ylabel('Postoperative selection proportion', fontsize=12)
    ax.set_xlim(-0.1, 1.2)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.axhline(0.5, color='black', lw=0.5, alpha=0.2)
    ax.axvline(0.5, color='black', lw=0.5, alpha=0.2)

    # 'All timepoints' labels: the points cluster near (1, 1), so the labels go in a column to the right,
    # ordered by the points' height so leader lines don't cross.
    # Ranked by mean selection over the three timepoints, then delta selection, then name.
    props = df_high[['prop_bl', 'prop_24hr', 'prop_delta']]
    consistent = props[(props > ALL_TP_MIN).all(axis=1)]
    ranked = sorted(consistent.index, key=lambda p: (-consistent.loc[p].mean(), -consistent.loc[p, 'prop_delta'], str(p)))
    top = ranked[:ALL_TP_TOP_N]
    print(f"All timepoints (> {ALL_TP_MIN:.0%} of models at every timepoint): {len(ranked)} proteins; "
          f"labelling {len(top)}: {', '.join(map(str, top))}")
    step = min(0.05, 0.6 / max(len(top) - 1, 1))  # keeps the column above y = 0.57
    for i, p in enumerate(sorted(top, key=lambda p: -y_jit.loc[p])):
        ax.annotate(str(p),
                    (x_jit.loc[p], y_jit.loc[p]),
                    xytext=(1.07, 1.17 - i * step),
                    textcoords='data',
                    fontsize=8,
                    fontweight='bold',
                    va='center',
                    zorder=10,
                    clip_on=False,
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.5))

    plt.savefig(os.path.join(WORKING_DIR, f"consistency_scatter_{outcome}.png"), dpi=300, bbox_inches='tight')

    merged.to_csv(os.path.join(WORKING_DIR, f"consistency_summary_{outcome}.csv"))
    print(f"Consistency results saved to {OUTPUT_DIR}")

def headline_consistency(outcome="kidneyinj"):
    """For each headline model: how often each protein is selected at that model's k, at every timepoint.
    Selection (SelectKBest) comes before the classifier, so it depends on the timepoint and k, not the model."""
    n_folds = get_cv_strategy().get_n_splits()
    for h in HEADLINE_MODELS[outcome]:
        props = {}
        for cond in ['bl', '24hr', 'delta']:
            fpath = prot_file("feature_consistency", "Combined", h['model'], outcome, cond, h['k'])
            if os.path.exists(fpath):
                props[f'prop_{cond}'] = pd.read_csv(fpath, index_col=0)['count'] / n_folds
        if f"prop_{h['timepoint']}" not in props:
            print(f"[WARNING] No consistency file for the headline model at {h['timepoint']}, k={h['k']}")
            continue
        table = pd.DataFrame(props).fillna(0).sort_values(f"prop_{h['timepoint']}", ascending=False)
        table.index = [oid_to_name.get(i, i) for i in table.index]
        out = os.path.join(WORKING_DIR, f"consistency_headline_{outcome}_{h['timepoint']}_k{h['k']}.csv")
        table.to_csv(out)
        print(f"{outcome} {h['timepoint']} k={h['k']} (selected in > 50% of {h['timepoint']} models): "
              + ", ".join(f"{p} {v:.2f}" for p, v in table[f"prop_{h['timepoint']}"].items() if v > 0.5))


if __name__ == "__main__":
    summarize_consistency(k=50, outcome="kidneyinj", model="Random Forest")  # exploratory, all timepoints at k=50
    headline_consistency("kidneyinj")
