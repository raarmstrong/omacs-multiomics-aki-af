# --------------------------------------------------------------------------------------------------
# scripts/03_surgery_response/volcano_combined.py
#
# The three volcano plots as one figure, panels A-C (proteins, Metabolon, Nightingale).
#
# Reads:  surgery_response_<platform>/global_surgery_response.csv
# Writes: volcano_combined_{side_by_side,stacked}.{png,tiff}
# Step:   volcano_combined (run_all.py)
# --------------------------------------------------------------------------------------------------

# The three surgery-response volcano plots (proteomics, Metabolon, Nightingale) as one figure with panels A-C,
# side by side and stacked. Reads the global_surgery_response.csv files written by response_*.py.

import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from adjustText import adjust_text
from PIL import Image
from omacs_data_loader import output_path

# panel order A-C: proteomics, Metabolon, Nightingale
key = {
    'proteomics': {
        'resultsdir': 'surgery_response_prot',
        'filename': 'global_surgery_response.csv',
        'mean_delta_col': 'mean_delta',
        'p_adj_col': 'p_adj',
        'label_col': 'protein',
    },
    'metabolomics': {
        'resultsdir': 'surgery_response_metabolon',
        'filename': 'global_surgery_response.csv',
        'mean_delta_col': 'mean_delta',
        'p_adj_col': 'p_adj',
        'label_col': 'CHEMICAL_NAME',
    },
    'ngh': {
        'resultsdir': 'surgery_response_nightingale',
        'filename': 'global_surgery_response.csv',
        'mean_delta_col': 'mean_delta',
        'p_adj_col': 'p_adj',
        'label_col': 'metabolite',
    }
}

p_thresh = -np.log10(0.05)
fc_thresh = 1.0
PANEL_W, PANEL_H = 8, 6  # size of the single volcano plots
TIFF_DPI = 600  # PNG stays at 300 dpi, as the single plots



def draw_volcano(ax, omic_type, info):
    df = pd.read_csv(output_path(info['resultsdir'], info['filename']))
    df['-log10_p'] = -np.log10(df[info['p_adj_col']])

    def get_color(row):
        if row[info['p_adj_col']] < 0.05 and row[info['mean_delta_col']] > fc_thresh:
            return 'Increased'
        elif row[info['p_adj_col']] < 0.05 and row[info['mean_delta_col']] < -fc_thresh:
            return 'Decreased'
        else:
            return 'NS'

    df['Group'] = df.apply(get_color, axis=1)

    sns.scatterplot(
        data=df,
        x=info['mean_delta_col'],
        y='-log10_p',
        hue='Group',
        palette={'Increased': '#CC0000', 'Decreased': '#004488', 'NS': '#BBBBBB'},
        alpha=0.6,
        edgecolor=None,
        s=60,
        legend=False,
        ax=ax
    )

    # Annotations: every significant feature, Metabolon limited to the top 15
    sig_df = df[df['Group'].isin(['Increased', 'Decreased'])]
    max_labels = 15 if omic_type == 'metabolomics' else len(sig_df)
    sig_df = sig_df.sort_values('-log10_p', ascending=False).head(max_labels)

    texts = []
    for idx, row in sig_df.iterrows():
        label = row.get(info['label_col'], '')
        if pd.isna(label) and 'metabolite' in row:
            label = row['metabolite']
        texts.append(ax.text(
            row[info['mean_delta_col']],
            row['-log10_p'],
            str(label),
            fontsize=8,
            #weight='bold',
            alpha=0.9
        ))

    if texts:
        adjust_text(
            texts,
            x=np.array(sig_df[info['mean_delta_col']]),  # copies: adjust_text writes to these
            y=np.array(sig_df['-log10_p']),
            ax=ax,
            expand_points=(2.0, 2.0),
            arrowprops=dict(arrowstyle="-", color='gray', lw=0.5, alpha=0.8)
        )

    ax.axhline(p_thresh, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.axvline(fc_thresh, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.axvline(-fc_thresh, color='gray', linestyle=':', linewidth=1, alpha=0.7)

    ax.set_xlabel('$\\log_2$ fold change', fontsize=10)
    ax.set_ylabel('$-\\log_{10}$ adjusted p-value', fontsize=10)
    ax.tick_params(labelsize=10)
    sns.despine(ax=ax)


sns.set_style("ticks")
for layout, (n_rows, n_cols) in {'side_by_side': (1, 3), 'stacked': (3, 1)}.items():
    print(f"Drawing {layout} figure...")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(PANEL_W * n_cols, PANEL_H * n_rows))
    for ax, letter, (omic_type, info) in zip(axes, "ABC", key.items()):
        draw_volcano(ax, omic_type, info)
        ax.text(-0.08, 1.02, letter, transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='right')
    fig.tight_layout()
    for ext in ['png']:
        out_file = output_path(f"volcano_combined_{layout}.{ext}")
        fig.savefig(out_file, dpi=600)
        print(f"Saved {out_file}")
    # TIFF for journals: drawn at TIFF_DPI, RGB (no alpha channel), LZW-compressed
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=TIFF_DPI)
    buf.seek(0)
    tiff_file = output_path(f"volcano_combined_{layout}.tiff")
    Image.open(buf).convert("RGB").save(tiff_file, compression="tiff_lzw", dpi=(TIFF_DPI, TIFF_DPI))
    print(f"Saved {tiff_file} ({TIFF_DPI} dpi)")
    plt.close(fig)
