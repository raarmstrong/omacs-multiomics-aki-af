# --------------------------------------------------------------------------------------------------
# scripts/03_surgery_response/pathway_enrichment.py
#
# Over-representation analysis of Metabolon sub-pathways among metabolites with nominal p < 0.05 for AKI
# (Fisher's exact test, all detected compounds as background, BH-FDR).
#
# Reads:  surgery_response_metabolon/kidneyinj_diff_delta_READABLE.csv
# Writes: surgery_response_metabolon/subpathway_enrichment_results.csv, enrichment_fold_plot.png
# Step:   pathway_enrichment (run_all.py)
# --------------------------------------------------------------------------------------------------

import pandas as pd
import numpy as np
from scipy.stats import fisher_exact
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from omacs_data_loader import output_path

# 1. Load the AKI case-control results for every metabolite
df = pd.read_csv(output_path('surgery_response_metabolon', 'kidneyinj_diff_delta_READABLE.csv'))

# 2. Define Significance
p_threshold = 0.05
N = len(df)                                     # Total measured metabolites
sig_df = df[df['p_raw'] < p_threshold]          # Nominally significant subset
k = len(sig_df)                                 # Total significant hits

print(f"Total Background (N): {N}")
print(f"Total Significant Hits (k): {k}")

# 3. Calculate Enrichment per Sub-Pathway
enrichment_results = []

for pathway, group in df.groupby('SUB_PATHWAY'):
    if pd.isna(pathway) or pathway == "": continue
    
    m = len(group)                              # Total metabolites in this pathway
    hits_in_pathway = sig_df[sig_df['SUB_PATHWAY'] == pathway]
    a = len(hits_in_pathway)                    # Hits in this pathway
    
    if a == 0: continue                         # Skip pathways with no hits
    
    # Fisher's Exact Test Table:
    # [[Hits in Path, Hits Not in Path], [Non-hits in Path, Non-hits Not in Path]]
    table = [[a, k - a], 
             [m - a, (N - k) - (m - a)]]
    
    _, p_enrich = fisher_exact(table, alternative='greater')
    
    # Fold Enrichment = (Observed Proportion) / (Expected Proportion)
    fold_enrichment = (a / m) / (k / N)
    
    enrichment_results.append({
        'SUB_PATHWAY': pathway,
        'SUPER_PATHWAY': group['SUPER_PATHWAY'].iloc[0],
        'Hits': a,
        'Pathway_Size': m,
        'Fold_Enrichment': fold_enrichment,
        'p_enrichment': p_enrich
    })

# 4. Process and Sort Results
results_df = pd.DataFrame(enrichment_results)

# Apply Benjamini-Hochberg correction
results_df['p_adj_enrichment'] = multipletests(results_df['p_enrichment'], method='fdr_bh')[1]

# Re-sort by the adjusted p-value
results_df = results_df.sort_values('p_adj_enrichment')

results_df['-log10_p'] = -np.log10(results_df['p_enrichment'])
results_df['-log10_padj'] = -np.log10(results_df['p_adj_enrichment'])

results_df.to_csv(output_path('surgery_response_metabolon', 'subpathway_enrichment_results.csv'), index=False)

# 5. Visualization (Bubble Plot)
plt.figure(figsize=(10, 8))
sns.set_style("whitegrid")

# Plot top 20 sub-pathways
plot_df = results_df.head(20).sort_values('Fold_Enrichment', ascending=True)

scatter = sns.scatterplot(
    data=plot_df,
    x='Fold_Enrichment',
    y='SUB_PATHWAY',
    size='Hits',
    hue='-log10_padj',   # Use Adjusted P-value for color
    palette='viridis',
    sizes=(100, 1000),
    edgecolor='black',
    alpha=0.8
)

# Vertical line at Fold Enrichment = 1 (the baseline)
plt.xlabel('Fold Enrichment', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2, title='-log10(FDR)')

plt.tight_layout()
plt.savefig(output_path('surgery_response_metabolon', 'enrichment_fold_plot.png'), dpi=300)
plt.show()