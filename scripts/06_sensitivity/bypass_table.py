# --------------------------------------------------------------------------------------------------
# scripts/06_sensitivity/bypass_table.py
#
# Supplementary table for the bypass sensitivity analysis of the AKI protein results: per protein, the AKI
# difference in perioperative change with and without bypass adjustment, and the effect of bypass on the change.
#
# Reads:  bypass_adjustment/kidneyinj/ (kidneyinj_delta_adjusted.csv, bypass_effect_on_delta.csv)
# Writes: supp_table_bypass_sensitivity_kidneyinj.csv (rounded), supp_table_bypass_sensitivity_kidneyinj_unrounded.csv
# Step:   bypass_table (run_all.py)
# --------------------------------------------------------------------------------------------------

# Supplementary table for the bypass sensitivity analysis of the AKI protein results (bypass_adjustment.py):
# for each protein, the AKI difference in perioperative change (24hr - preoperative, NPX log2 units) without
# adjustment and adjusted for procedure type, on/off-pump and CPB minutes (the primary analysis), the % change in
# the estimate, and the association of the change itself with on- vs off-pump surgery and, among on-pump patients,
# with CPB and cross-clamp minutes (per 30 min; each adjusted for procedure type). FDR within each column.
#
# Writes supp_table_bypass_sensitivity_kidneyinj.csv (rounded) and *_unrounded.csv in the results root.

import pandas as pd

from omacs_data_loader import output_path

OUTCOME = "kidneyinj"


def main():
    d = output_path("bypass_adjustment", OUTCOME)
    a = pd.read_csv(f"{d}/{OUTCOME}_delta_adjusted.csv")
    b = pd.read_csv(f"{d}/bypass_effect_on_delta.csv")
    t = a.merge(b, on="protein", how="left")
    t = pd.DataFrame({
        "Protein": t["protein"],
        "AKI difference, unadjusted": t["beta_M0_full"],
        "FDR p, unadjusted": t["padj_M0_full"],
        "AKI difference, adjusted": t["beta_M2"],
        "FDR p, adjusted": t["padj_M2"],
        "Change in estimate (%)": t["pct_change_beta_M0_to_M2"],
        "AKI difference, adjusted for cross-clamp instead of CPB minutes": t["beta_M2x"],
        "FDR p, cross-clamp adjustment": t["padj_M2x"],
        "On- vs off-pump": t["beta_onpump"],
        "FDR p, on- vs off-pump": t["padj_onpump"],
        "CPB minutes (per 30)": t["beta_cpb_per30min"],
        "FDR p, CPB minutes": t["padj_cpb_per30min"],
        "Cross-clamp minutes (per 30)": t["beta_xc_per30min"],
        "FDR p, cross-clamp minutes": t["padj_xc_per30min"],
    }).sort_values("FDR p, adjusted")
    t.to_csv(output_path(f"supp_table_bypass_sensitivity_{OUTCOME}_unrounded.csv"), index=False)

    r = t.copy()
    for c in r.columns[1:]:
        if c.startswith("FDR p"):
            r[c] = [("<0.001" if v < 0.001 else f"{v:.3f}") for v in r[c]]
        elif c == "Change in estimate (%)":
            r[c] = [f"{v:.1f}" for v in r[c]]
        else:
            r[c] = [f"{v:.2f}".replace("-0.00", "0.00") for v in r[c]]
    r.to_csv(output_path(f"supp_table_bypass_sensitivity_{OUTCOME}.csv"), index=False)

    sig0, sig2 = set(t.Protein[t["FDR p, unadjusted"] < 0.05]), set(t.Protein[t["FDR p, adjusted"] < 0.05])
    sig_x = set(t.Protein[t["FDR p, cross-clamp adjustment"] < 0.05])
    print(f"FDR < 0.05: unadjusted {len(sig0)}, adjusted {len(sig2)} (all unadjusted kept: {sig0 <= sig2}; "
          f"added: {sorted(sig2 - sig0)}), cross-clamp adjustment {len(sig_x)}")
    both = t[t.Protein.isin(sig0 | sig2)]
    print(f"Largest change in estimate among them: {both['Change in estimate (%)'].abs().max():.1f}%")
    for c in ["FDR p, on- vs off-pump", "FDR p, CPB minutes", "FDR p, cross-clamp minutes"]:
        print(f"{c}: smallest {t[c].min():.3f} ({t.loc[t[c].idxmin(), 'Protein']}), FDR < 0.05: {(t[c] < 0.05).sum()}")


if __name__ == "__main__":
    main()
