# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/af_nominal_table.py
#
# Supplementary Table 21: biomarkers from all three platforms whose perioperative change differed between AF
# cases and controls at unadjusted p < 0.05.
#
# Reads:  surgery_response_{prot,metabolon,nightingale}/ (af2 case-control change results)
# Writes: supp_table21_af_nominal.csv (rounded for the manuscript), supp_table21_af_nominal_unrounded.csv
# Step:   af_nominal_table (run_all.py)
# --------------------------------------------------------------------------------------------------

# Supplementary Table 21: biomarkers whose perioperative change differed between AF cases and controls at
# unadjusted p < 0.05, from the three platforms' case-control tests (response_{prot,metabolon,nightingale}.py).
# Change is postoperative minus preoperative on the log2 scale (Olink NPX; Metabolon and Nightingale log2-transformed);
# mean change is unadjusted, p-values are from the (bypass-)adjusted tests, FDR within platform.
# Metabolon features analysed as detected/not detected have no change (N/A).
#
# Writes supp_table21_af_nominal.csv in the results root (rounded for the manuscript) and
# supp_table21_af_nominal_unrounded.csv.

import numpy as np
import pandas as pd

from omacs_data_loader import output_path

P_NOMINAL = 0.05
SOURCES = [  # (panel, file, name column, p column)
    ("Olink", "surgery_response_prot/af2_differential_delta.csv", "protein", "p_value"),
    ("Metabolon", "surgery_response_metabolon/af2_diff_delta_READABLE.csv", "CHEMICAL_NAME", "p_raw"),
    ("Nightingale Health", "surgery_response_nightingale/af2_differential_delta.csv", "metabolite", "p_raw"),
]


def main():
    parts = []
    for panel, f, name_col, p_col in SOURCES:
        d = pd.read_csv(output_path(*f.split("/")))
        d = d[d[p_col] < P_NOMINAL].sort_values(p_col)
        parts.append(pd.DataFrame({
            "Panel": panel,
            "Biomarker": d[name_col].astype(str).values,
            "Average change (cases)": d["delta_case_mean"].values,
            "Average change (controls)": d["delta_control_mean"].values,
            "Mean difference in change": d["diff_in_deltas"].values,
            "Raw p-value": d[p_col].values,
            "Adjusted p-value": d["p_adj"].values,
        }))
        print(f"{panel}: {len(d)} at p < {P_NOMINAL}")
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(output_path("supp_table21_af_nominal_unrounded.csv"), index=False)

    r = t.copy()
    for c in ["Average change (cases)", "Average change (controls)", "Mean difference in change"]:
        r[c] = [("N/A" if pd.isna(v) else f"{v:.2f}".replace("-0.00", "0.00")) for v in r[c]]
    r["Raw p-value"] = [("<0.001" if v < 0.001 else f"{v:.3f}") for v in r["Raw p-value"]]
    r["Adjusted p-value"] = [f"{v:.2f}" for v in r["Adjusted p-value"]]
    r.to_csv(output_path("supp_table21_af_nominal.csv"), index=False)
    print(f"Saved {len(r)} rows to {output_path('supp_table21_af_nominal.csv')}")


if __name__ == "__main__":
    main()
