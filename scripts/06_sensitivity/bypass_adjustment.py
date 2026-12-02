# --------------------------------------------------------------------------------------------------
# scripts/06_sensitivity/bypass_adjustment.py
#
# Does the AKI/AF case-control difference in protein change survive adjustment for cardiopulmonary bypass?
#
# Reads:  Olink data via omacs_data_loader, CLINICALDIR/omacs_database.xlsx (or CPB_FILE)
# Writes: bypass_adjustment/<outcome>/ (includes patient-level analysis_sample.csv)
# Step:   bypass_adjustment_aki, bypass_adjustment_af (run_all.py)
# --------------------------------------------------------------------------------------------------

# Does the AKI difference in perioperative protein change (delta, 24hr - pre-op)
# survive adjustment for cardiopulmonary bypass (CPB)?
#
# Mirrors response_prot.py for data loading, protein naming, preprocessing,
# delta calculation and AKI coding, so Model 0 (unadjusted) on the full sample should
# reproduce the unadjusted "kidneyinj_differential_delta.csv" results.
#
# Usage:
#     python bypass_adjustment.py
#     python bypass_adjustment.py --clinical-file /path/to/omacs_database.xlsx
#     python bypass_adjustment.py --exclude-ids <studyid>,<studyid>
#     python bypass_adjustment.py --outcome af2      # postoperative AF instead of AKI
#
# Outputs (bypass_adjustment/<outcome>/):
#     cpb_by_aki.csv                - is CPB itself associated with AKI in this cohort?
#     aki_delta_adjusted.csv        - per-protein AKI effect on delta, unadjusted vs adjusted
#     bypass_effect_on_delta.csv    - per-protein effect of on-pump vs off-pump, and of CPB duration
#     analysis_sample.csv           - studyid + CPB variables used (patient-level: keep secure)

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from omacs_data_loader import (
    load_data, preprocess_omics, get_covariates, get_outcomes, create_delta_timepoint, output_path,
    load_cpb, cpb_file, ols  # shared with the CPB-adjusted analyses (OMACS_CPB_ADJUST)
)

warnings.filterwarnings("ignore")

OUTCOME = "kidneyinj"  # overridden by --outcome
OUTCOME_LABEL = {"kidneyinj": "AKI", "af2": "AF"}
KEY_PROTEINS = {  # proteins highlighted in the chapter for each outcome
    "kidneyinj": ["FGF-23", "MMP-10", "CCL20", "CD40", "CCL3", "CXCL9", "CCL25"],
    "af2": [],
}
N_TOP = 15  # if nothing is FDR-significant, show this many proteins by unadjusted p
CPB_MINUTES_PER_UNIT = 30  # report CPB-duration effects per 30 minutes


# --------------------------------------------------------------------------
# stats helpers (ols() is in omacs_data_loader.py)
# --------------------------------------------------------------------------
def bh(p):
    """Benjamini-Hochberg adjusted p-values (NaN-safe; NaN treated as 1, as in the surgery response scripts)."""
    p = np.asarray(pd.Series(p).fillna(1.0), float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_protein_delta():
    """Same steps as response_prot.py."""
    prot, outcomes, exclude_cols = load_data(omics_type="prot")

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    metaboprep_olink = os.environ.get("METABOPREP_OLINK", ".")
    names_path = os.path.join(metaboprep_olink, "qc/features.tsv")
    if os.path.exists(names_path):
        names = pd.read_csv(names_path, sep="\t")
        prot.rename(columns=dict(zip(names["feature_id"], names["Assay"])), inplace=True)
        print(f"Protein names mapped from {names_path}")
    else:
        print(f"WARNING: {names_path} not found - proteins will be reported by code.")

    prot, final_prot_cols, _ = preprocess_omics(prot, exclude_cols)
    df = pd.merge(prot, outcomes, on="studyid", how="inner")
    df, base_covar_cols = get_covariates(df)
    df, outcome_cols = get_outcomes(df)
    df = create_delta_timepoint(df, final_prot_cols, outcome_cols, base_covar_cols,
                                post_op_timepoint="24hr")
    for col in ["kidneyinj", "af2"]:  # coded as in response_prot.py
        df[col] = df[col].apply(lambda x: 1 if str(x).lower() == "yes" else 0)

    miss = df[final_prot_cols].isnull().mean()
    prot_cols = [c for c in final_prot_cols if miss[c] <= 0.1]
    delta = df[df["SAMPLE_DESCRIPTION"] == "delta"].copy()
    return delta, prot_cols


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def cpb_by_aki(d):
    rows = []
    case, ctrl = d[d[OUTCOME] == 1], d[d[OUTCOME] == 0]
    tab = pd.crosstab(d["on_pump"], d[OUTCOME])
    p_pump = stats.fisher_exact(tab.to_numpy())[1] if tab.shape == (2, 2) else np.nan
    rows.append({"variable": "on_pump (%)",
                 "aki": f"{100 * case['on_pump'].mean():.1f}",
                 "no_aki": f"{100 * ctrl['on_pump'].mean():.1f}", "p": p_pump})
    tab = pd.crosstab(d["cabg"], d[OUTCOME])
    p_cabg = stats.fisher_exact(tab.to_numpy())[1] if tab.shape == (2, 2) else np.nan
    rows.append({"variable": "CABG (%)",
                 "aki": f"{100 * case['cabg'].mean():.1f}",
                 "no_aki": f"{100 * ctrl['cabg'].mean():.1f}", "p": p_cabg})
    for lvl, lab in [(1, "on-pump"), (0, "off-pump")]:
        g = d[d["on_pump"] == lvl]
        rows.append({"variable": f"% of {lab} patients with outcome (sample, not incidence)",
                     "aki": f"{int(g[OUTCOME].sum())}/{len(g)} = {100 * g[OUTCOME].mean():.1f}%",
                     "no_aki": "", "p": np.nan})
    a_, b_ = ((d.on_pump == 0) & (d[OUTCOME] == 1)).sum(), ((d.on_pump == 0) & (d[OUTCOME] == 0)).sum()
    c_, d_ = ((d.on_pump == 1) & (d[OUTCOME] == 1)).sum(), ((d.on_pump == 1) & (d[OUTCOME] == 0)).sum()
    if min(a_, b_, c_, d_) > 0:
        orr = (a_ / b_) / (c_ / d_)
        se = np.sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_)
        rows.append({"variable": "odds ratio, off- vs on-pump (95% CI)",
                     "aki": f"{orr:.2f} ({np.exp(np.log(orr) - 1.96 * se):.2f}-"
                            f"{np.exp(np.log(orr) + 1.96 * se):.2f})", "no_aki": "", "p": np.nan})
    onp = d[d["on_pump"] == 1]
    for col in ["cpb_time", "xc_time"]:
        a = onp.loc[onp[OUTCOME] == 1, col].dropna()
        b = onp.loc[onp[OUTCOME] == 0, col].dropna()
        p = stats.mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        fmt = lambda x: f"{x.median():.0f} ({x.quantile(.25):.0f}-{x.quantile(.75):.0f}), n={len(x)}"
        rows.append({"variable": f"{col}, on-pump only, median (IQR)",
                     "aki": fmt(a), "no_aki": fmt(b), "p": p})
    return pd.DataFrame(rows)


def per_protein(delta, full, prot_cols):
    """AKI effect on delta: M0 full sample (= paper), M0/M1/M2 on the complete-CPB sample."""
    res = []
    for p in prot_cols:
        r = {"protein": p}
        fit, n = ols(full[p], full[[OUTCOME]])
        if fit:
            r.update(beta_M0_full=fit[OUTCOME][0], p_M0_full=fit[OUTCOME][2], n_M0_full=n)
        specs = {
            "M0": [OUTCOME],
            "M1": [OUTCOME, "cabg"],
            "M2": [OUTCOME, "cabg", "on_pump", "cpb_time"],
            "M2x": [OUTCOME, "cabg", "on_pump", "xc_time"],  # cross-clamp instead of CPB time
        }
        for m, cols in specs.items():
            fit, n = ols(delta[p], delta[cols])
            if fit:
                b, se, pv = fit[OUTCOME]
                r.update({f"beta_{m}": b, f"se_{m}": se, f"p_{m}": pv, f"n_{m}": n})
        res.append(r)
    out = pd.DataFrame(res)
    for m in ["M0_full", "M0", "M1", "M2", "M2x"]:
        if f"p_{m}" in out:
            out[f"padj_{m}"] = bh(out[f"p_{m}"])
    out["pct_change_beta_M0_to_M2"] = 100 * (out["beta_M2"] - out["beta_M0"]) / out["beta_M0"]
    out["pct_change_beta_M0_to_M2x"] = 100 * (out["beta_M2x"] - out["beta_M0"]) / out["beta_M0"]
    return out.sort_values("p_M0_full")


def bypass_effect(delta, prot_cols):
    """Does bypass itself shift the protein response? (independent of AKI)"""
    res = []
    onp = delta[delta["on_pump"] == 1].copy()
    onp["cpb_per30"] = onp["cpb_time"] / CPB_MINUTES_PER_UNIT
    onp["xc_per30"] = onp["xc_time"] / CPB_MINUTES_PER_UNIT
    for p in prot_cols:
        r = {"protein": p}
        fit, n = ols(delta[p], delta[["on_pump", "cabg"]])
        if fit:
            r.update(beta_onpump=fit["on_pump"][0], p_onpump=fit["on_pump"][2], n_onpump=n)
        fit, n = ols(onp[p], onp[["cpb_per30", "cabg"]])
        if fit:
            r.update(beta_cpb_per30min=fit["cpb_per30"][0], p_cpb_per30min=fit["cpb_per30"][2],
                     n_cpb=n)
        fit, n = ols(onp[p], onp[["xc_per30", "cabg"]])
        if fit:
            r.update(beta_xc_per30min=fit["xc_per30"][0], p_xc_per30min=fit["xc_per30"][2], n_xc=n)
        res.append(r)
    out = pd.DataFrame(res)
    out["padj_onpump"] = bh(out["p_onpump"])
    out["padj_cpb_per30min"] = bh(out["p_cpb_per30min"])
    out["padj_xc_per30min"] = bh(out["p_xc_per30min"])
    return out.sort_values("p_onpump")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clinical-file", default=cpb_file(),
                    help="OMACS clinical file with pump/cpb_time/xc_time (csv or xlsx; default: CPB_FILE, else CLINICALDIR/omacs_database.xlsx)")
    ap.add_argument("--exclude-ids", default="",
                    help="comma-separated studyids to drop (e.g. inconsistent CPB records)")
    ap.add_argument("--outcome", default="kidneyinj", choices=["kidneyinj", "af2"])
    ap.add_argument("--out", default=output_path("bypass_adjustment"))
    a = ap.parse_args()
    global OUTCOME
    OUTCOME = a.outcome
    lab = OUTCOME_LABEL[OUTCOME]
    a.out = os.path.join(a.out, OUTCOME)
    os.makedirs(a.out, exist_ok=True)
    print(f"Outcome: {OUTCOME} ({lab})")
    pd.set_option("display.width", 250, "display.max_columns", 30,
                  "display.float_format", lambda v: f"{v:.3g}")

    delta, prot_cols = load_protein_delta()
    full = delta.copy()  # sample used in the chapter's differential-delta analysis
    print(f"\nDelta sample: {len(full)} patients, {int(full[OUTCOME].sum())} {lab} cases, "
          f"{len(prot_cols)} proteins (<=10% missing)")

    cpb, converted = load_cpb(a.clinical_file)
    delta = delta.drop(columns=[c for c in ["on_pump", "cpb_time", "xc_time"] if c in delta])
    delta = delta.merge(cpb, on="studyid", how="left")
    delta["cabg"] = delta["optype_cabg_oth"].map({"CABG": 1, "Other": 0})

    if converted:
        conv_here = [i for i in converted if i in set(delta["studyid"])]
        if conv_here:
            print(f"Recorded off-pump but with CPB time > 0, treated as on-pump: {len(conv_here)} patient(s)")
    if a.exclude_ids:
        drop = {x.strip() for x in a.exclude_ids.split(",") if x.strip()}
        before = len(delta)
        delta = delta[~delta["studyid"].astype(str).isin(drop)]
        print(f"Excluded {before - len(delta)} patient(s) by --exclude-ids")

    cc = delta.dropna(subset=["on_pump", "cpb_time", "cabg"])
    print(f"Complete CPB data: {len(cc)} of {len(delta)} patients "
          f"({int(cc['on_pump'].sum())} on-pump, {int((cc['on_pump'] == 0).sum())} off-pump; "
          f"{int(cc[OUTCOME].sum())} {lab})")
    no_cpb = sorted(set(delta["studyid"]) - set(cc["studyid"]))
    if no_cpb:
        print(f"  missing CPB/operation data: {len(no_cpb)} patient(s)")

    # --- 1. is CPB associated with AKI here?
    t1 = cpb_by_aki(cc)
    t1 = t1.rename(columns={"aki": lab, "no_aki": f"no {lab}"})
    t1.to_csv(os.path.join(a.out, "cpb_by_outcome.csv"), index=False)
    print("\n" + "=" * 90 + f"\n1. CPB AND OPERATION TYPE BY {lab} STATUS\n" + "=" * 90)
    print(t1.to_string(index=False))

    # --- 2. AKI effect on delta, unadjusted vs adjusted
    t2 = per_protein(cc, full, prot_cols)
    t2.to_csv(os.path.join(a.out, f"{OUTCOME}_delta_adjusted.csv"), index=False)
    print("\n" + "=" * 90 + f"\n2. {lab} DIFFERENCE IN PROTEIN DELTA, BEFORE AND AFTER ADJUSTING FOR CPB\n"
          f"   M0 = delta ~ {lab}   M1 = + CABG   M2 = + CABG + on_pump + CPB minutes\n"
          "   M2x = + CABG + on_pump + cross-clamp minutes\n"
          f"   beta = mean difference in delta ({lab} minus no {lab}), NPX units\n" + "=" * 90)
    for m in ["M0_full", "M0", "M1", "M2", "M2x"]:
        print(f"  {m:8s}: {int((t2[f'padj_{m}'] < 0.05).sum())} proteins FDR < 0.05")
    print(f"  (M0_full should match {OUTCOME}_differential_delta.csv from response_prot.py)")

    keys = KEY_PROTEINS.get(OUTCOME, [])
    key_norm = {_norm(k) for k in keys}
    show = t2[(t2["padj_M0_full"] < 0.05) | t2["protein"].map(_norm).isin(key_norm)]
    cols = ["protein", "beta_M0_full", "p_M0_full", "padj_M0_full", "beta_M2", "p_M2", "padj_M2",
            "pct_change_beta_M0_to_M2", "beta_M2x", "p_M2x", "padj_M2x"]
    if len(show):
        print("\nProteins FDR-significant unadjusted, plus the chapter's key proteins:")
    else:
        show = t2.head(N_TOP)
        print(f"\nNo protein FDR-significant unadjusted; top {N_TOP} by unadjusted p:")
    print(show[cols].to_string(index=False))
    missing_keys = key_norm - set(t2["protein"].map(_norm))
    if missing_keys:
        print(f"\nNote: key proteins not found by name (check naming): "
              f"{[k for k in keys if _norm(k) in missing_keys]}")

    # --- 3. does bypass change the protein response?
    t3 = bypass_effect(cc, prot_cols)
    t3.to_csv(os.path.join(a.out, "bypass_effect_on_delta.csv"), index=False)
    print("\n" + "=" * 90 + "\n3. EFFECT OF BYPASS ON PROTEIN DELTA (adjusted for CABG vs other)\n"
          f"   on_pump: on- vs off-pump, all patients;  cpb / xc: per {CPB_MINUTES_PER_UNIT} min, on-pump only\n"
          + "=" * 90)
    print(f"  {int((t3['padj_onpump'] < 0.05).sum())} proteins differ on- vs off-pump (FDR < 0.05)")
    print(f"  {int((t3['padj_cpb_per30min'] < 0.05).sum())} proteins associated with CPB duration (FDR < 0.05)")
    print(f"  {int((t3['padj_xc_per30min'] < 0.05).sum())} proteins associated with cross-clamp duration (FDR < 0.05)")
    print("\nTop 15 by on- vs off-pump difference:")
    print(t3.head(15).to_string(index=False))
    print("\nFor the proteins shown in section 2:")
    print(t3[t3["protein"].isin(show["protein"])].to_string(index=False))

    cc[["studyid", OUTCOME, "on_pump", "cpb_time", "xc_time", "cabg"]].to_csv(
        os.path.join(a.out, "analysis_sample.csv"), index=False)
    print(f"\nTables written to {os.path.abspath(a.out)}/")


if __name__ == "__main__":
    main()