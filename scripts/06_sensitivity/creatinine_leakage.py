# --------------------------------------------------------------------------------------------------
# scripts/06_sensitivity/creatinine_leakage.py
#
# Possible outcome leakage from postoperative creatinine: KDIGO criteria applied to each pre/postoperative
# creatinine pair, compared with the registry AKI outcome, by analysis sample.
#
# Reads:  OUTCOMES_FILE, CLINICALDIR/creatinine.csv, model samples rebuilt via omacs_data_loader
# Writes: creatinine_leakage/ (aggregate counts only)
# Step:   creatinine_leakage (run_all.py)
# --------------------------------------------------------------------------------------------------

# Possible outcome leakage in the AKI models: the post-op and delta models include
# post-operative creatinine (postop_creatinine), and AKI is diagnosed from creatinine
# (KDIGO). This script applies the KDIGO serum-creatinine criteria to each patient's
# pre-op (a21a20actualcreatinineattimeofsu) and post-op (postop_creatinine) pair and
# compares the result with the registry AKI outcome (kidneyinj, kidneyinj_stage).
#
# KDIGO serum-creatinine criteria applied to the single pair (urine output and renal
# replacement therapy are not available):
#     stage 1: rise >= 26.5 umol/L (0.3 mg/dL), or post/pre ratio 1.5-1.9
#     stage 2: ratio 2.0-2.9
#     stage 3: ratio >= 3.0, or post >= 353.6 umol/L (4.0 mg/dL) with a rise >= 26.5 or ratio >= 1.5
# The 26.5 umol/L criterion assumes the two values are within 48 h of each other; the
# ratio criterion assumes within 7 days. The two criteria are also reported separately.
#
# Samples: the whole outcomes file ("cohort"), and the post-op and delta samples of the
# single-platform AKI models (rebuilt as in models_prot.py / models_metabolon.py /
# models_nightingale.py, including the > 80%-missing row filter). The multi-omic samples
# are not rebuilt.
#
# Usage:
#     python creatinine_leakage.py
#     python creatinine_leakage.py --platforms prot
#     python creatinine_leakage.py --units mgdl     # default: auto-detect from the median
#
# Outputs (OUTPUT_ROOT/creatinine_leakage/), all aggregate counts, no patient-level rows:
#     creatinine_file_columns.csv     - columns of creatinine.csv (to check what measurement_2 is)
#     kdigo_summary.csv               - one row per sample: cases/controls meeting KDIGO from the pair, by criterion; single-variable AUCs
#     kdigo_vs_registry_<sample>.csv  - registry AKI stage x KDIGO stage from the pair
#     creatinine_by_group.csv         - median (IQR) pre-op, post-op, change and ratio by registry AKI status

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from omacs_data_loader import (
    load_data, preprocess_omics, get_covariates, get_outcomes, create_delta_timepoint,
    get_features_for_timepoint, outcomes_file, enrich_outcomes_with_creatinine, output_path,
)

PRE = "a21a20actualcreatinineattimeofsu"
POST = "postop_creatinine"
ADVANCED_IMPUTE = ["a21a20actualcreatinineattimeofsu", "postop_creatinine", "on_pump", "cpb_time", "xc_time"]
POST_TP = {"prot": "24hr", "metab": "2hr", "ngh": "2hr"}
UMOL_PER_MGDL = 88.4


def describe_creatinine_file(out_dir):
    path = os.path.join(os.environ.get("CLINICALDIR", "."), "creatinine.csv")
    if not os.path.exists(path):
        print("[WARN] {} not found; cannot describe its columns.".format(path))
        return
    c = pd.read_csv(path)
    info = pd.DataFrame({"column": c.columns, "dtype": [str(t) for t in c.dtypes],
                         "n_nonmissing": c.notnull().sum().values})
    info.to_csv(os.path.join(out_dir, "creatinine_file_columns.csv"), index=False)
    print("\n--- creatinine.csv ({} rows); postop_creatinine = measurement_2 ---".format(len(c)))
    print(info.to_string(index=False))


def cohort_table(units):
    out = pd.read_csv(outcomes_file())
    out = enrich_outcomes_with_creatinine(out)
    n_dup = out["studyid"].duplicated().sum()
    if n_dup:
        print("[WARN] {} duplicated studyids in the outcomes file; keeping the first row of each.".format(n_dup))
        out = out.drop_duplicates("studyid")
    pat = out[["studyid", "kidneyinj", "kidneyinj_stage", PRE, POST]].copy()
    pat["pre"] = pd.to_numeric(pat[PRE], errors="coerce")
    pat["post"] = pd.to_numeric(pat[POST], errors="coerce")

    med = pat["pre"].median()
    if units == "auto":
        units = "mgdl" if med < 20 else "umol"
        print("\n[INFO] Median pre-op creatinine {:.2f}: treating values as {}.".format(
            med, "mg/dL" if units == "mgdl" else "umol/L"))
    if units == "mgdl":
        pat["pre"] *= UMOL_PER_MGDL
        pat["post"] *= UMOL_PER_MGDL

    pat["aki"] = (pat["kidneyinj"].astype(str).str.lower() == "yes").astype(int)
    stage = pd.to_numeric(pat["kidneyinj_stage"], errors="coerce")
    pat["registry_stage"] = np.where(pat["aki"] == 1, stage.fillna(-1), 0).astype(int)  # -1: case, stage missing
    pat["aki_2plus"] = (stage > 1).astype(int)

    both = pat["pre"].notnull() & pat["post"].notnull() & (pat["pre"] > 0)
    pat["rise"] = np.where(both, pat["post"] - pat["pre"], np.nan)
    pat["ratio"] = np.where(both, pat["post"] / pat["pre"], np.nan)
    pat["crit_rise"] = pat["rise"] >= 26.5
    pat["crit_ratio"] = pat["ratio"] >= 1.5
    st = np.select([pat["ratio"] >= 3.0, pat["ratio"] >= 2.0, pat["crit_ratio"] | pat["crit_rise"]], [3, 2, 1], 0)
    st = np.where((pat["post"] >= 353.6) & (pat["crit_ratio"] | pat["crit_rise"]), 3, st)
    pat["kdigo_stage"] = np.where(both, st, np.nan)
    pat["kdigo_any"] = pat["kdigo_stage"] >= 1
    pat["has_pair"] = both
    return pat


def model_samples(platform):
    """studyids in the post-op and delta AKI model samples, as built in the scripts in scripts/04_models."""
    omics, outcomes, excl = load_data(omics_type=platform)
    if platform == "ngh":
        cols = [c for c in omics.columns if c not in excl]
    else:
        omics, cols, _ = preprocess_omics(omics, excl)
    df = pd.merge(omics, outcomes, on="studyid", how="inner")
    df, covars = get_covariates(df)
    df, ocols = get_outcomes(df)
    df = create_delta_timepoint(df, cols, ocols, covars, post_op_timepoint=POST_TP[platform])
    samples = {}
    for tp in [POST_TP[platform], "delta"]:
        d = df[df["SAMPLE_DESCRIPTION"] == tp]
        cov = get_features_for_timepoint(covars, tp)
        miss = d[cov].isnull().mean()
        cov = [c for c in cov if miss[c] <= 0.1 or c in ADVANCED_IMPUTE]
        keep = d[cols + cov].isnull().mean(axis=1) <= 0.8
        samples["{}_{}".format(platform, tp)] = set(d.loc[keep, "studyid"])
    return samples


def auc(y, x):
    ok = x.notnull()
    if ok.sum() == 0 or y[ok].nunique() < 2:
        return np.nan
    return round(roc_auc_score(y[ok], x[ok]), 3)


def pct(n, d):
    return "{} ({:.1f}%)".format(int(n), 100.0 * n / d) if d else "0"


def summarise(name, s, out_dir):
    cases, ctrls = s[s["aki"] == 1], s[s["aki"] == 0]
    pc, pn = cases[cases["has_pair"]], ctrls[ctrls["has_pair"]]
    row = {
        "sample": name, "n": len(s), "cases": len(cases), "controls": len(ctrls),
        "cases_with_pair": len(pc), "controls_with_pair": len(pn),
        "cases_missing_postop_creatinine": int(cases["post"].isnull().sum()),
        "controls_missing_postop_creatinine": int(ctrls["post"].isnull().sum()),
        "cases_meeting_kdigo": pct(pc["kdigo_any"].sum(), len(pc)),
        "controls_meeting_kdigo": pct(pn["kdigo_any"].sum(), len(pn)),
        "cases_meeting_rise_26.5": pct(pc["crit_rise"].sum(), len(pc)),
        "controls_meeting_rise_26.5": pct(pn["crit_rise"].sum(), len(pn)),
        "cases_meeting_ratio_1.5": pct(pc["crit_ratio"].sum(), len(pc)),
        "controls_meeting_ratio_1.5": pct(pn["crit_ratio"].sum(), len(pn)),
        "cases_registry_stage_eq_pair_stage": pct((pc["registry_stage"] == pc["kdigo_stage"]).sum(), len(pc)),
        "auc_postop_creatinine": auc(s["aki"], s["post"]),
        "auc_creatinine_rise": auc(s["aki"], s["rise"]),
        "auc_creatinine_ratio": auc(s["aki"], s["ratio"]),
        "auc_kdigo_stage_from_pair": auc(s["aki"], s["kdigo_stage"]),
        "auc_preop_creatinine": auc(s["aki"], s["pre"]),
        "auc_2plus_creatinine_ratio": auc(s["aki_2plus"], s["ratio"]),
    }
    p = s[s["has_pair"]]
    xt = pd.crosstab(p["registry_stage"].map(lambda v: "missing stage" if v == -1 else ("no AKI" if v == 0 else "stage {}".format(v))),
                     p["kdigo_stage"].map(lambda v: "no AKI" if v == 0 else "stage {}".format(int(v))),
                     margins=True, margins_name="Total")
    xt.index.name, xt.columns.name = "registry", "KDIGO from pre/post-op pair"
    xt.to_csv(os.path.join(out_dir, "kdigo_vs_registry_{}.csv".format(name)))
    print("\n=== {} ===\n{}".format(name, xt.to_string()))
    return row


def by_group(name, s):
    rows = []
    for lab, g in [("AKI", s[s["aki"] == 1]), ("No AKI", s[s["aki"] == 0])]:
        r = {"sample": name, "group": lab, "n": len(g)}
        for v, col in [("preop", "pre"), ("postop", "post"), ("rise", "rise"), ("ratio", "ratio")]:
            q = g[col].quantile([0.25, 0.5, 0.75])
            r[v] = "{:.2f} ({:.2f}, {:.2f})".format(q[0.5], q[0.25], q[0.75]) if g[col].notnull().any() else ""
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platforms", nargs="+", default=["prot", "metab", "ngh"], choices=["prot", "metab", "ngh"])
    ap.add_argument("--units", default="auto", choices=["auto", "umol", "mgdl"])
    ap.add_argument("--out", default=output_path("creatinine_leakage"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    describe_creatinine_file(args.out)
    pat = cohort_table(args.units)

    samples = {"cohort": set(pat["studyid"])}
    for p in args.platforms:
        samples.update(model_samples(p))

    rows, groups = [], []
    for name, ids in samples.items():
        s = pat[pat["studyid"].isin(ids)]
        missing = len(ids - set(pat["studyid"]))
        if missing:
            print("[WARN] {}: {} model-sample ids not in the outcomes file.".format(name, missing))
        rows.append(summarise(name, s, args.out))
        groups += by_group(name, s)

    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(args.out, "kdigo_summary.csv"), index=False)
    pd.DataFrame(groups).to_csv(os.path.join(args.out, "creatinine_by_group.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n--- Summary (cases/controls meeting KDIGO from their own pre/post-op pair) ---")
    print(summ.set_index("sample").T.to_string())
    print("\nWritten to {}".format(args.out))


if __name__ == "__main__":
    main()
