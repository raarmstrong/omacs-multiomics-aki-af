# --------------------------------------------------------------------------------------------------
# scripts/06_sensitivity/bypass_descriptives.py
#
# Bypass and cardioplegia variables in the AKI analysis sample.
#
# Reads:  CLINICALDIR/omacs_database.xlsx (or CPB_FILE), bypass_adjustment/kidneyinj/analysis_sample.csv
# Writes: bypass_descriptives/
# Step:   bypass_descriptives (run_all.py)
# --------------------------------------------------------------------------------------------------

"""
Analyse cardiopulmonary bypass (CPB) / cardioplegia-related fields for a
subset of patients identified by studyid.

Setup
    Put the data directory in a .env file (current dir, script dir or a parent):
        CLINICALDIR=/path/to/clinical/data
    An environment variable already set in the shell takes precedence.

Command line
    python bypass_descriptives.py --ids-file my_ids.txt            # subset from a file
    python bypass_descriptives.py --ids <studyid>,<studyid>         # subset inline
    python bypass_descriptives.py --ids-file my_ids.txt --compare-rest --out results/
    python bypass_descriptives.py                                  # whole dataset
    Add --file NAME if CLINICALDIR contains more than one data file, and
    --sheet NAME if an Excel workbook has several sheets (needs openpyxl).

In a notebook
    from bypass_descriptives import load_data, analyse_cpb, print_report
    df = load_data()                       # reads CLINICALDIR from .env (.xlsx supported)
    res = analyse_cpb(df, ids=[...], compare_rest=True)
    print_report(res)

    res["continuous"]   # DataFrame of summary stats
    res["categorical"]  # dict of frequency tables
    res["checks"]       # DataFrame of data-quality flags
    res["flagged_ids"]  # dict: check name -> list of studyids
    res["subset"]       # the filtered rows (CPB columns only)

Notes
- The field lists are in CONFIG below.
- Missing columns are skipped (and reported).
"""

import argparse
import datetime as dt
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
ID_COL = "studyid"

# Categorical / coded fields -> frequency tables (including missing)
# Coding in the OMACS database:
#   pump            "On pump" / "Off pump"
#   cpb_temp        "Cold" / "Warm"  (cardioplegia temperature)
#   cpb_mode        "Antegrade" / "Retrograde and antegrade"  (cardioplegia delivery route)
#   cpb_timing      "Intermittent" / "Continuous"             (cardioplegia delivery timing)
#   myocardial_prot "Blood" / "Crystalloid" / "Other"         (cardioplegia type)
CATEGORICAL = [
    "optype_cabg_oth", "num_corart", "pump", "cpb_temp", "cpb_mode", "cpb_timing",
    "myocardial_prot", "cellsaver", "txacid", "txacid_unit",
    "actfactvii", "stud1_opcs1", "stud1_opcs2", "stud1_opcs3",
]

# Numeric fields -> summary statistics
CONTINUOUS = [
    "cpb_time", "xc_time",
    "txacid_vol", "cellsaver_vol",
    "rbc_intraop", "ffp_intraop", "platelets_intraop", "cryo_intraop",
    "pump_vol",
]

# Clock-time fields stored as "HH:MM" text (not durations)
TIME_OF_DAY = ["knife_skin"]

# Fields whose completeness is tabulated by data source and operation year
COMPLETENESS_FIELDS = [
    "pump", "cpb_time", "xc_time", "cpb_temp", "cpb_mode", "cpb_timing",
    "myocardial_prot", "knife_skin", "txacid", "cellsaver",
]
SOURCE_COL = "datasource"
YEAR_COL = "op_year"

# Values of `pump` that mean on-pump. If None, 1 / "yes" / "on" / "on-pump" / True are treated as on-pump.
PUMP_ON_VALUES = None

# Plausibility ranges for flagging (min, max)
PLAUSIBLE = {
    "cpb_time": (10, 600),   # minutes
    "xc_time": (5, 500),     # minutes
}

MAX_CATEGORIES_SHOWN = 25


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _present(df, cols):
    have = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    return have, missing


def _numeric(s):
    return pd.to_numeric(s, errors="coerce")


def _on_pump_mask(s):
    """Boolean Series: True = on-pump, False = off-pump, NaN = unknown."""
    if PUMP_ON_VALUES is not None:
        on = set(PUMP_ON_VALUES)
        out = s.isin(on).astype(object)
        out[s.isna()] = np.nan
        return out
    str_vals = s.astype(str).str.strip().str.lower()
    on_tokens = {"1", "1.0", "yes", "y", "true", "on", "on-pump", "on pump", "onpump"}
    off_tokens = {"0", "0.0", "no", "n", "false", "off", "off-pump", "off pump", "offpump"}
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[str_vals.isin(on_tokens)] = True
    out[str_vals.isin(off_tokens)] = False
    return out


_HHMM = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?")


def _to_hours(v):
    """Clock time -> hours since midnight. Handles 'HH:MM', 'HH:MM:SS', Excel
    time cells (datetime.time), datetimes and Excel day-fractions (0-1)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return np.nan
    if isinstance(v, dt.datetime):
        v = v.time()
    if isinstance(v, dt.time):
        return v.hour + v.minute / 60 + v.second / 3600
    if isinstance(v, (int, float, np.number)):
        return float(v) * 24 if 0 <= v < 1 else np.nan
    m = _HHMM.match(str(v))
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if h < 24 and mi < 60 and se < 60:
            return h + mi / 60 + se / 3600
    return np.nan


def _cont_summary(s):
    x = _numeric(s)
    n_total = len(s)
    x_nonnull = x.dropna()
    return {
        "n_total": n_total,
        "n_valid": int(x_nonnull.size),
        "n_missing": int(n_total - x_nonnull.size),
        "pct_missing": round(100 * (n_total - x_nonnull.size) / n_total, 1) if n_total else np.nan,
        "mean": x_nonnull.mean(),
        "sd": x_nonnull.std(),
        "median": x_nonnull.median(),
        "q1": x_nonnull.quantile(0.25),
        "q3": x_nonnull.quantile(0.75),
        "min": x_nonnull.min(),
        "max": x_nonnull.max(),
        "n_zero": int((x_nonnull == 0).sum()),
        "n_non_numeric": int(s.notna().sum() - x.notna().sum()),
    }


def _freq(s):
    vc = s.value_counts(dropna=False)
    out = vc.rename("n").to_frame()
    out["pct"] = (100 * out["n"] / out["n"].sum()).round(1)
    out.index = out.index.map(lambda v: "<missing>" if pd.isna(v) else v)
    out.index.name = s.name
    return out.head(MAX_CATEGORIES_SHOWN)


def _op_duration_minutes(start, end):
    """Operation duration from stud1_opstart / stud1_opend if parseable as datetimes."""
    both_dt = (pd.api.types.is_datetime64_any_dtype(start)
               and pd.api.types.is_datetime64_any_dtype(end))
    if not both_dt:
        # Excel stores clock times as datetime.time; text as "HH:MM"
        sh, eh = start.map(_to_hours).astype(float), end.map(_to_hours).astype(float)
        if sh.notna().any() and eh.notna().any():
            d = (eh - sh) * 60
            return d.where(d >= 0, d + 24 * 60)  # crossed midnight
    s = pd.to_datetime(start, errors="coerce")
    e = pd.to_datetime(end, errors="coerce")
    return (e - s).dt.total_seconds() / 60


# --------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------
def analyse_cpb(df, ids, id_col=ID_COL, compare_rest=False):
    out = {"notes": []}

    if id_col not in df.columns:
        raise KeyError(f"'{id_col}' not found in dataframe")

    ids = pd.Series(list(ids)).drop_duplicates()
    sub = df[df[id_col].isin(ids)].copy()

    # --- ID matching report
    found = set(sub[id_col])
    not_found = [i for i in ids if i not in found]
    dup_ids = sub[id_col][sub[id_col].duplicated()].unique().tolist()
    out["id_summary"] = {
        "n_ids_requested": int(len(ids)),
        "n_ids_found": int(len(found)),
        "n_rows": int(len(sub)),
        "ids_not_found": not_found,
        "ids_with_multiple_rows": dup_ids,
    }
    if dup_ids:
        out["notes"].append(
            f"{len(dup_ids)} studyid(s) have >1 row (e.g. repeat operations?). "
            "All rows are included in the stats below."
        )
    if sub.empty:
        out["notes"].append("No matching rows - nothing to analyse.")
        return out

    # --- column availability
    all_cols = list(dict.fromkeys(CATEGORICAL + CONTINUOUS +
                                  ["stud1_opstart", "stud1_opend", "pump"]))
    _, missing_cols = _present(df, all_cols)
    if missing_cols:
        out["notes"].append(f"Columns not in dataframe (skipped): {missing_cols}")

    # --- continuous summaries
    cont_cols, _ = _present(sub, CONTINUOUS)
    cont = pd.DataFrame({c: _cont_summary(sub[c]) for c in cont_cols}).T
    out["continuous"] = cont

    # examples of non-numeric entries in numeric fields (e.g. text stored in cpb_time)
    ex = {}
    for c in cont_cols:
        bad = sub[c][sub[c].notna() & _numeric(sub[c]).isna()]
        if len(bad):
            ex[c] = bad.astype(str).value_counts().head(10).to_dict()
    out["non_numeric_examples"] = ex

    # time-of-day fields
    tod = {}
    for c in TIME_OF_DAY:
        if c in sub:
            hrs = sub[c].map(_to_hours).astype(float)
            tod[c] = {
                "n_valid": int(hrs.notna().sum()),
                "n_missing": int(sub[c].isna().sum()),
                "n_unparseable": int((sub[c].notna() & hrs.isna()).sum()),
                "median_hour": hrs.median(),
                "earliest": hrs.min(), "latest": hrs.max(),
                "pct_before_08": round(100 * (hrs < 8).mean(), 1) if hrs.notna().any() else np.nan,
            }
    if tod:
        out["time_of_day"] = pd.DataFrame(tod).T

    # tranexamic acid dose: volume is only meaningful within a unit
    if {"txacid_vol", "txacid_unit"} <= set(sub.columns):
        tv = sub.assign(_v=_numeric(sub["txacid_vol"]))
        out["txacid_by_unit"] = (
            tv.groupby(tv["txacid_unit"].fillna("<missing>"))["_v"]
            .agg(n="count", median="median", q1=lambda x: x.quantile(.25),
                 q3=lambda x: x.quantile(.75), min="min", max="max")
        )

    # completeness by data source / operation year (operative fields are only
    # collected for some sources, so blank != off-pump)
    comp_cols, _ = _present(sub, COMPLETENESS_FIELDS)
    for key, name in [(SOURCE_COL, "completeness_by_source"), (YEAR_COL, "completeness_by_year")]:
        if key in sub.columns and comp_cols:
            g = sub.groupby(sub[key].fillna("<missing>"))
            tab = g[comp_cols].agg(lambda x: round(100 * x.notna().mean(), 1))
            tab.insert(0, "n", g.size())
            out[name] = tab

    # --- categorical frequencies
    cat_cols, _ = _present(sub, CATEGORICAL)
    out["categorical"] = {c: _freq(sub[c]) for c in cat_cols}

    # --- derived variables
    derived = pd.DataFrame(index=sub.index)
    if "pump" in sub:
        derived["on_pump"] = _on_pump_mask(sub["pump"])
    if "cpb_time" in sub:
        derived["cpb_time_num"] = _numeric(sub["cpb_time"])
    if "xc_time" in sub:
        derived["xc_time_num"] = _numeric(sub["xc_time"])
    if {"cpb_time_num", "xc_time_num"} <= set(derived):
        derived["cpb_minus_xc"] = derived["cpb_time_num"] - derived["xc_time_num"]
        derived["xc_to_cpb_ratio"] = derived["xc_time_num"] / derived["cpb_time_num"].replace(0, np.nan)
    if {"stud1_opstart", "stud1_opend"} <= set(sub.columns):
        derived["op_duration_min"] = _op_duration_minutes(sub["stud1_opstart"], sub["stud1_opend"])
    if "myocardial_prot" in sub:
        derived["cardioplegia_recorded"] = sub["myocardial_prot"].notna()
    out["derived"] = derived

    der_cols = [c for c in ["cpb_minus_xc", "xc_to_cpb_ratio", "op_duration_min"] if c in derived]
    if der_cols:
        out["derived_summary"] = pd.DataFrame({c: _cont_summary(derived[c]) for c in der_cols}).T

    # --- CPB metrics split by on/off-pump and by myocardial protection / mode / timing
    strat = {}
    if "on_pump" in derived:
        strat["on_pump"] = derived["on_pump"]
    for c in ["myocardial_prot", "cpb_mode", "cpb_timing", "cpb_temp", "optype_cabg_oth"]:
        if c in sub:
            strat[c] = sub[c]
    metrics = [c for c in ["cpb_time", "xc_time"] if c in sub]
    out["by_group"] = {}
    for gname, g in strat.items():
        rows = []
        for lvl, idx in g.fillna("<missing>").groupby(g.fillna("<missing>")).groups.items():
            row = {"level": lvl, "n": len(idx)}
            for m in metrics:
                x = _numeric(sub.loc[idx, m]).dropna()
                row[f"{m}_n"] = int(x.size)
                row[f"{m}_median"] = x.median()
                row[f"{m}_iqr"] = (f"{x.quantile(.25):.0f}-{x.quantile(.75):.0f}"
                                   if x.size else "")
            rows.append(row)
        out["by_group"][gname] = pd.DataFrame(rows).set_index("level")

    # cross-tab pump x myocardial protection
    if "on_pump" in derived and "myocardial_prot" in sub:
        out["xtab_pump_by_myoprot"] = pd.crosstab(
            derived["on_pump"].fillna("<missing>"),
            sub["myocardial_prot"].fillna("<missing>"),
            margins=True,
        )

    if "on_pump" in derived:
        out["xtab_pump_by_cardioplegia_detail"] = {
            c: pd.crosstab(derived["on_pump"].fillna("<missing>"),
                           sub[c].fillna("<missing>"), margins=True)
            for c in ["cpb_temp", "cpb_mode", "cpb_timing"] if c in sub
        }

    # --- data-quality checks -> flagged ids
    flags = {}

    def flag(name, mask):
        mask = mask.fillna(False).astype(bool)
        flags[name] = sub.loc[mask, id_col].tolist()

    if "on_pump" in derived and "cpb_time_num" in derived:
        on = derived["on_pump"] == True   # noqa: E712
        off = derived["on_pump"] == False  # noqa: E712
        flag("on-pump but cpb_time missing/zero",
             on & (derived["cpb_time_num"].isna() | (derived["cpb_time_num"] == 0)))
        flag("off-pump but cpb_time > 0 (possible conversion / miscoding)",
             off & (derived["cpb_time_num"] > 0))
        flag("pump status unknown but cpb_time > 0",
             derived["on_pump"].isna() & (derived["cpb_time_num"] > 0))
    if "on_pump" in derived and "myocardial_prot" in sub:
        on = derived["on_pump"] == True   # noqa: E712
        off = derived["on_pump"] == False  # noqa: E712
        flag("on-pump but myocardial_prot missing", on & sub["myocardial_prot"].isna())
        flag("off-pump but myocardial_prot recorded", off & sub["myocardial_prot"].notna())
    if "cpb_minus_xc" in derived:
        flag("cross-clamp time > cpb time", derived["cpb_minus_xc"] < 0)
    for col, (lo, hi) in PLAUSIBLE.items():
        if col in sub:
            x = _numeric(sub[col])
            flag(f"{col} outside plausible range [{lo}, {hi}] (excluding 0/missing)",
                 x.notna() & (x != 0) & ((x < lo) | (x > hi)))
    if "op_duration_min" in derived and "cpb_time_num" in derived:
        flag("cpb_time > operation duration",
             derived["cpb_time_num"] > derived["op_duration_min"])
    if "on_pump" in derived:
        off = derived["on_pump"] == False  # noqa: E712
        for c in ["cpb_temp", "cpb_mode", "cpb_timing"]:
            if c in sub:
                flag(f"off-pump but {c} recorded", off & sub[c].notna())
        for c in ["cpb_mode", "cpb_timing", "cpb_temp"]:
            if c in sub:
                on = derived["on_pump"] == True  # noqa: E712
                flag(f"on-pump but {c} missing (cardioplegia details incomplete)",
                     on & sub[c].isna())
    for col in CONTINUOUS:
        if col in sub:
            x = _numeric(sub[col])
            flag(f"{col} negative", x < 0)
            flag(f"{col} non-numeric text", sub[col].notna() & x.isna())

    out["flagged_ids"] = {k: v for k, v in flags.items() if v}
    out["checks"] = pd.DataFrame(
        [{"check": k, "n_flagged": len(v)} for k, v in flags.items()]
    ).set_index("check")

    # --- optional comparison: subset vs rest of the dataset
    if compare_rest:
        rest = df[~df[id_col].isin(ids)]
        comp = {}
        for c in cont_cols:
            a, b = _numeric(sub[c]).dropna(), _numeric(rest[c]).dropna()
            comp[c] = {
                "subset_n": a.size, "subset_median": a.median(),
                "subset_iqr": f"{a.quantile(.25):.1f}-{a.quantile(.75):.1f}" if a.size else "",
                "rest_n": b.size, "rest_median": b.median(),
                "rest_iqr": f"{b.quantile(.25):.1f}-{b.quantile(.75):.1f}" if b.size else "",
            }
            try:  # optional Mann-Whitney if scipy is available
                from scipy.stats import mannwhitneyu
                if a.size > 1 and b.size > 1:
                    comp[c]["mannwhitney_p"] = mannwhitneyu(a, b).pvalue
            except ImportError:
                pass
        out["subset_vs_rest"] = pd.DataFrame(comp).T

    out["subset"] = sub[[c for c in [id_col] + all_cols if c in sub.columns]]
    return out


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def print_report(res):
    pd.set_option("display.width", 200, "display.max_columns", 50,
                  "display.float_format", lambda v: f"{v:,.2f}")

    def h(t):
        print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)

    h("ID MATCHING")
    for k, v in res["id_summary"].items():
        if isinstance(v, list):  # studyids go to id_matching.csv, not the log
            k, v = f"n_{k}", len(v)
        print(f"{k}: {v}")
    for n in res["notes"]:
        print("NOTE:", n)
    if "continuous" not in res:
        return

    h("CONTINUOUS FIELDS")
    print(res["continuous"])
    if res.get("non_numeric_examples"):
        print("\nNon-numeric entries found (value: count):")
        for c, d in res["non_numeric_examples"].items():
            print(f"  {c}: {d}")
    if "time_of_day" in res:
        h("TIME-OF-DAY FIELDS (hours)")
        print(res["time_of_day"])
    if "txacid_by_unit" in res:
        h("TRANEXAMIC ACID VOLUME BY UNIT")
        print(res["txacid_by_unit"])
    for k, t in [("completeness_by_source", "COMPLETENESS (% non-missing) BY DATA SOURCE"),
                 ("completeness_by_year", "COMPLETENESS (% non-missing) BY OPERATION YEAR")]:
        if k in res:
            h(t)
            print(res[k])
    if "derived_summary" in res:
        h("DERIVED (cpb - cross-clamp, xc/cpb ratio, operation duration)")
        print(res["derived_summary"])

    h("CATEGORICAL FIELDS")
    for c, t in res["categorical"].items():
        print(f"\n--- {c} ---")
        print(t)

    h("CPB METRICS BY GROUP")
    for g, t in res["by_group"].items():
        print(f"\n--- by {g} ---")
        print(t)
    if "xtab_pump_by_myoprot" in res:
        print("\n--- on_pump x myocardial_prot ---")
        print(res["xtab_pump_by_myoprot"])

    for c, t in res.get("xtab_pump_by_cardioplegia_detail", {}).items():
        print(f"\n--- on_pump x {c} ---")
        print(t)

    h("DATA-QUALITY CHECKS")
    print(res["checks"] if len(res["checks"]) else "none run")
    for k, ids in res["flagged_ids"].items():
        print(f"\n{k}  (n={len(ids)}; studyids in flagged_ids.csv)")

    if "subset_vs_rest" in res:
        h("SUBSET vs REST OF DATASET")
        print(res["subset_vs_rest"])



# --------------------------------------------------------------------------
# data loading (directory comes from CLINICALDIR in .env)
# --------------------------------------------------------------------------
DATA_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".dta"}


def _load_env_file():
    """Load CLINICALDIR (and anything else) from the nearest .env file.
    Variables already set in the environment are not overwritten."""
    try:
        from dotenv import find_dotenv, load_dotenv
        path = find_dotenv(usecwd=True) or find_dotenv()
        if path:
            load_dotenv(path)
            return path
    except ImportError:
        pass
    # minimal fallback parser if python-dotenv isn't installed
    starts = [Path.cwd(), Path(__file__).resolve().parent]
    for start in starts:
        for d in [start, *start.parents]:
            f = d / ".env"
            if f.is_file():
                for line in f.read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip().removeprefix("export ").strip()
                    os.environ.setdefault(k, v.strip().strip("\"'"))
                return str(f)
    return None


def get_clinical_dir():
    _load_env_file()
    d = os.environ.get("CLINICALDIR")
    if not d:
        raise SystemExit("CLINICALDIR is not set. Add CLINICALDIR=/path/to/data to .env.")
    d = Path(".").expanduser()
    if not d.is_dir():
        raise SystemExit(f"CLINICALDIR does not exist or is not a directory: {d}")
    return d


def _read_excel(f, sheet=None):
    """Read one sheet. If no sheet is named and the workbook has several, use the
    only sheet that has a studyid column."""
    try:
        xl = pd.ExcelFile(f)
    except ImportError:
        raise SystemExit("Reading Excel files needs openpyxl (for .xlsx) - pip install openpyxl")
    if sheet is None:
        names = xl.sheet_names
        if len(names) == 1:
            sheet = names[0]
        else:
            with_id = [n for n in names
                       if ID_COL in xl.parse(n, nrows=0).columns.astype(str).str.strip().str.lower()]
            if len(with_id) != 1:
                raise SystemExit(
                    f"{f.name} has sheets {names}; {len(with_id)} contain '{ID_COL}'. "
                    "Pass --sheet NAME.")
            sheet = with_id[0]
    print(f"Reading sheet '{sheet}' from {f.name} (large workbooks can take a minute)...")
    df = xl.parse(sheet)
    df.columns = df.columns.astype(str).str.strip()
    return df


def load_data(filename=None, sheet=None):
    """Read the dataset from CLINICALDIR. If filename is None and the directory
    holds exactly one data file, that file is used."""
    d = get_clinical_dir()
    if filename:
        f = d / filename
        if not f.is_file():
            raise SystemExit(f"File not found: {f}")
    else:
        cands = sorted(p for p in d.iterdir()
                       if p.suffix.lower() in DATA_SUFFIXES
                       and not p.name.startswith(("~$", ".")))  # skip Excel lock files
        if len(cands) != 1:
            listing = "\n  ".join(p.name for p in cands) or "(none)"
            raise SystemExit(
                f"Expected exactly one data file in {d}, found {len(cands)}:\n  {listing}\n"
                "Pass --file NAME (or load_data('NAME')) to choose one."
            )
        f = cands[0]
    suf = f.suffix.lower()
    if suf in {".csv", ".txt"}:
        df = pd.read_csv(f, low_memory=False)
    elif suf == ".tsv":
        df = pd.read_csv(f, sep="\t", low_memory=False)
    elif suf in {".xlsx", ".xls"}:
        df = _read_excel(f, sheet)
    elif suf == ".parquet":
        df = pd.read_parquet(f)
    else:
        df = pd.read_stata(f)
    print(f"Loaded {f.name}: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    return df


def _read_ids(ids_arg, ids_file, id_col, df):
    vals = []
    if ids_arg:
        vals += [v.strip() for v in ids_arg.split(",") if v.strip()]
    if ids_file:
        f = Path(ids_file).expanduser()
        if not f.is_file():
            raise SystemExit(f"IDs file not found: {f}")
        rows = [re.split(r"[,\t;]", ln.strip().lstrip("\ufeff"))
                for ln in f.read_text().splitlines() if ln.strip()]
        col = 0
        head = [c.strip().strip('"').lower() for c in rows[0]] if rows else []
        if id_col.lower() in head:  # file has a header row
            col = head.index(id_col.lower())
            rows = rows[1:]
        vals += [r[col].strip().strip('"') for r in rows if len(r) > col and r[col].strip()]
    if not vals:
        return None
    ids = pd.Series(vals)
    if pd.api.types.is_numeric_dtype(df[id_col]):
        ids = pd.to_numeric(ids, errors="coerce").dropna()
        if pd.api.types.is_integer_dtype(df[id_col]):
            ids = ids.astype(int)
    return ids.tolist()


def save_results(res, outdir):
    """Write every table in the result dict to CSV files in outdir."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / f"{k}.csv")
        elif isinstance(v, dict) and v and all(isinstance(t, pd.DataFrame) for t in v.values()):
            for name, t in v.items():
                t.to_csv(out / f"{k}__{name}.csv")
    id_lists = {k: v for k, v in res.get("id_summary", {}).items() if isinstance(v, list)}
    pd.DataFrame([(k, i) for k, ids in id_lists.items() for i in ids],
                 columns=["check", ID_COL]).to_csv(out / "id_matching.csv", index=False)
    flagged = res.get("flagged_ids", {})
    if flagged:
        rows = [(chk, i) for chk, ids in flagged.items() for i in ids]
        pd.DataFrame(rows, columns=["check", ID_COL]).to_csv(out / "flagged_ids.csv", index=False)
    print(f"Tables written to {out.resolve()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyse CPB / cardioplegia fields for a subset of studyids.")
    ap.add_argument("--ids", help="comma-separated studyids")
    ap.add_argument("--ids-file", help="text/CSV file of studyids (one per line, or a studyid column)")
    ap.add_argument("--file", help="data file name inside CLINICALDIR (if more than one)")
    ap.add_argument("--sheet", help="Excel sheet name (default: the only sheet with a studyid column)")
    ap.add_argument("--id-col", default=ID_COL)
    ap.add_argument("--compare-rest", action="store_true", help="compare subset with the rest of the dataset")
    ap.add_argument("--out", help="directory to write result tables as CSV")
    a = ap.parse_args(argv)

    df = load_data(a.file, a.sheet)
    if a.id_col not in df.columns:
        raise SystemExit(f"'{a.id_col}' not found in data columns")
    ids = _read_ids(a.ids, a.ids_file, a.id_col, df)
    if ids is None:
        print("No IDs given - analysing the whole dataset.")
        ids = df[a.id_col].dropna().unique().tolist()
        a.compare_rest = False
    res = analyse_cpb(df, ids, id_col=a.id_col, compare_rest=a.compare_rest)
    print_report(res)
    if a.out:
        save_results(res, a.out)


if __name__ == "__main__":
    main()