#!/usr/bin/env python3
# --------------------------------------------------------------------------------------------------
# scripts/02_cohort/participant_flow.py
#
# Participant flow and omic availability (Figure 1): samples and features before and after QC for each
# platform, and the 230-patient cohort sheet used by Table 1.
#
# Reads:  OMACS database and sample files (CLINICALDIR); pre- and post-QC omic data (WORKINGDIR, METABOPREP_OLINK, NGHDIR)
# Writes: participant_flow/ (includes patient-level files)
# Step:   participant_flow (run_all.py)
# --------------------------------------------------------------------------------------------------

"""
participant_flow.py

Generates:
1. omacs_omics_master_sheet.csv:
   A participant-level master dataset (one row per studyid) indicating exactly
   which omic datasets and timepoints they have (Metabolon, Nightingale, Proteomics,
   combinations, paired delta), along with clinical outcomes.

2. flow_diagram_summary_counts.csv:
   A structured summary table of counts and percentages for all single omics,
   pairwise intersections, 3-way intersection, and mutually exclusive partitions,
   cross-tabulated with clinical outcomes (AKI, AF, Delirium, Death).

3. flow_diagram_report.txt:
   A text report and ASCII flow diagram of the counts for Figure 1.

4. flow_diagram_overlap.png:
   A visual plot of omics platform availability and overlap.
"""

import os
import sys
import argparse
from collections import Counter
import pandas as pd
import numpy as np


def parse_env_file(filepath=".env"):
    """Loads environment variables from .env using python-dotenv or fallback parser."""
    if not os.path.exists(filepath):
        print(f"[INFO] .env file not found at '{filepath}'. Reading existing system environment variables.")
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(filepath)
        print(f"[INFO] Loaded environment variables from {filepath} via python-dotenv.")
    except ImportError:
        print(f"[INFO] python-dotenv not installed; using built-in parser for {filepath}.")
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k not in os.environ:
                    os.environ[k] = v


def clean_studyid(val):
    """Standardizes studyid to a stripped string without floating point '.0'."""
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s if s else None


def normalize_timepoint(tp):
    """Normalizes timepoint strings to standard labels: 'bl', '2hr', '24hr', etc."""
    if pd.isna(tp) or tp is None:
        return None
    s = str(tp).strip().lower()
    if any(k in s for k in ["bl", "pre", "0hr", "time_0", "base", "preop", "pre-op"]):
        return "bl"
    elif any(k in s for k in ["24hr", "24_hr", "24h", "post_24hr", "postop_24hr", "post-op 24hr", "24"]):
        return "24hr"
    elif any(k in s for k in ["2hr", "2_hr", "2h", "post_2hr", "postop_2hr", "post-op 2hr", "2"]):
        return "2hr"
    elif "post" in s:
        return "post"
    return s


def load_metabolon_data(working_dir, metabolon_dir, data_dir, clinical_dir):
    """
    Loads both Pre-QC (input/samples.tsv) and Post-QC (metabolon_data.tsv) Metabolon data.
    Tracks sample counts, participant counts, and QC exclusions.
    """
    import re

    # 1. Look for Pre-QC input samples.tsv
    pre_qc_candidates = [
        os.path.join(working_dir, "input/samples.tsv"),
        os.path.join(metabolon_dir, "input/samples.tsv"),
    ]

    pre_qc_path = next((p for p in pre_qc_candidates if os.path.exists(p)), None)
    pre_qc_df = pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION", "sample_id", "CLIENT_IDENTIFIER"])

    if pre_qc_path:
        print(f"[INFO] Loading Pre-QC Metabolon samples from: {pre_qc_path}")
        raw_pre = pd.read_csv(pre_qc_path, sep="\t", low_memory=False)
        print(f"  -> Raw Pre-QC sample records: {len(raw_pre)}")

        # Link to studyid via sample_barcodes.xlsx if available
        clin_samples_file = os.path.join(clinical_dir, "sample_barcodes.xlsx")
        barcode_to_id = {}
        if os.path.exists(clin_samples_file):
            try:
                clin_samples_df = load_excel_safe(clin_samples_file)
                serum_cols = [col for col in clin_samples_df.columns if re.match(r"^serum_bc[1-6]_[02]$", str(col))]
                id_col_c = next((c for c in ["studyid", "study_id", "STUDYID"] if c in clin_samples_df.columns), "studyid")
                for _, r in clin_samples_df.iterrows():
                    sid = clean_studyid(r[id_col_c])
                    if not sid:
                        continue
                    for scol in serum_cols:
                        bc = clean_studyid(r[scol])
                        if bc:
                            barcode_to_id[bc] = sid
            except Exception as e:
                print(f"[WARNING] Could not parse clinical sample barcodes from {clin_samples_file}: {e}")

        # Map CLIENT_IDENTIFIER or sample_id to studyid
        studyids = []
        tps = []
        for _, row in raw_pre.iterrows():
            cid = clean_studyid(row.get("CLIENT_IDENTIFIER"))
            sid = barcode_to_id.get(cid)
            if not sid:
                sid = clean_studyid(row.get("SUBJECT_OR_ANIMAL_ID"))
            if not sid:
                sid = clean_studyid(row.get("studyid"))
            studyids.append(sid)
            tp = row.get("SAMPLE_DESCRIPTION")
            tps.append(normalize_timepoint(tp) if pd.notna(tp) else "bl")

        raw_pre["studyid"] = studyids
        raw_pre["SAMPLE_DESCRIPTION"] = tps
        pre_qc_df = raw_pre.dropna(subset=["studyid"]).copy()
        print(f"  -> Pre-QC Metabolon mapped: {len(raw_pre)} records ({pre_qc_df['studyid'].nunique()} unique participants).")
    else:
        print(f"[INFO] Pre-QC input samples.tsv not found in: {pre_qc_candidates[:2]}")

    # 2. Look for Post-QC metabolon_data.tsv
    post_qc_candidates = [
        os.path.join(working_dir, "metabolon_data.tsv"),
        os.path.join(metabolon_dir, "metabolon_data.tsv"),
        os.path.join(data_dir, "metabolon_data.tsv"),
        os.path.join(".", "metabolon_data.tsv"),
    ]
    post_qc_path = next((p for p in post_qc_candidates if os.path.exists(p)), None)

    if not post_qc_path:
        print(f"[WARNING] Post-QC file metabolon_data.tsv not found in: {post_qc_candidates}")
        return pre_qc_df, pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])

    print(f"[INFO] Loading Post-QC Metabolon data from: {post_qc_path}")
    df = pd.read_csv(post_qc_path, sep="\t", low_memory=False)
    id_col = next((c for c in ["studyid", "study_id", "STUDYID"] if c in df.columns), None)
    tp_col = next((c for c in ["SAMPLE_DESCRIPTION", "time_point", "timepoint", "SAMPLE_TYPE"] if c in df.columns), None)

    if not id_col:
        print("[ERROR] Could not find studyid column in Post-QC Metabolon file.")
        return pre_qc_df, pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])

    post_qc_df = pd.DataFrame()
    post_qc_df["studyid"] = df[id_col].apply(clean_studyid)
    if tp_col:
        post_qc_df["SAMPLE_DESCRIPTION"] = df[tp_col].apply(normalize_timepoint)
    else:
        post_qc_df["SAMPLE_DESCRIPTION"] = "bl"

    post_qc_df = post_qc_df.dropna(subset=["studyid"]).drop_duplicates()
    print(f"  -> Post-QC Metabolon: {len(post_qc_df)} sample records across {post_qc_df['studyid'].nunique()} unique participants.")

    return pre_qc_df, post_qc_df


def load_nightingale_data(ngh_dir, working_dir, data_dir):
    """
    Loads both Pre-QC and Post-QC Nightingale (NMR) data.
    """
    import glob

    ngh_parent = os.path.dirname(ngh_dir.rstrip("/")) if ngh_dir else ""
    key_candidates = [
        os.path.join(ngh_dir, "nightingale_sample_key.csv"),
        os.path.join(ngh_parent, "nightingale_sample_key.csv"),
        os.path.join(working_dir, "nightingale_sample_key.csv"),
        os.path.join(data_dir, "ngh/nightingale_sample_key.csv"),
    ]
    key_path = next((p for p in key_candidates if os.path.exists(p)), None)
    key_df = pd.read_csv(key_path) if (key_path and os.path.exists(key_path)) else None
    if key_df is not None:
        print(f"[INFO] Nightingale key file loaded from: {key_path}")

    # 1. Look for Post-QC first so we have it for cross-referencing
    post_candidates = [
        os.path.join(ngh_dir, "qc/data.tsv"),
        os.path.join(ngh_dir, "data.tsv"),
        os.path.join(working_dir, "ngh_data.tsv"),
        os.path.join(data_dir, "ngh/data.tsv"),
    ]
    seen_post = set()
    post_candidates = [p for p in post_candidates if p and p not in seen_post and not seen_post.add(p)]

    post_path = next((p for p in post_candidates if os.path.exists(p)), None)

    def link_ngh(df_path, label):
        if not df_path or not os.path.exists(df_path):
            return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])
        print(f"[INFO] Loading {label} Nightingale data from: {df_path}")
        df = pd.read_csv(df_path, sep="\t", low_memory=False)
        print(f"  -> {label} Raw columns ({len(df)} records): {list(df.columns[:10])}")

        id_col = next((c for c in ["studyid", "study_id", "STUDYID", "SUBJECT_OR_ANIMAL_ID", "CLIENT_IDENTIFIER", "ID"] if c in df.columns), None)
        tp_col = next((c for c in ["SAMPLE_DESCRIPTION", "time_point", "timepoint", "SAMPLE_TYPE", "time", "visit"] if c in df.columns), None)

        if id_col:
            res = pd.DataFrame({
                "studyid": df[id_col].apply(clean_studyid),
                "SAMPLE_DESCRIPTION": df[tp_col].apply(normalize_timepoint) if tp_col else "bl"
            }).dropna(subset=["studyid"]).drop_duplicates()
            res.attrs["raw_sample_count"] = len(df)
            print(f"  -> {label} Nightingale directly mapped: {len(res)} sample records across {res['studyid'].nunique()} unique participants (raw file rows: {len(df)}).")
            return res

        # Fallback: join via sample_id with key_df
        sample_col = next((c for c in ["sample_id", "sampleid", "sample", "SAMPLE_ID"] if c in df.columns), None)
        if sample_col and key_df is not None:
            k = key_df.copy()
            plate_col = next((c for c in ["Plate", "plate", "PLATE"] if c in k.columns), None)
            well_col = next((c for c in ["Well", "well", "WELL"] if c in k.columns), None)
            if plate_col and well_col:
                k["sample_id"] = k[plate_col].astype(str).str.strip() + "_" + k[well_col].astype(str).str.strip()
            elif "sample_id" in k.columns:
                k["sample_id"] = k["sample_id"].astype(str).str.strip()
            else:
                k["sample_id"] = k[k.columns[0]].astype(str).str.strip()

            df_join = df.copy()
            def clean_sid(val):
                s = str(val).strip()
                if "_" in s:
                    parts = s.split("_")
                    if len(parts) >= 2:
                        return f"{parts[0]}_{parts[1]}"
                return s

            df_join["sample_id_clean"] = df_join[sample_col].apply(clean_sid)

            merged = df_join.merge(k, left_on="sample_id_clean", right_on="sample_id", how="left")
            if merged["studyid"].isnull().sum() == len(merged):
                # Try raw un-split merge
                merged = df_join.merge(k, left_on=sample_col, right_on="sample_id", how="left")

            kid_col = next((c for c in ["studyid", "study_id", "STUDYID"] if c in merged.columns), None)
            ktp_col = next((c for c in ["SAMPLE_DESCRIPTION", "time_point", "timepoint"] if c in merged.columns), None)

            if kid_col:
                res = pd.DataFrame({
                    "studyid": merged[kid_col].apply(clean_studyid),
                    "SAMPLE_DESCRIPTION": merged[ktp_col].apply(normalize_timepoint) if ktp_col else "bl"
                }).dropna(subset=["studyid"]).drop_duplicates()
                res.attrs["raw_sample_count"] = len(df)
                print(f"  -> {label} Nightingale mapped via key: {len(res)} sample records across {res['studyid'].nunique()} unique participants (raw file rows: {len(df)}).")
                return res

        print(f"  -> [WARNING] Could not map study IDs in {label} Nightingale ({df_path}).")
        return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])

    post_df = link_ngh(post_path, "Post-QC")

    # 2. Look for Pre-QC input candidates (strictly within Nightingale directories)
    input_dirs = [
        os.path.join(ngh_dir.rstrip("/"), "input") if ngh_dir else "",
        os.path.join(ngh_parent, "input") if ngh_parent else "",
    ]
    pre_candidates = []
    for inp in input_dirs:
        if inp and os.path.exists(inp):
            print(f"[INFO] Nightingale input directory located: {inp}")
            try:
                files = os.listdir(inp)
                print(f"       Files inside: {files}")
                for fn in files:
                    if fn.endswith((".tsv", ".csv", ".txt")):
                        pre_candidates.append(os.path.join(inp, fn))
            except Exception as e:
                print(f"       Could not list directory: {e}")

    pre_candidates.extend([
        os.path.join(ngh_dir, "input/samples.tsv"),
        os.path.join(ngh_dir, "input/data.tsv"),
        os.path.join(ngh_parent, "input/samples.tsv"),
        os.path.join(ngh_parent, "input/data.tsv"),
    ])
    for root in [ngh_dir, ngh_parent]:
        if root and os.path.exists(root):
            pre_candidates.extend(glob.glob(os.path.join(root, "**/input/samples.tsv"), recursive=True))
            pre_candidates.extend(glob.glob(os.path.join(root, "**/input/data.tsv"), recursive=True))

    seen_pre = set()
    pre_candidates = [p for p in pre_candidates if p and p not in seen_pre and not seen_pre.add(p)]

    pre_df = pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])
    for cand in pre_candidates:
        if cand and os.path.exists(cand):
            print(f"[INFO] Found Pre-QC Nightingale candidate file: {cand}")
            res = link_ngh(cand, "Pre-QC")
            if len(res) > 0:
                pre_df = res
                break

    if len(pre_df) == 0 and len(post_df) > 0:
        print("[WARNING] Pre-QC Nightingale file not found: pre-QC counts and QC exclusions are reported as n/a.")
        pre_df = post_df.copy()
        pre_df.attrs["is_fallback"] = True

    return pre_df, post_df


def load_proteomics_data(olink_dir, metaboprep_olink, working_dir, data_dir):
    """
    Loads both Pre-QC and Post-QC Olink Proteomics data.
    """

    def clean_barcode(val):
        if pd.isna(val) or val is None:
            return ""
        s = str(val).strip()
        if s.endswith(".0"):
            s = s[:-2]
        return s

    key_candidates = [
        os.path.join(olink_dir, "olink_sample_key.csv"),
        os.path.join(working_dir, "olink_sample_key.csv"),
        os.path.join(data_dir, "olink/olink_sample_key.csv"),
    ]
    key_path = next((p for p in key_candidates if os.path.exists(p)), None)
    if not key_path:
        print(f"[WARNING] Proteomics key file not found in: {key_candidates}")
        return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"]), pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])

    print(f"[INFO] Loading Proteomics key from: {key_path}")
    key = pd.read_csv(key_path)
    print(f"  -> Proteomics key raw rows: {len(key)}, columns: {list(key.columns)}")
    key = key.dropna(subset=["barcode"]).copy()
    key["barcode_str"] = key["barcode"].apply(clean_barcode)
    print(f"  -> Proteomics key valid barcodes: {len(key)}, unique barcodes: {key['barcode_str'].nunique()}, unique studyid: {key['studyid'].nunique() if 'studyid' in key.columns else 'N/A'}")

    def link_olink(df_path, label):
        if not df_path or not os.path.exists(df_path):
            return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION", "sample_id"])
        print(f"[INFO] Loading {label} Proteomics from: {df_path}")
        df = pd.read_csv(df_path, sep="\t", low_memory=False)
        print(f"  -> {label} Proteomics raw file records: {len(df)}, columns: {list(df.columns[:10])}")
        
        sample_col = next((c for c in ["sample_id", "sampleid", "barcode", "sample"] if c in df.columns), None)
        if not sample_col:
            print(f"  -> [WARNING] No sample_id column found in {df_path}.")
            return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION", "sample_id"])

        df["sample_id_str"] = df[sample_col].apply(clean_barcode)
        merged = df.merge(key, left_on="sample_id_str", right_on="barcode_str", how="left")

        # Integer merge fallback
        if merged["studyid"].isnull().sum() > 0:
            try:
                key_int = key.copy()
                key_int["b_int"] = pd.to_numeric(key_int["barcode_str"], errors="coerce")
                df_int = df.copy()
                df_int["s_int"] = pd.to_numeric(df_int["sample_id_str"], errors="coerce")
                merged_int = df_int.merge(key_int.dropna(subset=["b_int"]), left_on="s_int", right_on="b_int", how="left")
                if merged_int["studyid"].notnull().sum() > merged["studyid"].notnull().sum():
                    merged = merged_int
            except Exception:
                pass

        unmapped = merged[merged["studyid"].isnull()]
        if len(unmapped) > 0:
            print(f"  -> [NOTE] {len(unmapped)} of {len(df)} samples in {label} Proteomics could not be mapped to studyid (e.g. controls/blanks or missing keys).")
        else:
            print(f"  -> [NOTE] All {len(df)} samples in {label} Proteomics successfully mapped to study IDs (0 unmapped).")

        id_col = next((c for c in ["studyid", "study_id", "STUDYID"] if c in merged.columns), None)
        tp_col = next((c for c in ["time_point", "SAMPLE_DESCRIPTION", "timepoint"] if c in merged.columns), None)

        if id_col:
            res = pd.DataFrame()
            res["studyid"] = merged[id_col].apply(clean_studyid)
            res["sample_id"] = merged[sample_col]
            if "PlateID" in merged.columns:
                res["PlateID"] = merged["PlateID"]
            if "WellID" in merged.columns:
                res["WellID"] = merged["WellID"]
            if tp_col:
                res["raw_timepoint"] = merged[tp_col]
                res["SAMPLE_DESCRIPTION"] = merged[tp_col].apply(normalize_timepoint).fillna("bl")
            else:
                res["SAMPLE_DESCRIPTION"] = "bl"

            res_mapped = res.dropna(subset=["studyid"]).copy()
            res_mapped.attrs["raw_sample_count"] = len(df)
            res_unique = res_mapped.drop_duplicates(subset=["studyid", "SAMPLE_DESCRIPTION"])
            
            # Check for replicate samples for the same patient at the same timepoint
            dups = res_mapped[res_mapped.duplicated(subset=["studyid", "SAMPLE_DESCRIPTION"], keep=False)].sort_values(by=["studyid", "SAMPLE_DESCRIPTION", "sample_id"])
            num_rep_samples = len(res_mapped) - len(res_unique)
            if num_rep_samples > 0:
                print(f"\n" + "=" * 85)
                print(f"PROTEOMICS TECHNICAL REPLICATES ({label.upper()}): {len(dups)} samples ({num_rep_samples} replicate pairs) across {dups['studyid'].nunique()} participants")
                print("=" * 85)
                print("Per-sample list (patient-level) is written to proteomics_duplicate_replicates.csv in the output directory.")
                print("=" * 85 + "\n")
                res_mapped.attrs["replicates_df"] = dups
            else:
                print(f"  -> {label} Proteomics: {len(df)} total samples in file -> {len(res_mapped)} mapped to study IDs across {res_mapped['studyid'].nunique()} unique participants.")
            return res_mapped

        return pd.DataFrame(columns=["studyid", "SAMPLE_DESCRIPTION"])

    # 1. Pre-QC input candidates
    pre_candidates = [
        os.path.join(metaboprep_olink, "input/samples.tsv"),
        os.path.join(metaboprep_olink, "input/data.tsv"),
        os.path.join(olink_dir, "input/samples.tsv"),
        os.path.join(olink_dir, "input/data.tsv"),
    ]

    pre_path = next((p for p in pre_candidates if os.path.exists(p)), None)
    pre_df = link_olink(pre_path, "Pre-QC")

    # 2. Post-QC candidates
    post_candidates = [
        os.path.join(metaboprep_olink, "qc/data.tsv"),
        os.path.join(metaboprep_olink, "data.tsv"),
        os.path.join(olink_dir, "qc/data.tsv"),
        os.path.join(working_dir, "olink_data.tsv"),
        os.path.join(data_dir, "olink/qc/data.tsv"),
    ]
    post_path = next((p for p in post_candidates if os.path.exists(p)), None)
    post_df = link_olink(post_path, "Post-QC")

    if len(pre_df) == 0 and len(post_df) > 0:
        pre_df = post_df.copy()

    # Identify exact samples lost to QC
    if len(pre_df) > 0 and len(post_df) > 0:
        pre_barcodes = set(pre_df["sample_id"].astype(str))
        post_barcodes = set(post_df["sample_id"].astype(str))
        lost_barcodes = pre_barcodes - post_barcodes
        if len(lost_barcodes) > 0:
            lost_rows = pre_df[pre_df["sample_id"].astype(str).isin(lost_barcodes)].drop_duplicates(subset=["sample_id"])
            print(f"\n" + "=" * 85)
            print(f"PROTEOMICS QC EXCLUDED SAMPLES: {len(lost_barcodes)} sample(s)")
            print("=" * 85)
            print("Per-sample list (patient-level) is written to proteomics_qc_excluded_samples.csv in the output directory.")
            print("=" * 85 + "\n")
            pre_df.attrs["qc_excluded_df"] = lost_rows

    return pre_df, post_df


def read_xlsx_without_deps(filepath):
    """
    Fallback reader for .xlsx files using only standard library (zipfile, xml.etree).
    Does not require xlrd or openpyxl.
    """
    import zipfile
    import xml.etree.ElementTree as ET

    try:
        with zipfile.ZipFile(filepath, "r") as z:
            # 1. Read shared strings
            shared_strings = []
            ss_names = [n for n in z.namelist() if n.lower().endswith("sharedstrings.xml")]
            if ss_names:
                tree = ET.fromstring(z.read(ss_names[0]))
                for elem in tree.iter():
                    if elem.tag.split("}")[-1] == "si":
                        text_parts = [t.text for t in elem.iter() if t.tag.split("}")[-1] == "t" and t.text]
                        shared_strings.append("".join(text_parts))

            # 2. Find first sheet
            sheet_names = sorted([n for n in z.namelist() if "sheet" in n.lower() and n.endswith(".xml")])
            if not sheet_names:
                return None

            sheet_tree = ET.fromstring(z.read(sheet_names[0]))
            rows_data = []

            for row_elem in sheet_tree.iter():
                if row_elem.tag.split("}")[-1] == "row":
                    row_cells = {}
                    for cell in row_elem.iter():
                        if cell.tag.split("}")[-1] == "c":
                            r_attr = cell.attrib.get("r", "")
                            t_attr = cell.attrib.get("t", "")
                            val = None
                            v_elems = [ch for ch in cell if ch.tag.split("}")[-1] == "v"]
                            if v_elems and v_elems[0].text is not None:
                                val = v_elems[0].text
                                if t_attr == "s":
                                    idx = int(val)
                                    val = shared_strings[idx] if idx < len(shared_strings) else val
                            else:
                                is_elems = [ch for ch in cell if ch.tag.split("}")[-1] in ("is", "t")]
                                if is_elems:
                                    val = "".join([t.text for t in is_elems[0].iter() if t.tag.split("}")[-1] == "t" and t.text])
                            col_key = "".join([c for c in r_attr if c.isalpha()])
                            row_cells[col_key] = val
                    if any(v is not None for v in row_cells.values()):
                        rows_data.append(row_cells)

            if not rows_data:
                return None

            def col_index(col_str):
                num = 0
                for char in col_str:
                    num = num * 26 + (ord(char.upper()) - ord("A")) + 1
                return num

            all_cols = []
            for r in rows_data:
                for c in r.keys():
                    if c not in all_cols:
                        all_cols.append(c)
            all_cols = sorted(all_cols, key=col_index)

            header_row = rows_data[0]
            header = [str(header_row.get(c, f"Col_{c}")).strip() for c in all_cols]

            data = []
            for r in rows_data[1:]:
                data.append([r.get(c, None) for c in all_cols])

            return pd.DataFrame(data, columns=header)
    except Exception as e:
        print(f"[INFO] Standard library XML xlsx parser encountered: {e}")
        return None


def load_excel_safe(filepath):
    """
    Reads an Excel file trying openpyxl, xlrd, and zero-dependency XML reader.
    """
    # 1. Try openpyxl
    try:
        return pd.read_excel(filepath, engine="openpyxl")
    except Exception:
        pass

    # 2. Try xlrd
    try:
        return pd.read_excel(filepath, engine="xlrd")
    except Exception:
        pass

    # 3. Try default
    try:
        return pd.read_excel(filepath)
    except Exception:
        pass

    # 4. Try zero-dependency fallback
    fallback_df = read_xlsx_without_deps(filepath)
    if fallback_df is not None:
        print("[INFO] Successfully read Excel file via built-in standard library parser.")
        return fallback_df

    raise ImportError("No suitable Excel engine found (openpyxl/xlrd).")


def load_clinical_cohort(clinical_dir, working_dir, metabolon_dir):
    """
    Loads full clinical registry and analysis cohort datasets.
    """
    registry_file = os.path.join(clinical_dir, "omacs_database.xlsx")
    predictors_candidates = [
        os.path.join(working_dir, "outcomes_predictors.csv"),
        os.path.join(metabolon_dir, "outcomes_predictors.csv"),
    ]
    predictors_file = next((p for p in predictors_candidates if os.path.exists(p)), None)

    clin_dict = {}

    # 1. Full OMACS registry
    if os.path.exists(registry_file):
        print(f"[INFO] Loading full OMACS registry from: {registry_file}")
        try:
            reg_df = load_excel_safe(registry_file)
            id_col = next((c for c in ["studyid", "study_id", "STUDYID"] if c in reg_df.columns), None)
            if id_col:
                for _, row in reg_df.iterrows():
                    sid = clean_studyid(row[id_col])
                    if sid:
                        clin_dict[sid] = {
                            "in_full_omacs_db": 1,
                            "duplicatept": row.get("duplicatept", np.nan),
                            "af2": row.get("af2", np.nan),
                            "kidneyinj": row.get("kidneyinj", np.nan),
                            "kidneyinj_stage": row.get("kidneyinj_stage", np.nan),
                            "stroke2": row.get("stroke2", np.nan),
                            "death_yr1": row.get("death_yr1", np.nan),
                            "in_clin_predictors_analysis": 0
                        }
                print(f"  -> Found {len(clin_dict)} participants in full OMACS registry database.")
            else:
                print(f"[WARNING] 'studyid' column not found in {registry_file}. Columns: {list(reg_df.columns[:10])}")
        except Exception as e:
            print(f"[WARNING] Could not read {registry_file}: {e}")
            print("  -> Continuing using clinical analysis cohort datasets...")
    else:
        print(f"[INFO] Full registry file not found at: {registry_file}")

    # 2. Clinical Predictors analysis cohort
    if predictors_file and os.path.exists(predictors_file):
        print(f"[INFO] Loading analysis cohort with clinical predictors from: {predictors_file}")
        pred_df = pd.read_csv(predictors_file, low_memory=False)
        if "studyid" in pred_df.columns:
            for _, row in pred_df.iterrows():
                sid = clean_studyid(row["studyid"])
                if not sid:
                    continue
                if sid not in clin_dict:
                    clin_dict[sid] = {
                        "in_full_omacs_db": 0,
                        "duplicatept": np.nan,
                        "af2": np.nan,
                        "kidneyinj": np.nan,
                        "kidneyinj_stage": np.nan,
                        "stroke2": np.nan,
                        "death_yr1": np.nan,
                        "in_clin_predictors_analysis": 1
                    }
                else:
                    clin_dict[sid]["in_clin_predictors_analysis"] = 1

                for col in ["af2", "kidneyinj", "kidneyinj_stage", "stroke2", "death_yr1", "delirium"]:
                    if col in row and pd.notna(row[col]):
                        clin_dict[sid][col] = row[col]

        pred_count = sum(1 for v in clin_dict.values() if v.get("in_clin_predictors_analysis") == 1)
        print(f"  -> {pred_count} participants marked as in clinical predictors analysis cohort.")

    return clin_dict


def build_omics_flags(pre_qc_metab_df, metab_df, pre_qc_ngh_df, ngh_df, pre_qc_prot_df, prot_df, clin_dict):
    """
    Builds the master table for the base multi-omics cohort (N = 230).
    All single-platform availability, intersections, and outcomes are anchored on these 230 individuals.
    """
    cohort_studyids = set(pre_qc_metab_df["studyid"].dropna().unique())
    if len(cohort_studyids) == 0:
        cohort_studyids = set(metab_df["studyid"].dropna().unique())

    print(f"\n[INFO] Restricting entire flow analysis and master sheet to base study cohort: N = {len(cohort_studyids)} participants.")

    # Restrict platforms to the base study cohort (N <= 230)
    pre_qc_metab_df = pre_qc_metab_df[pre_qc_metab_df["studyid"].isin(cohort_studyids)].copy()
    metab_df = metab_df[metab_df["studyid"].isin(cohort_studyids)].copy()
    pre_qc_ngh_df = pre_qc_ngh_df[pre_qc_ngh_df["studyid"].isin(cohort_studyids)].copy()
    ngh_df = ngh_df[ngh_df["studyid"].isin(cohort_studyids)].copy()
    pre_qc_prot_df = pre_qc_prot_df[pre_qc_prot_df["studyid"].isin(cohort_studyids)].copy()
    prot_df = prot_df[prot_df["studyid"].isin(cohort_studyids)].copy()

    def get_timepoints(df):
        m = {}
        for sid, grp in df.groupby("studyid"):
            m[sid] = set(grp["SAMPLE_DESCRIPTION"].dropna().unique())
        return m

    metab_map = get_timepoints(metab_df)
    ngh_map = get_timepoints(ngh_df)
    prot_map = get_timepoints(prot_df)

    pre_qc_metab_ids = set(pre_qc_metab_df["studyid"].dropna().unique()) if len(pre_qc_metab_df) > 0 else cohort_studyids
    metab_studyids = set(metab_df["studyid"].dropna().unique())

    pre_qc_ngh_ids = set(pre_qc_ngh_df["studyid"].dropna().unique()) if len(pre_qc_ngh_df) > 0 else set(ngh_df["studyid"].dropna().unique())
    ngh_studyids = set(ngh_df["studyid"].dropna().unique())

    pre_qc_prot_ids = set(pre_qc_prot_df["studyid"].dropna().unique()) if len(pre_qc_prot_df) > 0 else set(prot_df["studyid"].dropna().unique())
    prot_studyids = set(prot_df["studyid"].dropna().unique())

    all_studyids = sorted(cohort_studyids)

    rows = []
    for sid in sorted(all_studyids):
        c_info = clin_dict.get(sid, {})
        in_full_db = c_info.get("in_full_omacs_db", 0)
        in_analysis = c_info.get("in_clin_predictors_analysis", 0)
        af2_val = c_info.get("af2", np.nan)
        ki_val = c_info.get("kidneyinj", np.nan)
        ki_stage = c_info.get("kidneyinj_stage", np.nan)
        death_val = c_info.get("death_yr1", np.nan)
        delirium_val = c_info.get("delirium", np.nan)

        # Standardize binary outcome indicators
        is_aki = 1 if str(ki_val).strip().lower() in ["yes", "1", "true"] else (0 if pd.notna(ki_val) else np.nan)
        try:
            is_aki_2plus = 1 if float(ki_stage) > 1 else 0
        except (ValueError, TypeError):
            is_aki_2plus = 0 if is_aki == 0 else np.nan
        is_af = 1 if str(af2_val).strip().lower() in ["yes", "1", "true"] else (0 if pd.notna(af2_val) else np.nan)
        try:
            is_death = 1 if float(death_val) == 1 else (0 if float(death_val) == 0 else np.nan)
        except (ValueError, TypeError):
            is_death = np.nan
        is_delirium = 1 if str(delirium_val).strip().lower() in ["true", "1", "yes"] else (0 if pd.notna(delirium_val) else np.nan)

        # Metabolon timepoints
        m_tps = metab_map.get(sid, set())
        metab_bl = 1 if "bl" in m_tps else 0
        metab_2hr = 1 if "2hr" in m_tps else 0
        metab_delta = 1 if (metab_bl == 1 and metab_2hr == 1) else 0
        has_metab = 1 if (len(m_tps) > 0 or sid in metab_studyids) else 0
        metab_pre_qc = 1 if sid in pre_qc_metab_ids else 0
        metab_qc_pass = has_metab
        metab_qc_excluded = 1 if (metab_pre_qc == 1 and has_metab == 0) else 0

        # Nightingale timepoints
        n_tps = ngh_map.get(sid, set())
        ngh_bl = 1 if "bl" in n_tps else 0
        ngh_2hr = 1 if "2hr" in n_tps else 0
        ngh_delta = 1 if (ngh_bl == 1 and ngh_2hr == 1) else 0
        has_ngh = 1 if (len(n_tps) > 0 or sid in ngh_studyids) else 0
        ngh_pre_qc = 1 if sid in pre_qc_ngh_ids else 0
        ngh_qc_pass = has_ngh
        ngh_qc_excluded = 1 if (ngh_pre_qc == 1 and has_ngh == 0) else 0

        # Proteomics timepoints (Olink uses 24hr)
        p_tps = prot_map.get(sid, set())
        prot_bl = 1 if "bl" in p_tps else 0
        prot_24hr = 1 if "24hr" in p_tps else 0
        prot_delta = 1 if (prot_bl == 1 and prot_24hr == 1) else 0
        has_prot = 1 if (len(p_tps) > 0 or sid in prot_studyids) else 0
        prot_pre_qc = 1 if sid in pre_qc_prot_ids else 0
        prot_qc_pass = has_prot
        prot_qc_excluded = 1 if (prot_pre_qc == 1 and has_prot == 0) else 0

        # Overall platform count and combinations
        num_omics = has_metab + has_ngh + has_prot
        has_any_omics = 1 if num_omics > 0 else 0
        has_metab_prot = 1 if (has_metab == 1 and has_prot == 1) else 0
        has_metab_ngh = 1 if (has_metab == 1 and has_ngh == 1) else 0
        has_ngh_prot = 1 if (has_ngh == 1 and has_prot == 1) else 0
        has_all_three = 1 if (has_metab == 1 and has_ngh == 1 and has_prot == 1) else 0

        # Mutually exclusive partition (Venn diagram cell)
        if has_metab and has_ngh and has_prot:
            comb_label = "All Three (Metab + Ngh + Prot)"
        elif has_metab and has_prot:
            comb_label = "Metabolon + Proteomics"
        elif has_metab and has_ngh:
            comb_label = "Metabolon + Nightingale"
        elif has_ngh and has_prot:
            comb_label = "Nightingale + Proteomics"
        elif has_metab:
            comb_label = "Metabolon only"
        elif has_ngh:
            comb_label = "Nightingale only"
        elif has_prot:
            comb_label = "Proteomics only"
        else:
            comb_label = "Clinical only (No omics)"

        # Paired / Delta combinations
        num_delta = metab_delta + ngh_delta + prot_delta
        has_any_delta = 1 if num_delta > 0 else 0
        has_metab_prot_delta = 1 if (metab_delta == 1 and prot_delta == 1) else 0
        has_metab_ngh_delta = 1 if (metab_delta == 1 and ngh_delta == 1) else 0
        has_ngh_prot_delta = 1 if (ngh_delta == 1 and prot_delta == 1) else 0
        has_all_three_delta = 1 if (metab_delta == 1 and ngh_delta == 1 and prot_delta == 1) else 0

        if metab_delta and ngh_delta and prot_delta:
            delta_comb_label = "All Three Delta"
        elif metab_delta and prot_delta:
            delta_comb_label = "Metabolon + Proteomics Delta"
        elif metab_delta and ngh_delta:
            delta_comb_label = "Metabolon + Nightingale Delta"
        elif ngh_delta and prot_delta:
            delta_comb_label = "Nightingale + Proteomics Delta"
        elif metab_delta:
            delta_comb_label = "Metabolon Delta only"
        elif ngh_delta:
            delta_comb_label = "Nightingale Delta only"
        elif prot_delta:
            delta_comb_label = "Proteomics Delta only"
        else:
            delta_comb_label = "No Paired Delta"

        # Baseline combinations
        has_metab_prot_bl = 1 if (metab_bl == 1 and prot_bl == 1) else 0
        has_metab_ngh_bl = 1 if (metab_bl == 1 and ngh_bl == 1) else 0
        has_ngh_prot_bl = 1 if (ngh_bl == 1 and prot_bl == 1) else 0
        has_all_three_bl = 1 if (metab_bl == 1 and ngh_bl == 1 and prot_bl == 1) else 0

        # Post-op combinations
        has_metab_prot_post = 1 if (metab_2hr == 1 and prot_24hr == 1) else 0
        has_metab_ngh_post = 1 if (metab_2hr == 1 and ngh_2hr == 1) else 0
        has_ngh_prot_post = 1 if (ngh_2hr == 1 and prot_24hr == 1) else 0
        has_all_three_post = 1 if (metab_2hr == 1 and ngh_2hr == 1 and prot_24hr == 1) else 0

        rows.append({
            "studyid": sid,
            "in_full_omacs_db": in_full_db,
            "in_clin_predictors_analysis": in_analysis,
            "kidneyinj": is_aki,
            "kidneyinj_2plus": is_aki_2plus,
            "af2": is_af,
            "death_yr1": is_death,
            "delirium": is_delirium,
            # Metabolon
            "metab_pre_qc": metab_pre_qc,
            "metab_qc_pass": metab_qc_pass,
            "metab_qc_excluded": metab_qc_excluded,
            "metab_bl": metab_bl,
            "metab_2hr": metab_2hr,
            "metab_delta": metab_delta,
            "has_metab": has_metab,
            # Nightingale
            "ngh_pre_qc": ngh_pre_qc,
            "ngh_qc_pass": ngh_qc_pass,
            "ngh_qc_excluded": ngh_qc_excluded,
            "ngh_bl": ngh_bl,
            "ngh_2hr": ngh_2hr,
            "ngh_delta": ngh_delta,
            "has_ngh": has_ngh,
            # Proteomics
            "prot_pre_qc": prot_pre_qc,
            "prot_qc_pass": prot_qc_pass,
            "prot_qc_excluded": prot_qc_excluded,
            "prot_bl": prot_bl,
            "prot_24hr": prot_24hr,
            "prot_delta": prot_delta,
            "has_prot": has_prot,
            # Overall intersections
            "has_any_omics": has_any_omics,
            "num_omics_platforms": num_omics,
            "has_metab_prot": has_metab_prot,
            "has_metab_ngh": has_metab_ngh,
            "has_ngh_prot": has_ngh_prot,
            "has_all_three_omics": has_all_three,
            "omics_combination": comb_label,
            # Baseline intersections
            "has_metab_prot_bl": has_metab_prot_bl,
            "has_metab_ngh_bl": has_metab_ngh_bl,
            "has_ngh_prot_bl": has_ngh_prot_bl,
            "has_all_three_bl": has_all_three_bl,
            # Post-op intersections
            "has_metab_prot_post": has_metab_prot_post,
            "has_metab_ngh_post": has_metab_ngh_post,
            "has_ngh_prot_post": has_ngh_prot_post,
            "has_all_three_post": has_all_three_post,
            # Delta intersections
            "has_any_delta": has_any_delta,
            "num_delta_platforms": num_delta,
            "has_metab_prot_delta": has_metab_prot_delta,
            "has_metab_ngh_delta": has_metab_ngh_delta,
            "has_ngh_prot_delta": has_ngh_prot_delta,
            "has_all_three_delta": has_all_three_delta,
            "delta_combination": delta_comb_label
        })

    if not rows:
        cols = [
            "studyid", "in_full_omacs_db", "in_clin_predictors_analysis",
            "kidneyinj", "kidneyinj_2plus", "af2", "death_yr1", "delirium",
            "metab_pre_qc", "metab_qc_pass", "metab_qc_excluded",
            "metab_bl", "metab_2hr", "metab_delta", "has_metab",
            "ngh_bl", "ngh_2hr", "ngh_delta", "has_ngh",
            "prot_bl", "prot_24hr", "prot_delta", "has_prot",
            "has_any_omics", "num_omics_platforms",
            "has_metab_prot", "has_metab_ngh", "has_ngh_prot", "has_all_three_omics", "omics_combination",
            "has_metab_prot_bl", "has_metab_ngh_bl", "has_ngh_prot_bl", "has_all_three_bl",
            "has_metab_prot_post", "has_metab_ngh_post", "has_ngh_prot_post", "has_all_three_post",
            "has_any_delta", "num_delta_platforms",
            "has_metab_prot_delta", "has_metab_ngh_delta", "has_ngh_prot_delta", "has_all_three_delta", "delta_combination"
        ]
        return pd.DataFrame(columns=cols)

    master_df = pd.DataFrame(rows)
    return master_df


def generate_flow_summary_table(master_df):
    """
    Generates a structured count table for flow diagrams.
    """
    total_cohort = len(master_df)
    total_with_omics = master_df["has_any_omics"].sum()

    records = []

    def add_row(category, subcategory, desc, subset_mask):
        sub_df = master_df[subset_mask]
        n = len(sub_df)
        pct_total = (n / total_cohort) * 100 if total_cohort > 0 else 0
        pct_omics = (n / total_with_omics) * 100 if total_with_omics > 0 else 0

        n_aki = (sub_df["kidneyinj"] == 1).sum()
        n_aki_sev = (sub_df["kidneyinj_2plus"] == 1).sum()
        n_af = (sub_df["af2"] == 1).sum()
        n_death = (sub_df["death_yr1"] == 1).sum()

        records.append({
            "Category": category,
            "Subcategory": subcategory,
            "Description": desc,
            "N": n,
            "Pct_of_Total_Cohort": round(pct_total, 1),
            "Pct_of_Omics_Cohort": round(pct_omics, 1),
            "AKI_All_N": n_aki,
            "AKI_Stage2Plus_N": n_aki_sev,
            "POAF_N": n_af,
            "Death_1yr_N": n_death
        })

    # 1. Study Population Tiers (Anchored on N = 230)
    add_row("Study Cohort Overview", "Base Omics Cohort", "Base multi-omics study cohort (Pre-QC profiled)", master_df["studyid"].notnull())
    add_row("Study Cohort Overview", "Metabolomics Pre-QC", "Metabolon: Total Pre-QC profiled participants (input/samples.tsv)", master_df["metab_pre_qc"] == 1 if "metab_pre_qc" in master_df.columns else master_df["studyid"].notnull())
    add_row("Study Cohort Overview", "QC Excluded", "Metabolon: Excluded during sample Quality Control", master_df["metab_qc_excluded"] == 1 if "metab_qc_excluded" in master_df.columns else pd.Series([False]*len(master_df)))
    add_row("Study Cohort Overview", "Metabolomics Post-QC", "Metabolon: QC-passed analysis cohort (metabolon_data.tsv)", master_df["has_metab"] == 1)
    add_row("Study Cohort Overview", "Metabolomics Delta", "Metabolon: Paired Delta (both bl and 2hr)", master_df["metab_delta"] == 1)
    add_row("Study Cohort Overview", "Any Post-QC Omics", "Participants with at least one post-QC omics platform", master_df["has_any_omics"] == 1)

    # 2. Single Platform Totals
    # Metabolon
    add_row("Single Platform", "Metabolon", "Metabolon: Total unique participants (any timepoint)", master_df["has_metab"] == 1)
    add_row("Single Platform", "Metabolon", "Metabolon: Baseline (bl)", master_df["metab_bl"] == 1)
    add_row("Single Platform", "Metabolon", "Metabolon: 2hr Post-Op (2hr)", master_df["metab_2hr"] == 1)
    add_row("Single Platform", "Metabolon", "Metabolon: Paired Delta (both bl and 2hr)", master_df["metab_delta"] == 1)

    # Nightingale
    add_row("Single Platform", "Nightingale", "Nightingale: Total unique participants (any timepoint)", master_df["has_ngh"] == 1)
    add_row("Single Platform", "Nightingale", "Nightingale: Baseline (bl)", master_df["ngh_bl"] == 1)
    add_row("Single Platform", "Nightingale", "Nightingale: 2hr Post-Op (2hr)", master_df["ngh_2hr"] == 1)
    add_row("Single Platform", "Nightingale", "Nightingale: Paired Delta (both bl and 2hr)", master_df["ngh_delta"] == 1)

    # Proteomics
    add_row("Single Platform", "Proteomics", "Proteomics: Total unique participants (any timepoint)", master_df["has_prot"] == 1)
    add_row("Single Platform", "Proteomics", "Proteomics: Baseline (bl)", master_df["prot_bl"] == 1)
    add_row("Single Platform", "Proteomics", "Proteomics: 24hr Post-Op (24hr)", master_df["prot_24hr"] == 1)
    add_row("Single Platform", "Proteomics", "Proteomics: Paired Delta (both bl and 24hr)", master_df["prot_delta"] == 1)

    # 3. Intersections & Combinations
    add_row("Multi-Omics Overlap", "Metabolon + Proteomics", "Overlap: Metabolon & Proteomics (any timepoint)", master_df["has_metab_prot"] == 1)
    add_row("Multi-Omics Overlap", "Metabolon + Nightingale", "Overlap: Metabolon & Nightingale (any timepoint)", master_df["has_metab_ngh"] == 1)
    add_row("Multi-Omics Overlap", "Nightingale + Proteomics", "Overlap: Nightingale & Proteomics (any timepoint)", master_df["has_ngh_prot"] == 1)
    add_row("Multi-Omics Overlap", "All Three Omics", "Complete profiling across all three platforms (any timepoint)", master_df["has_all_three_omics"] == 1)

    # Paired Delta Combinations
    add_row("Delta Trajectories", "Metabolon + Proteomics Delta", "Paired Delta: Metabolon (2hr) + Proteomics (24hr)", master_df["has_metab_prot_delta"] == 1)
    add_row("Delta Trajectories", "Metabolon + Nightingale Delta", "Paired Delta: Metabolon (2hr) + Nightingale (2hr)", master_df["has_metab_ngh_delta"] == 1)
    add_row("Delta Trajectories", "Nightingale + Proteomics Delta", "Paired Delta: Nightingale (2hr) + Proteomics (24hr)", master_df["has_ngh_prot_delta"] == 1)
    add_row("Delta Trajectories", "All Three Delta", "Complete Paired Delta across all three platforms", master_df["has_all_three_delta"] == 1)

    # 4. Mutually Exclusive Categories (Venn Diagram Cells)
    categories = [
        "Metabolon only", "Nightingale only", "Proteomics only",
        "Metabolon + Nightingale", "Metabolon + Proteomics", "Nightingale + Proteomics",
        "All Three (Metab + Ngh + Prot)", "Clinical only (No omics)"
    ]
    for cat in categories:
        add_row("Venn Diagram Partition (Any)", cat, f"Mutually exclusive group: {cat}", master_df["omics_combination"] == cat)

    delta_categories = [
        "Metabolon Delta only", "Nightingale Delta only", "Proteomics Delta only",
        "Metabolon + Nightingale Delta", "Metabolon + Proteomics Delta", "Nightingale + Proteomics Delta",
        "All Three Delta", "No Paired Delta"
    ]
    for cat in delta_categories:
        add_row("Venn Diagram Partition (Delta)", cat, f"Mutually exclusive paired delta group: {cat}", master_df["delta_combination"] == cat)

    summary_df = pd.DataFrame(records)
    return summary_df


def print_and_save_report(master_df, summary_df, output_dir,
                          pre_qc_metab_df=None, metab_df=None,
                          pre_qc_ngh_df=None, ngh_df=None,
                          pre_qc_prot_df=None, prot_df=None):
    """
    Prints to console and saves flow_diagram_report.txt.
    """
    total_cohort = len(master_df)

    lines = []
    lines.append("=" * 80)
    lines.append("OMACS MULTI-OMICS STUDY: FLOW DIAGRAM & COHORT ATTRITION REPORT")
    lines.append("=" * 80)
    lines.append(f"Base Omics Study Cohort (Pre-QC Profiling):   N = {total_cohort}")
    lines.append(f"  - Post-QC Metabolomics Analysis Cohort:     N = {((master_df['has_metab'] == 1).sum())}")
    lines.append(f"  - Metabolomics Paired Delta Trajectory:     N = {((master_df['metab_delta'] == 1).sum())}")
    lines.append(f"  - With Nightingale (within cohort):         N = {((master_df['has_ngh'] == 1).sum())}")
    lines.append(f"  - With Proteomics (within cohort):          N = {((master_df['has_prot'] == 1).sum())}")
    lines.append(f"  - With All Three Omics (Paired Delta):      N = {((master_df['has_all_three_delta'] == 1).sum())}")
    lines.append("")

    # 1. Multi-omics Pre-QC vs Post-QC Attrition (strictly within N = 230 Base Cohort)
    base_sids = set(master_df["studyid"].dropna().unique())

    def n_samples(df):
        """Samples of the base cohort in a platform file; None if the file was not loaded."""
        if df is None or "studyid" not in df.columns or len(df) == 0 or df.attrs.get("is_fallback"):
            return None
        return int(df["studyid"].isin(base_sids).sum())

    def minus(a, b):
        return a - b if a is not None and b is not None else None

    n_m_post_samples, n_m_pre_samples = n_samples(metab_df), n_samples(pre_qc_metab_df)
    n_n_post_samples, n_n_pre_samples = n_samples(ngh_df), n_samples(pre_qc_ngh_df)
    n_p_post_samples, n_p_pre_samples = n_samples(prot_df), n_samples(pre_qc_prot_df)
    n_m_excl_samples = minus(n_m_pre_samples, n_m_post_samples)
    n_n_excl_samples = minus(n_n_pre_samples, n_n_post_samples)
    n_p_excl_samples = minus(n_p_pre_samples, n_p_post_samples)

    def na(v):
        return "n/a" if v is None else v

    n_m_pre = (master_df["metab_pre_qc"] == 1).sum() if "metab_pre_qc" in master_df.columns else len(master_df)
    n_m_post = (master_df["has_metab"] == 1).sum()
    n_m_excl = (master_df["metab_qc_excluded"] == 1).sum() if "metab_qc_excluded" in master_df.columns else n_m_pre - n_m_post
    n_m_delta = (master_df["metab_delta"] == 1).sum()

    n_n_pre = (master_df["ngh_pre_qc"] == 1).sum() if "ngh_pre_qc" in master_df.columns else (master_df["has_ngh"] == 1).sum()
    n_n_post = (master_df["has_ngh"] == 1).sum()
    n_n_excl = (master_df["ngh_qc_excluded"] == 1).sum() if "ngh_qc_excluded" in master_df.columns else n_n_pre - n_n_post
    n_n_delta = (master_df["ngh_delta"] == 1).sum()
    if pre_qc_ngh_df is not None and pre_qc_ngh_df.attrs.get("is_fallback"):
        n_n_pre = n_n_excl = None  # no pre-QC file: exclusions unknown

    n_p_pre = (master_df["prot_pre_qc"] == 1).sum() if "prot_pre_qc" in master_df.columns else (master_df["has_prot"] == 1).sum()
    n_p_post = (master_df["has_prot"] == 1).sum()
    n_p_excl = (master_df["prot_qc_excluded"] == 1).sum() if "prot_qc_excluded" in master_df.columns else n_p_pre - n_p_post
    n_p_delta = (master_df["prot_delta"] == 1).sum()

    lines.append("-" * 115)
    lines.append("1. MULTI-OMICS PRE-QC VS POST-QC ATTRITION SUMMARY (WITHIN N = 230 BASE COHORT)")
    lines.append("-" * 115)
    lines.append(f"{'Platform':<13} {'Pre-QC Smpls':<14} {'Pre-QC N':<10} {'QC Excl Smpls':<15} {'QC Excl N':<11} {'Post-QC Smpls':<15} {'Post-QC N':<11} {'Paired Delta N':<14}")
    lines.append("-" * 115)
    lines.append(f"{'Metabolon':<13} {na(n_m_pre_samples):<14} {n_m_pre:<10} {na(n_m_excl_samples):<15} {n_m_excl:<11} {na(n_m_post_samples):<15} {n_m_post:<11} {n_m_delta:<14}")
    lines.append(f"{'Nightingale':<13} {na(n_n_pre_samples):<14} {na(n_n_pre):<10} {na(n_n_excl_samples):<15} {na(n_n_excl):<11} {na(n_n_post_samples):<15} {n_n_post:<11} {n_n_delta:<14}")
    lines.append(f"{'Proteomics':<13} {na(n_p_pre_samples):<14} {n_p_pre:<10} {na(n_p_excl_samples):<15} {n_p_excl:<11} {na(n_p_post_samples):<15} {n_p_post:<11} {n_p_delta:<14}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("2. SINGLE-PLATFORM AVAILABILITY BY TIMEPOINT (WITHIN N = 230 COHORT)")
    lines.append("-" * 80)
    lines.append(f"{'Platform':<15} {'Total Any':<12} {'Baseline (bl)':<15} {'Post-Op':<15} {'Paired Delta':<15}")
    lines.append("-" * 72)
    
    # Metab
    m_tot = (master_df['has_metab'] == 1).sum()
    m_bl = (master_df['metab_bl'] == 1).sum()
    m_post = (master_df['metab_2hr'] == 1).sum()
    m_del = (master_df['metab_delta'] == 1).sum()
    lines.append(f"{'Metabolon':<15} {m_tot:<12} {m_bl:<15} {m_post:<15} (2hr)   {m_del:<15}")

    # Ngh
    n_tot = (master_df['has_ngh'] == 1).sum()
    n_bl = (master_df['ngh_bl'] == 1).sum()
    n_post = (master_df['ngh_2hr'] == 1).sum()
    n_del = (master_df['ngh_delta'] == 1).sum()
    lines.append(f"{'Nightingale':<15} {n_tot:<12} {n_bl:<15} {n_post:<15} (2hr)   {n_del:<15}")

    # Prot
    p_tot = (master_df['has_prot'] == 1).sum()
    p_bl = (master_df['prot_bl'] == 1).sum()
    p_post = (master_df['prot_24hr'] == 1).sum()
    p_del = (master_df['prot_delta'] == 1).sum()
    lines.append(f"{'Proteomics':<15} {p_tot:<12} {p_bl:<15} {p_post:<15} (24hr)  {p_del:<15}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("3. MULTI-OMICS COMBINATIONS (INTERSECTIONS)")
    lines.append("-" * 80)
    lines.append(f"{'Combination':<32} {'Overall (Any)':<15} {'Baseline':<12} {'Post-Op':<12} {'Paired Delta':<12}")
    lines.append("-" * 80)
    
    intersections = [
        ("Metabolon + Proteomics", "has_metab_prot", "has_metab_prot_bl", "has_metab_prot_post", "has_metab_prot_delta"),
        ("Metabolon + Nightingale", "has_metab_ngh", "has_metab_ngh_bl", "has_metab_ngh_post", "has_metab_ngh_delta"),
        ("Nightingale + Proteomics", "has_ngh_prot", "has_ngh_prot_bl", "has_ngh_prot_post", "has_ngh_prot_delta"),
        ("All Three (Metab + Ngh + Prot)", "has_all_three_omics", "has_all_three_bl", "has_all_three_post", "has_all_three_delta")
    ]
    for name, c_tot, c_bl, c_post, c_del in intersections:
        tot_cnt = (master_df[c_tot] == 1).sum()
        bl_cnt = (master_df[c_bl] == 1).sum()
        post_cnt = (master_df[c_post] == 1).sum()
        del_cnt = (master_df[c_del] == 1).sum()
        lines.append(f"{name:<32} {tot_cnt:<15} {bl_cnt:<12} {post_cnt:<12} {del_cnt:<12}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("4. MUTUALLY EXCLUSIVE 7-WAY VENN PARTITION (OVERALL & DELTA)")
    lines.append("-" * 80)
    lines.append(f"{'Venn Diagram Category':<35} {'Overall N (%)':<20} {'Paired Delta N (%)':<20}")
    lines.append("-" * 75)
    
    pair_categories = [
        ("Metabolon only", "Metabolon only", "Metabolon Delta only"),
        ("Nightingale only", "Nightingale only", "Nightingale Delta only"),
        ("Proteomics only", "Proteomics only", "Proteomics Delta only"),
        ("Metabolon + Nightingale", "Metabolon + Nightingale", "Metabolon + Nightingale Delta"),
        ("Metabolon + Proteomics", "Metabolon + Proteomics", "Metabolon + Proteomics Delta"),
        ("Nightingale + Proteomics", "Nightingale + Proteomics", "Nightingale + Proteomics Delta"),
        ("All Three (Metab + Ngh + Prot)", "All Three (Metab + Ngh + Prot)", "All Three Delta"),
        ("Clinical Only / None", "Clinical only (No omics)", "No Paired Delta")
    ]
    for label, any_cat, delta_cat in pair_categories:
        any_cnt = (master_df["omics_combination"] == any_cat).sum()
        delta_cnt = (master_df["delta_combination"] == delta_cat).sum()
        any_pct = (any_cnt / total_cohort) * 100
        delta_pct = (delta_cnt / total_cohort) * 100
        lines.append(f"{label:<35} {any_cnt:>5} ({any_pct:>4.1f}%)         {delta_cnt:>5} ({delta_pct:>4.1f}%)")
    lines.append("")

    lines.append("-" * 80)
    lines.append("5. CLINICAL OUTCOMES CROSS-TABULATION BY OMICS SUBSET")
    lines.append("-" * 80)
    lines.append(f"{'Cohort / Omics Feature Set':<32} {'Total N':<10} {'AKI (Stage >=2)':<17} {'AKI (Any)':<12} {'POAF':<10}")
    lines.append("-" * 80)

    outcome_subsets = [
        ("Base Study Cohort (Pre-QC)", master_df["studyid"].notnull()),
        ("Metabolomics Post-QC", master_df["has_metab"] == 1),
        ("Metabolomics Paired Delta", master_df["metab_delta"] == 1),
        ("Nightingale (Any)", master_df["has_ngh"] == 1),
        ("Nightingale (Delta)", master_df["ngh_delta"] == 1),
        ("Proteomics (Any)", master_df["has_prot"] == 1),
        ("Proteomics (Delta)", master_df["prot_delta"] == 1),
        ("Metab + Prot (Delta)", master_df["has_metab_prot_delta"] == 1),
        ("Metab + Ngh (Delta)", master_df["has_metab_ngh_delta"] == 1),
        ("Ngh + Prot (Delta)", master_df["has_ngh_prot_delta"] == 1),
        ("All Three (Delta)", master_df["has_all_three_delta"] == 1),
    ]

    for label, mask in outcome_subsets:
        sub = master_df[mask]
        tot = len(sub)
        aki2 = (sub["kidneyinj_2plus"] == 1).sum()
        aki_any = (sub["kidneyinj"] == 1).sum()
        poaf = (sub["af2"] == 1).sum()
        aki2_pct = (aki2 / tot * 100) if tot > 0 else 0
        poaf_pct = (poaf / tot * 100) if tot > 0 else 0
        lines.append(f"{label:<32} {tot:<10} {aki2:>4} ({aki2_pct:>4.1f}%)        {aki_any:<12} {poaf:>4} ({poaf_pct:>4.1f}%)")
    lines.append("")

    # Schematic Flow Diagram (Figure 1)
    n_pre_qc = (master_df["metab_pre_qc"] == 1).sum() if "metab_pre_qc" in master_df.columns else total_cohort
    n_qc_excl = (master_df["metab_qc_excluded"] == 1).sum() if "metab_qc_excluded" in master_df.columns else n_pre_qc - m_tot
    n_pre_samples, n_post_samples, n_qc_excl_samples = na(n_m_pre_samples), na(n_m_post_samples), na(n_m_excl_samples)

    def outcome_pct(mask, col):
        sub = master_df[mask]
        n = int((sub[col] == 1).sum())
        return f"{n:<2} ({(n / len(sub) * 100 if len(sub) else 0):.1f}%)"
    m_mask, all3_mask = master_df["has_metab"] == 1, master_df["has_all_three_delta"] == 1

    lines.append("-" * 80)
    lines.append("6. SCHEMATIC FLOW DIAGRAM FOR MANUSCRIPT (FIGURE 1)")
    lines.append("-" * 80)
    lines.append(f"""
    PRIMARY STUDY FLOW (Starting Pre-QC Metabolomics, N = {n_pre_qc})
    ======================================================================================

                   +-----------------------------------------------------------+
                   |         PRE-QC METABOLOMICS PROFILED COHORT               |
                   |               Total N = {n_pre_qc:<3} ({n_pre_samples} serum samples)           |
                   +-----------------------------+-----------------------------+
                                                 |
                                                 | [Sample QC exclusions: n = {n_qc_excl_samples} samples]
                                                 | [Individuals excluded: n = {n_qc_excl} participants]
                                                 v
                   +-----------------------------------------------------------+
                   |       POST-QC METABOLOMICS / CLINICAL STARTING COHORT     |
                   |               Total N = {m_tot:<3} ({n_post_samples} serum samples)             |
                   |      [AKI (Stage >=2): {outcome_pct(m_mask, 'kidneyinj_2plus')} | POAF: {outcome_pct(m_mask, 'af2')}]    |
                   +-----------------------------+-----------------------------+
                                                 |
                                                 | [Excluded due to missing 2hr sample: n = {m_tot - m_del:<2}]
                                                 v
                   +-----------------------------------------------------------+
                   |            METABOLON PAIRED TRAJECTORY (DELTA)            |
                   |               Total N = {m_del:<3} ({m_del * 2} serum samples)             |
                   |           (Baseline + 2hr Post-Op complete)               |
                   +-----------------------------+-----------------------------+
                                                 |
                               +-----------------+-----------------+
                               |                                   |
                               v                                   v
                   +-----------------------+           +-----------------------+
                   |  METABOLON + OLINK    |           |  METABOLON + NGH      |
                   |  PROTEOMICS DELTA     |           |  NIGHTINGALE DELTA    |
                   |        N = {((master_df['has_metab_prot_delta']==1).sum()):<4}        |           |        N = {((master_df['has_metab_ngh_delta']==1).sum()):<4}        |
                   | [Primary Multi-Omics] |           |  [Lipid Multi-Omics]  |
                   +-----------+-----------+           +-----------+-----------+
                               |                                   |
                               +-----------------+-----------------+
                                                 |
                                                 v
                   +-----------------------------------------------------------+
                   |            ALL THREE OMICS PLATFORMS (DELTA)              |
                   |                         N = {((master_df['has_all_three_delta']==1).sum()):<4}                          |
                   |     (Metabolon + Proteomics + Nightingale complete)       |
                   |      [AKI (Stage >=2): {outcome_pct(all3_mask, 'kidneyinj_2plus')} | POAF: {outcome_pct(all3_mask, 'af2')}]    |
                   +-----------------------------------------------------------+
    """)

    # 7. Table 1 Containment Audit
    m228_mask = (master_df["has_metab"] == 1)
    n_in_m = ((master_df["has_ngh"] == 1) & m228_mask).sum()
    n_out_m = ((master_df["has_ngh"] == 1) & (~m228_mask)).sum()
    p_in_m = ((master_df["has_prot"] == 1) & m228_mask).sum()
    p_out_m = ((master_df["has_prot"] == 1) & (~m228_mask)).sum()
    
    n_tot_cohort = (master_df["has_ngh"] == 1).sum()
    p_tot_cohort = (master_df["has_prot"] == 1).sum()

    pct_n_in_m = (n_in_m / n_tot_cohort * 100) if n_tot_cohort > 0 else 0
    pct_p_in_m = (p_in_m / p_tot_cohort * 100) if p_tot_cohort > 0 else 0

    lines.append("-" * 80)
    lines.append("7. TABLE 1 COHORT DEFINITION & OMICS CONTAINMENT AUDIT")
    lines.append("-" * 80)
    lines.append(f"""
    TABLE 1 POPULATION: N = {len(master_df)}
    --------------------------------------------------------------------------------------
    Omics Coverage Across the Entire Base Study Cohort (N = {len(master_df)}):
      - Metabolon (Post-QC):   {m_tot} / {len(master_df)} ({(m_tot / len(master_df) * 100):.1f}%)
      - Nightingale (Post-QC): {n_tot_cohort} / {len(master_df)} ({(n_tot_cohort / len(master_df) * 100):.1f}%)
      - Proteomics (Post-QC):  {p_tot_cohort} / {len(master_df)} ({(p_tot_cohort / len(master_df) * 100):.1f}%)

    Containment within the {m_tot} Metabolon Cohort:
      - Nightingale: {n_in_m} of {n_tot_cohort} ({pct_n_in_m:.1f}%) are contained in the {m_tot} Metabolon cohort.
        ({n_out_m} participant(s) with Nightingale are in the group excluded during metabolomics QC).
      - Proteomics:  {p_in_m} of {p_tot_cohort} ({pct_p_in_m:.1f}%) are contained in the {m_tot} Metabolon cohort.
        ({p_out_m} participant(s) with Proteomics are in the group excluded during metabolomics QC).

    Table 1 uses all {len(master_df)} participants, so every participant in any analysis is described.
    """)

    report_text = "\n".join(lines)
    print(report_text)

    report_path = os.path.join(output_dir, "flow_diagram_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[SUCCESS] Saved formatted report to: {report_path}")


def generate_overlap_figure(master_df, output_dir):
    """Generates visual bar charts of platform counts and multi-omics overlaps."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib not installed; skipping graphic plot generation.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1, 1.2]})

    platforms = ["Metabolon", "Nightingale", "Proteomics"]
    bl_counts = [
        (master_df["metab_bl"] == 1).sum(),
        (master_df["ngh_bl"] == 1).sum(),
        (master_df["prot_bl"] == 1).sum()
    ]
    post_counts = [
        (master_df["metab_2hr"] == 1).sum(),
        (master_df["ngh_2hr"] == 1).sum(),
        (master_df["prot_24hr"] == 1).sum()
    ]
    delta_counts = [
        (master_df["metab_delta"] == 1).sum(),
        (master_df["ngh_delta"] == 1).sum(),
        (master_df["prot_delta"] == 1).sum()
    ]

    x = np.arange(len(platforms))
    width = 0.25

    rects1 = axes[0].bar(x - width, bl_counts, width, label='Baseline (Pre-Op)', color='#2b5c8f')
    rects2 = axes[0].bar(x, post_counts, width, label='Post-Op (2hr / 24hr)', color='#d95f02')
    rects3 = axes[0].bar(x + width, delta_counts, width, label='Paired Delta (Both)', color='#2ca02c')

    axes[0].set_ylabel('Number of Participants', fontsize=12)
    axes[0].set_title('A: Single Platform Availability by Timepoint', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(platforms, fontsize=11)
    axes[0].legend(frameon=True, fontsize=10)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                axes[0].annotate(f'{int(h)}',
                                 xy=(rect.get_x() + rect.get_width() / 2, h),
                                 xytext=(0, 3), textcoords="offset points",
                                 ha='center', va='bottom', fontsize=9, fontweight='bold')

    comb_labels = [
        "Metab only", "Ngh only", "Prot only",
        "Metab + Ngh", "Metab + Prot", "Ngh + Prot", "All Three"
    ]
    comb_keys_overall = [
        "Metabolon only", "Nightingale only", "Proteomics only",
        "Metabolon + Nightingale", "Metabolon + Proteomics", "Nightingale + Proteomics",
        "All Three (Metab + Ngh + Prot)"
    ]
    comb_keys_delta = [
        "Metabolon Delta only", "Nightingale Delta only", "Proteomics Delta only",
        "Metabolon + Nightingale Delta", "Metabolon + Proteomics Delta", "Nightingale + Proteomics Delta",
        "All Three Delta"
    ]

    y = np.arange(len(comb_labels))
    counts_ov = [(master_df["omics_combination"] == k).sum() for k in comb_keys_overall]
    counts_dt = [(master_df["delta_combination"] == k).sum() for k in comb_keys_delta]

    axes[1].barh(y - 0.18, counts_ov, height=0.35, label='Overall (Any Sample)', color='#7570b3')
    axes[1].barh(y + 0.18, counts_dt, height=0.35, label='Paired Delta (Trajectory)', color='#1b9e77')

    axes[1].set_yticks(y)
    axes[1].set_yticklabels(comb_labels, fontsize=11)
    axes[1].set_xlabel('Number of Participants', fontsize=12)
    axes[1].set_title('B: Multi-Omics Overlap (Mutually Exclusive)', fontsize=13, fontweight='bold')
    axes[1].legend(frameon=True, fontsize=10)
    axes[1].grid(axis='x', linestyle='--', alpha=0.5)

    for idx, (c_o, c_d) in enumerate(zip(counts_ov, counts_dt)):
        if c_o > 0:
            axes[1].text(c_o + 2, idx - 0.18, f'{int(c_o)}', va='center', fontsize=9, fontweight='bold', color='#453b8a')
        if c_d > 0:
            axes[1].text(c_d + 2, idx + 0.18, f'{int(c_d)}', va='center', fontsize=9, fontweight='bold', color='#0e5943')

    plt.tight_layout()
    fig_path = os.path.join(output_dir, "flow_diagram_overlap.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved visual summary plot to: {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate participant master sheet and flow diagram statistics.")
    parser.add_argument("--env-file", default=".env", help="Path to .env configuration file (default: .env)")
    parser.add_argument("--output-dir", default=os.path.join(os.environ.get("OUTPUT_ROOT", "."), "participant_flow"),
                        help="Directory to save output files (default: $OUTPUT_ROOT/participant_flow, else ./participant_flow)")
    args = parser.parse_args()

    parse_env_file(args.env_file)

    working_dir = os.environ.get("WORKINGDIR", ".")
    clinical_dir = os.environ.get("CLINICALDIR", ".")
    metabolon_dir = os.environ.get("METABOLONDIR", working_dir)
    olink_dir = os.environ.get("OLINKDIR", ".")
    metaboprep_olink = os.environ.get("METABOPREP_OLINK", ".")
    ngh_dir = os.environ.get("NGHDIR", ".")
    data_dir = os.environ.get("DATADIR", ".")

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("RUNNING OMACS FLOW DIAGRAM & MASTER SHEET GENERATOR")
    print("=" * 60)
    print(f"Working directory:      {working_dir}")
    print(f"Clinical directory:     {clinical_dir}")
    print(f"Metabolon directory:    {metabolon_dir}")
    print(f"Nightingale directory:  {ngh_dir}")
    print(f"Olink directory:        {olink_dir}")
    print(f"Metaboprep Olink dir:   {metaboprep_olink}")
    print(f"Output directory:       {out_dir}")
    print("=" * 60 + "\n")

    pre_qc_metab_df, metab_df = load_metabolon_data(working_dir, metabolon_dir, data_dir, clinical_dir)
    pre_qc_ngh_df, ngh_df = load_nightingale_data(ngh_dir, working_dir, data_dir)
    pre_qc_prot_df, prot_df = load_proteomics_data(olink_dir, metaboprep_olink, working_dir, data_dir)
    clin_dict = load_clinical_cohort(clinical_dir, working_dir, metabolon_dir)

    master_df = build_omics_flags(pre_qc_metab_df, metab_df, pre_qc_ngh_df, ngh_df, pre_qc_prot_df, prot_df, clin_dict)

    master_path = os.path.join(out_dir, "omacs_omics_master_sheet.csv")
    master_df.to_csv(master_path, index=False)
    print(f"\n[SUCCESS] Master sheet written to: {master_path}")
    print(f"  -> Total participants in master sheet: {len(master_df)}")

    # Save Proteomics technical replicates table if present
    if hasattr(pre_qc_prot_df, "attrs") and "replicates_df" in pre_qc_prot_df.attrs:
        rep_csv = os.path.join(out_dir, "proteomics_duplicate_replicates.csv")
        pre_qc_prot_df.attrs["replicates_df"].to_csv(rep_csv, index=False)
        print(f"[SUCCESS] Proteomics technical duplicate replicates saved to: {rep_csv}")

    if hasattr(pre_qc_prot_df, "attrs") and "qc_excluded_df" in pre_qc_prot_df.attrs:
        excl_csv = os.path.join(out_dir, "proteomics_qc_excluded_samples.csv")
        pre_qc_prot_df.attrs["qc_excluded_df"].to_csv(excl_csv, index=False)
        print(f"[SUCCESS] Proteomics QC-excluded samples saved to: {excl_csv}")

    t1_228_path = os.path.join(out_dir, "table_one_cohort_228.csv")
    master_df[master_df["has_metab"] == 1].to_csv(t1_228_path, index=False)
    print(f"[SUCCESS] Table 1 cohort dataset (N = {(master_df['has_metab']==1).sum()}) written to: {t1_228_path}")

    t1_230_path = os.path.join(out_dir, "table_one_cohort_230.csv")
    master_df.to_csv(t1_230_path, index=False)
    print(f"[SUCCESS] Base study cohort dataset (N = {len(master_df)}) written to: {t1_230_path}")

    # Generate complete outcomes_predictors_230.csv
    pred_orig_path = os.path.join(working_dir, "outcomes_predictors.csv")
    if not os.path.exists(pred_orig_path):
        pred_orig_path = os.path.join(metabolon_dir, "outcomes_predictors.csv")

    if os.path.exists(pred_orig_path):
        try:
            orig_df = pd.read_csv(pred_orig_path, low_memory=False)
            orig_sids = set(orig_df["studyid"].apply(clean_studyid))
            all_sids = set(master_df["studyid"].dropna().unique())
            missing_sids = all_sids - orig_sids

            if len(missing_sids) > 0:
                print(f"[INFO] Expanding clinical predictors from {len(orig_df)} to {len(all_sids)} participants (adding {len(missing_sids)} participants)...")
                extra_rows = []
                for msid in missing_sids:
                    new_row = {col: np.nan for col in orig_df.columns}
                    new_row["studyid"] = msid
                    c_info = clin_dict.get(msid, {})
                    for k, v in c_info.items():
                        if k in new_row:
                            new_row[k] = v
                    extra_rows.append(new_row)
                extra_df = pd.DataFrame(extra_rows)
                pred_230_df = pd.concat([orig_df, extra_df], ignore_index=True)
            else:
                pred_230_df = orig_df.copy()

            # Ensure postop_creatinine is included if available
            if "postop_creatinine" not in pred_230_df.columns:
                creat_candidates = [
                    os.path.join(clinical_dir, "creatinine.csv"),
                    os.path.join(working_dir, "creatinine.csv"),
                    os.path.join(data_dir, "creatinine.csv"),
                ]
                creat_path = next((p for p in creat_candidates if os.path.exists(p)), None)
                if creat_path:
                    try:
                        creat_df = pd.read_csv(creat_path)
                        post_col = "measurement_2" if "measurement_2" in creat_df.columns else ("postop_creatinine" if "postop_creatinine" in creat_df.columns else None)
                        if post_col and "studyid" in creat_df.columns:
                            creat_df["studyid_clean"] = creat_df["studyid"].apply(clean_studyid)
                            c_map = dict(zip(creat_df["studyid_clean"], creat_df[post_col]))
                            pred_230_df["postop_creatinine"] = pred_230_df["studyid"].apply(clean_studyid).map(c_map)
                            print(f"[INFO] Joined post-op creatinine into clinical predictors from: {creat_path}")
                    except Exception as e:
                        print(f"[WARNING] Could not join postop_creatinine: {e}")

            pred_230_path = os.path.join(out_dir, "outcomes_predictors_230.csv")
            pred_230_df.to_csv(pred_230_path, index=False)
            print(f"[SUCCESS] Saved updated clinical predictors dataset (N = {len(pred_230_df)}) to: {pred_230_path}")
        except Exception as e:
            print(f"[WARNING] Could not expand clinical predictors: {e}")

    summary_df = generate_flow_summary_table(master_df)
    summary_path = os.path.join(out_dir, "flow_diagram_summary_counts.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"[SUCCESS] Flow diagram counts written to: {summary_path}")

    print_and_save_report(master_df, summary_df, out_dir,
                          pre_qc_metab_df, metab_df,
                          pre_qc_ngh_df, ngh_df,
                          pre_qc_prot_df, prot_df)

    generate_overlap_figure(master_df, out_dir)

    print("\nAll tasks completed successfully!\n")


if __name__ == "__main__":
    main()
