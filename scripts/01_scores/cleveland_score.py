# --------------------------------------------------------------------------------------------------
# scripts/01_scores/cleveland_score.py
#
# Cleveland Clinic Score for AKI (Thakar 2005) for every patient. Variable mapping: Supplementary Table 2.
#
# Reads:  CLINICALDIR/risk_score_variables.xlsx
# Writes: risk_scores/omacs_cleveland_scores.csv
# Step:   cleveland_score (run_all.py)
# --------------------------------------------------------------------------------------------------

import os

import pandas as pd
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CLIN_FILE = os.path.join(os.environ.get("CLINICALDIR", "."), "risk_score_variables.xlsx")
OUT_DIR = os.path.join(os.environ.get("OUTPUT_ROOT", "."), "risk_scores")
os.makedirs(OUT_DIR, exist_ok=True)

def calculate_cleveland_score(df):
    """
    Refined Cleveland (Thakar) Score calculation based on 
    actual database string patterns and data distributions.
    """
    scores = pd.Series(0, index=df.index)

    # 1. Female gender (Weight: 1)
    scores += df['a107sex'].apply(lambda x: 1 if '2. Female' in str(x) else 0)

    # 2. Congestive heart failure (Weight: 1)
    # Mapping NYHA 3 or 4
    scores += df['a202dyspnoeastatuspresurgery'].apply(
        lambda x: 1 if any(val in str(x) for val in ['3.', '4.']) else 0
    )

    # 3. LVEF < 35% (Weight: 1)
    # LVEF in %; missing or non-numeric values score 0
    def score_lvef(val):
        try:
            num = float(val)
            if 0 < num < 35: return 1
            return 0
        except:
            return 0
    scores += df['a227leftventricularfunction'].apply(score_lvef)

    # 4. Preoperative IABP (Weight: 2)
    scores += df['a23a301intraaorticballoonpumpuse'].apply(lambda x: 2 if '1.' in str(x) else 0)

    # 5. COPD / Pulmonary Disease (Weight: 1)
    # Catches '1. COAD/emphysema' or '1. Chronic pulmonary...'
    scores += df['a213historyofpulmonarydisease'].apply(lambda x: 1 if '1.' in str(x) else 0)

    # 6. Diabetes with insulin (Weight: 1)
    scores += df['a209diabetesmanagement'].apply(lambda x: 1 if '3. Insulin' in str(x) else 0)

    # 7. Previous cardiac surgery (Weight: 1)
    # Check if string contains any digit 1-5, or isn't '0. No...'
    def score_redo(val):
        s = str(val)
        if s == 'nan' or '0.' in s: return 0
        return 1
    scores += df['a207previouscardiacsurgery'].apply(score_redo)

    # 8. Emergency surgery (Weight: 2)
    # Including '4. Salvage' as part of the Emergency weight
    scores += df['a235operativeurgency'].apply(
        lambda x: 2 if any(val in str(x) for val in ['3. Emergency', '4. Salvage']) else 0
    )

    # 9. Surgery type (CABG=0, Valve=1, CABG+Valve=2, Other=2)
    def score_surgery(row):
        is_cabg = '1. Yes' in str(row['a31a11cabg'])
        is_valve = '1. Yes' in str(row['a31a12valve'])
        is_other = '1. Yes' in str(row['a31a14othercardiacprocedures'])
        
        if is_cabg and is_valve: return 2
        if is_other: return 2
        if is_valve: return 1
        return 0
    
    scores += df.apply(score_surgery, axis=1)

    # 10. Preoperative Creatinine
    # Convert umol/L to mg/dL. 
    # Missing, non-numeric or 0.0 values score 0.
    def score_creatinine(creat_umol):
        try:
            val = float(creat_umol)
            if val <= 0: return 0 # Handle erroneous 0.0 entries
            mgdl = val / 88.4
            if mgdl >= 2.1: return 5
            if mgdl >= 1.2: return 2
            return 0
        except:
            return 0

    scores += df['a21a20actualcreatinineattimeofsu'].apply(score_creatinine)

    return scores

if __name__ == "__main__":
    df = pd.read_excel(CLIN_FILE)
    df['cleveland_score'] = calculate_cleveland_score(df)
    df = df[['studyid', 'cleveland_score']]
    print(df['cleveland_score'].value_counts().sort_index())
    print(df['cleveland_score'].describe())
    print(df['cleveland_score'].value_counts(normalize=True).sort_index())
    df[['studyid', 'cleveland_score']].to_csv(os.path.join(OUT_DIR, 'omacs_cleveland_scores.csv'), index=False)
    print(df['cleveland_score'].isna().sum())
    print(df['studyid'].nunique())
    print(df['studyid'].dtype)