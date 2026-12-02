# --------------------------------------------------------------------------------------------------
# scripts/01_scores/poaf_score.py
#
# POAF score for postoperative AF (Mariscalco 2014; eGFR by CKD-EPI 2021). Mapping: Supplementary Table 3.
#
# Reads:  CLINICALDIR/risk_score_variables.xlsx
# Writes: risk_scores/omacs_poaf_scores.csv
# Step:   poaf_score (run_all.py)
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

def calculate_egfr_2021(creatinine_umol, age, sex_str):
    """
    Calculates eGFR using the CKD-EPI 2021 creatinine equation (race-free).
    Expects creatinine in umol/L, age in years, and sex_str as a string.
    """
    try:
        creat_val = float(creatinine_umol)
        age_val = float(age)
        if creat_val <= 0 or np.isnan(creat_val) or np.isnan(age_val):
            return np.nan
        
        # Convert umol/L to mg/dL
        scr = creat_val / 88.4
        
        is_female = '2. Female' in str(sex_str)
        
        if is_female:
            kappa = 0.7
            alpha = -0.241
            sex_factor = 1.012
        else:
            kappa = 0.9
            alpha = -0.302
            sex_factor = 1.0
            
        scr_kappa = scr / kappa
        term1 = min(scr_kappa, 1) ** alpha
        term2 = max(scr_kappa, 1) ** -1.200
        term3 = 0.9938 ** age_val
        
        egfr = 142 * term1 * term2 * term3 * sex_factor
        return egfr
    except:
        return np.nan

def calculate_poaf_score(df):
    """
    POAF score calculation based on Mariscalco et al. (2014).
    Points: 0-9.
    """
    scores = pd.Series(0, index=df.index)
    
    # 1. Age (60-69: 1, 70-79: 2, >= 80: 3)
    def score_age(age):
        try:
            val = float(age)
            if 60 <= val < 70: return 1
            if 70 <= val < 80: return 2
            if val >= 80: return 3
            return 0
        except:
            return 0
    scores += df['ageatop'].apply(score_age)
    
    # 2. COPD (1 point)
    scores += df['a213historyofpulmonarydisease'].apply(lambda x: 1 if '1.' in str(x) else 0)
    
    # 3. Renal Function (eGFR < 15 or dialysis) (1 point)
    def score_renal(row):
        # check dialysis first
        dialysis_str = str(row.get('a21a21renalfunctiondialysis', ''))
        if any(val in dialysis_str for val in ['1.', '2.', '3.']):
            return 1
            
        egfr = calculate_egfr_2021(
            row.get('a21a20actualcreatinineattimeofsu'),
            row.get('ageatop'),
            row.get('a107sex')
        )
        if not np.isnan(egfr) and egfr < 15:
            return 1
        return 0
    scores += df.apply(score_renal, axis=1)
    
    # 4. Emergency Operation (1 point)
    scores += df['a235operativeurgency'].apply(
        lambda x: 1 if any(val in str(x) for val in ['3. Emergency', '4. Salvage']) else 0
    )
    
    # 5. Preoperative IABP (1 point)
    scores += df['a23a301intraaorticballoonpumpuse'].apply(lambda x: 1 if '1.' in str(x) else 0)
    
    # 6. LV Function < 30% (1 point)
    def score_lvef(val):
        try:
            num = float(val)
            if 0 < num < 30: return 1
            return 0
        except:
            return 0
    scores += df['a227leftventricularfunction'].apply(score_lvef)
    
    # 7. Any heart valve surgery (1 point)
    scores += df['a31a12valve'].apply(lambda x: 1 if '1. Yes' in str(x) else 0)
    
    return scores

if __name__ == "__main__":
    df = pd.read_excel(CLIN_FILE)
    df['poaf_score'] = calculate_poaf_score(df)
    
    print("POAF Score Distribution:")
    print(df['poaf_score'].value_counts().sort_index())
    print("\nSummary Statistics:")
    print(df['poaf_score'].describe())
    print("\nPercentage Distribution:")
    print(df['poaf_score'].value_counts(normalize=True).sort_index() * 100)
    
    # Save output
    df[['studyid', 'poaf_score']].to_csv(os.path.join(OUT_DIR, 'omacs_poaf_scores.csv'), index=False)
    print("\nResults saved to omacs_poaf_scores.csv")
    print(f"Total processed patients: {len(df)}")
    print(f"Unique study IDs: {df['studyid'].nunique()}")
