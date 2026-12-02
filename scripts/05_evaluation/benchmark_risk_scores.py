# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/benchmark_risk_scores.py
#
# Existing risk score (CCS for AKI, POAF score for AF) on exactly the patients and folds of the headline
# proteomic models, against the combined and best clinical model at each headline timepoint (corrected
# resampled t-test).
#
# Reads:  risk_scores/, models_prot/ (dca_data_*, nested_cv_results_pipeline_*)
# Writes: models_prot/: <score>_vs_models_corrected_ttest.csv, <score>_<timepoint>_cv_fold_aucs.csv,
#         <score>_<timepoint>_cv_stable_results.csv
# Step:   benchmark_cleveland, benchmark_poaf (run_all.py)
# --------------------------------------------------------------------------------------------------

# Discrimination of an existing clinical score (Cleveland Clinic Score for AKI, POAF score for AF)
# on exactly the patients and cross-validation folds used by models_prot.py, compared with the
# Combined and Clinical models by the corrected resampled t-test (Nadeau & Bengio).
#
# Replaces earlier score scripts, which evaluated the score on a different
# (complete-case) sample, so its folds could not be paired with the model's folds.
#
# The patients and their order come from the model's DCA export, which lists the cross-validated
# sample in the order models_prot.py passed it to cross_validate(). Stratified splits depend only
# on the labels and their order, so get_cv_strategy() reproduces the model's 60 folds exactly.
#
# The comparators are the headline models (HEADLINE_MODELS in omacs_data_loader.py): at each of their timepoints,
# the Combined model and the best clinical model, on that timepoint's sample.
#
# Usage:
#     python benchmark_risk_scores.py --score cleveland   # AKI
#     python benchmark_risk_scores.py --score poaf        # AF

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from omacs_data_loader import output_path, get_cv_strategy, prot_file, HEADLINE_MODELS

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SCORE_OUTCOME = {"cleveland": "kidneyinj", "poaf": "af2"}
N_SPLITS = 3


def corrected_resampled_t_test(a, b):
    """Nadeau & Bengio corrected paired t-test for repeated k-fold CV (as in compare_prot.py)."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    corrected_var = np.var(d, ddof=1) * (1 / n + (1 / N_SPLITS) / (1 - 1 / N_SPLITS))
    if corrected_var == 0:
        return d.mean(), 0.0, 1.0
    t_stat = d.mean() / np.sqrt(corrected_var)
    return d.mean(), t_stat, 2 * stats.t.sf(abs(t_stat), n - 1)


def clean_id(x):
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", required=True, choices=sorted(SCORE_OUTCOME))
    a = ap.parse_args()
    outcome = SCORE_OUTCOME[a.score]
    results_dir = output_path("models_prot")
    score_col = f"{a.score}_score"
    score_path = output_path("risk_scores", f"omacs_{a.score}_scores.csv")
    scores = pd.read_csv(score_path)[["studyid", score_col]]
    scores["_id"] = scores["studyid"].map(clean_id)

    out_rows = []
    for h in HEADLINE_MODELS[outcome]:
        timepoint = h["timepoint"]
        # model sample, in cross-validation order
        sample = pd.read_csv(prot_file("dca_data", "Combined", h["model"], outcome, timepoint, h["k"]))
        sample["_id"] = sample["studyid"].map(clean_id)
        sample = sample.merge(scores.drop(columns="studyid").drop_duplicates("_id"), on="_id", how="left")
        n_missing = int(sample[score_col].isna().sum())
        if n_missing:
            raise SystemExit(f"{n_missing} of {len(sample)} patients in the {timepoint} model sample have no {a.score} score")

        y = sample["y_true"].to_numpy()
        s = sample[score_col].to_numpy(float)
        cv = get_cv_strategy()
        score_aucs = np.array([roc_auc_score(y[test], s[test]) for _, test in cv.split(np.zeros(len(y)), y)])

        for pipe, model, pipe_k in [("Combined", h["model"], h["k"]), ("Clinical", h["clinical_model"], 5)]:  # Clinical runs at k=5 only
            folds = pd.read_csv(prot_file("nested_cv_results_pipeline", pipe, model, outcome, timepoint, pipe_k))
            model_aucs = folds["test_roc_auc"].to_numpy()
            if len(model_aucs) != len(score_aucs):
                raise SystemExit(f"{pipe} {timepoint}: {len(model_aucs)} model folds vs {len(score_aucs)} score folds")
            diff, t_stat, p = corrected_resampled_t_test(model_aucs, score_aucs)
            out_rows.append({
                "score": a.score, "outcome": outcome, "timepoint": timepoint, "comparator": pipe,
                "model": model, "k": pipe_k, "n_patients": len(y), "n_cases": int(y.sum()), "n_folds": len(score_aucs),
                "score_auc_mean": score_aucs.mean(), "score_auc_sd": score_aucs.std(ddof=1),
                "score_auc_se": score_aucs.std(ddof=1) / np.sqrt(len(score_aucs)),
                "model_auc_mean": model_aucs.mean(), "model_auc_sd": model_aucs.std(ddof=1),
                "mean_auc_difference": diff, "t": t_stat, "p_corrected": p,
            })

        pd.DataFrame({"fold": np.arange(1, len(score_aucs) + 1), "auc": score_aucs}).to_csv(
            os.path.join(results_dir, f"{a.score}_{timepoint}_cv_fold_aucs.csv"), index=False)
        # the score needs no training, so its cross-validated value is the score itself (read by roc_curves.py)
        sample[["studyid", "y_true", score_col]].rename(columns={score_col: f"{a.score}_avg_score"}).to_csv(
            os.path.join(results_dir, f"{a.score}_{timepoint}_cv_stable_results.csv"), index=False)
        print(f"{a.score} score, {outcome}, {timepoint}: {len(y)} patients ({int(y.sum())} cases), {len(score_aucs)} paired folds")

    result = pd.DataFrame(out_rows)
    result.to_csv(os.path.join(results_dir, f"{a.score}_vs_models_corrected_ttest.csv"), index=False)
    print(result[["timepoint", "comparator", "model", "k", "score_auc_mean", "score_auc_sd", "model_auc_mean",
                  "model_auc_sd", "mean_auc_difference", "p_corrected"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
