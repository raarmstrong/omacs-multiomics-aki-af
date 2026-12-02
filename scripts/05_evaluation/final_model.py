# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/final_model.py
#
# Final elastic-net headline models (HEADLINE_MODELS in omacs_data_loader.py) fitted on all patients, after
# checking that the pipeline reproduces the cross-validated fold AUCs of models_prot.py: coefficients, odds
# ratios, recalibrated intercept and bootstrap selection/coefficient stability.
#
# Reads:  data via omacs_data_loader, models_prot/ (nested_cv_results_pipeline_*)
# Writes: final_models/final_model_<outcome>_<timepoint>_{coefficients,bootstrap}.csv and .joblib
# Step:   final_model (run_all.py)
# --------------------------------------------------------------------------------------------------

# Final models: refits each elastic-net headline model (HEADLINE_MODELS in omacs_data_loader.py) on all patients
# and exports its coefficients. Random forest headline models have no coefficients and are skipped.
#
# For each model:
# 1. Check: cross-validates the pipeline from omacs_data_loader.prot_pipeline() and compares the per-fold AUCs with
#    models_prot.py's file. Stops if they differ, because the coefficients would not belong to the evaluated model.
# 2. Fits on all patients and writes final_model_<outcome>_<timepoint>_coefficients.csv: the selected proteins and
#    clinical terms with coefficient and odds ratio, the intercept, and the intercept recalibrated to the population
#    prevalence (target_prevalence()), which gives the probabilities used everywhere else.
# 3. Bootstrap (--n-boot resamples of patients, default 500): refits the whole pipeline, protein selection
#    included, and writes final_model_<outcome>_<timepoint>_bootstrap.csv: how often each protein is selected,
#    how often each coefficient is non-zero, and the median and 2.5-97.5 percentiles of each coefficient
#    (0 when not selected).
#
# Scale of the coefficients: proteins are rank-normalised to a standard normal (QuantileTransformer), clinical
# numeric variables imputed and standardised, categories one-hot with the first level dropped. A coefficient is the
# change in log-odds per 1 SD of the transformed feature. The model is trained with balanced class weights, so its
# intercept corresponds to a prevalence of 50%; adding logit(target prevalence) recalibrates it.
#
# The fitted pipeline is saved with joblib for external validation. It holds per-protein quantiles of the
# training data, so keep it with the data, not in the public repository.
#
# Usage:
#     python final_model.py                 # every elastic-net headline model, 500 bootstrap resamples
#     python final_model.py --n-boot 0      # no bootstrap

import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_validate

from omacs_data_loader import (
    output_path, get_cv_strategy, n_jobs, target_prevalence, olink_names, prot_file, prot_model_data, prot_design,
    prot_pipeline, transformed_feature_names, feature_label, HEADLINE_MODELS, EN
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def coefficients(fitted, final_prot_cols, clin_num, clin_cat):
    names = transformed_feature_names(fitted, final_prot_cols, clin_num, clin_cat)
    clf = fitted.steps[-1][1]
    return dict(zip(names, clf.coef_[0])), float(clf.intercept_[0])


def fit_resample(pipe, X, y, seed, final_prot_cols, clin_num, clin_cat):
    """Coefficients of the pipeline refitted on a bootstrap resample of patients (None if one class is missing)."""
    idx = np.random.RandomState(seed).randint(0, len(X), len(X))
    yb = y.iloc[idx]
    if yb.nunique() < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = clone(pipe).fit(X.iloc[idx], yb)
    return coefficients(fitted, final_prot_cols, clin_num, clin_cat)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=500, help="bootstrap resamples (0 for none; default 500)")
    ap.add_argument("--skip-check", action="store_true", help="do not compare cross-validated AUCs with models_prot.py")
    a = ap.parse_args()

    out_dir = output_path("final_models")
    os.makedirs(out_dir, exist_ok=True)
    oid_to_name = olink_names()
    df, final_prot_cols, base_covar_cols = prot_model_data()
    prot_set = set(final_prot_cols)

    for outcome, headlines in HEADLINE_MODELS.items():
        for h in headlines:
            if h["model"] != EN:
                print(f"{outcome} {h['timepoint']}: {h['model']} has no coefficients; skipped")
                continue
            tp, k = h["timepoint"], h["k"]
            tag = f"{outcome}_{tp}"
            X, y, _, clin_num, clin_cat = prot_design(df, final_prot_cols, base_covar_cols, outcome, tp)
            pipe = prot_pipeline("Combined", EN, k, final_prot_cols, clin_num, clin_cat, len(X))
            print(f"\n== {outcome} {tp}: Combined elastic net, k={k}; {len(X)} patients, {int(y.sum())} cases, "
                  f"{len(clin_num)} numeric and {len(clin_cat)} categorical clinical variables")

            # 1. the pipeline must reproduce the cross-validated model
            if not a.skip_check:
                cv = cross_validate(pipe, X, y, cv=get_cv_strategy(), scoring="roc_auc", n_jobs=n_jobs())
                saved = pd.read_csv(prot_file("nested_cv_results_pipeline", "Combined", EN, outcome, tp, k))["test_roc_auc"]
                diff = np.max(np.abs(cv["test_score"] - saved.to_numpy()))
                print(f"Check against models_prot.py: mean AUC {cv['test_score'].mean():.4f} vs {saved.mean():.4f}; "
                      f"max |fold difference| {diff:.2e}")
                if diff > 1e-6:
                    raise SystemExit("The pipeline does not reproduce models_prot.py's folds; coefficients not exported. "
                                     "Check prot_pipeline()/prot_design() against models_prot.py.")

            # 2. final model on all patients
            final = clone(pipe).fit(X, y)
            coefs, intercept = coefficients(final, final_prot_cols, clin_num, clin_cat)
            rho = target_prevalence(outcome)
            rows = [{"term": "(intercept, 50% prevalence)", "label": "", "type": "intercept", "coefficient": intercept,
                     "odds_ratio": np.nan},
                    {"term": f"(intercept, recalibrated to {rho:.0%})", "label": "", "type": "intercept",
                     "coefficient": intercept + np.log(rho / (1 - rho)), "odds_ratio": np.nan}]
            for term, c in coefs.items():
                rows.append({"term": term, "label": feature_label(term, oid_to_name, max_len=60),
                             "type": "protein" if term in prot_set else "clinical", "coefficient": c,
                             "odds_ratio": np.exp(c)})
            table = pd.DataFrame(rows)
            body = table.iloc[2:].assign(_abs=lambda d: d["coefficient"].abs()) \
                .sort_values(["type", "_abs"], ascending=[False, False]).drop(columns="_abs")
            table = pd.concat([table.iloc[:2], body], ignore_index=True)
            table.to_csv(os.path.join(out_dir, f"final_model_{tag}_coefficients.csv"), index=False)
            joblib.dump(final, os.path.join(out_dir, f"final_model_{tag}.joblib"))
            print("Selected proteins: " + ", ".join(
                f"{r.label} {r.coefficient:+.3f}" for r in body[body["type"] == "protein"].itertuples()))
            print(f"Non-zero clinical terms: {int((body.loc[body['type'] == 'clinical', 'coefficient'] != 0).sum())} "
                  f"of {int((body['type'] == 'clinical').sum())}")

            # 3. bootstrap stability
            if a.n_boot > 0:
                boots = joblib.Parallel(n_jobs=n_jobs())(
                    joblib.delayed(fit_resample)(pipe, X, y, seed, final_prot_cols, clin_num, clin_cat)
                    for seed in range(a.n_boot))
                boots = [b for b in boots if b is not None]
                terms = sorted(set().union(*boots), key=lambda t: (t not in prot_set, t))
                mat = pd.DataFrame([{t: b.get(t, 0.0) for t in terms} for b in boots])
                present = pd.DataFrame([{t: t in b for t in terms} for b in boots])
                stab = pd.DataFrame({
                    "term": terms,
                    "label": [feature_label(t, oid_to_name, max_len=60) for t in terms],
                    "type": ["protein" if t in prot_set else "clinical" for t in terms],
                    "in_final_model": [t in coefs and coefs[t] != 0 for t in terms],
                    "prop_selected": present.mean().to_numpy(),
                    "prop_nonzero": (mat != 0).mean().to_numpy(),
                    "coef_median": mat.median().to_numpy(),
                    "coef_p2.5": mat.quantile(0.025).to_numpy(),
                    "coef_p97.5": mat.quantile(0.975).to_numpy(),
                }).sort_values(["type", "prop_nonzero"], ascending=[False, False])
                stab.to_csv(os.path.join(out_dir, f"final_model_{tag}_bootstrap.csv"), index=False)
                top = stab[(stab["type"] == "protein") & (stab["prop_selected"] >= 0.2)]
                print(f"Bootstrap ({len(boots)} resamples), proteins selected in >= 20%: " + ", ".join(
                    f"{r.label} {r.prop_selected:.2f}" for r in top.itertuples()))

    print(f"\nFinal models written to {out_dir}")


if __name__ == "__main__":
    main()
