# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/shap_importance.py
#
# SHAP feature importance for the headline AKI models (HEADLINE_MODELS in omacs_data_loader.py), refitted on
# all patients with the cross-validated pipelines of models_prot.py.
#
# Reads:  data via omacs_data_loader
# Writes: shap_<pipeline>_<timepoint>.png, shap_importance/shap_importance_<pipeline>_<timepoint>.csv (bypass variables
#         as one feature) and shap_importance/shap_importance_<pipeline>_<timepoint>_ungrouped.csv
# Step:   shap_importance (run_all.py)
# --------------------------------------------------------------------------------------------------

# Refits the headline proteomic models (HEADLINE_MODELS in omacs_data_loader.py) on all patients, with the
# cross-validated pipelines of models_prot.py, and plots SHAP explanations: Combined and Prot with the headline
# classifier and k, Clinical with the clinical comparator. The bypass variables are shown as one feature.

import os
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import warnings
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

from omacs_data_loader import (
    output_path, n_jobs, olink_names, prot_model_data, prot_design, prot_pipeline, transformed_feature_names,
    feature_label, HEADLINE_MODELS, RF
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

outcome_col = 'kidneyinj'
output_dir = output_path("shap_importance")
os.makedirs(output_dir, exist_ok=True)
working_dir = output_path()

df, final_prot_cols, base_covar_cols = prot_model_data()
oid_to_name = olink_names()

BYPASS_FEATURES = ['on_pump', 'cpb_time', 'xc_time']  # shown as one feature (below)

for h in HEADLINE_MODELS[outcome_col]:
    timepoint = h['timepoint']
    X, y, _, clin_num, clin_cat = prot_design(df, final_prot_cols, base_covar_cols, outcome_col, timepoint)
    for pipe_name, model, k in [("Combined", h['model'], h['k']), ("Clinical", h['clinical_model'], 5),
                                ("Prot", h['model'], h['k'])]:
        print(f"Fitting {pipe_name} | {model} | {timepoint} | k={k} (N={len(X)}, cases={int(y.sum())})")
        pipe = prot_pipeline(pipe_name, model, k, final_prot_cols, clin_num, clin_cat, len(X))
        if model == RF:
            pipe.set_params(randomforestclassifier__n_jobs=n_jobs())  # parallel trees; same fit
        pipe.fit(X, y)

        feature_names = transformed_feature_names(pipe, final_prot_cols, clin_num, clin_cat)
        X_transformed = pipe.steps[0][1].transform(X)
        if sparse.issparse(X_transformed):
            X_transformed = X_transformed.toarray()
        clf = pipe.steps[-1][1]
        if model == RF:
            sv = shap.TreeExplainer(clf).shap_values(X_transformed)
            sv = sv[1] if isinstance(sv, list) else sv
            if sv.ndim == 3:  # newer shap: (samples, features, classes)
                sv = sv[:, :, 1]
        else:  # elastic net: SHAP values on the log-odds scale, coefficient x (value - mean)
            sv = shap.LinearExplainer(clf, X_transformed).shap_values(X_transformed)

        labels = [feature_label(f, oid_to_name) for f in feature_names]
        pd.DataFrame({'feature': feature_names, 'label': labels, 'mean_abs_shap': np.abs(sv).mean(axis=0)}) \
            .sort_values('mean_abs_shap', ascending=False) \
            .to_csv(os.path.join(output_dir, f"shap_importance_{pipe_name}_{timepoint}_ungrouped.csv"), index=False)

        # Bypass variables as one feature: bypass and cross-clamp minutes are strongly correlated and both 0 off
        # pump, so their separate SHAP values are large and largely cancel. SHAP values are additive, so their sum
        # is the bypass variables' joint contribution. Colour: bypass minutes.
        bypass = [i for i, f in enumerate(feature_names) if f in BYPASS_FEATURES]
        if bypass:
            colour = feature_names.index('cpb_time') if 'cpb_time' in feature_names else bypass[0]
            keep = [i for i in range(len(feature_names)) if i not in bypass]
            sv = np.column_stack([sv[:, keep], sv[:, bypass].sum(axis=1)])
            X_transformed = np.column_stack([X_transformed[:, keep], X_transformed[:, colour]])
            feature_names = [feature_names[i] for i in keep] + ['cardiopulmonary_bypass']
            labels = [labels[i] for i in keep] + ['Cardiopulmonary bypass']
        pd.DataFrame({'feature': feature_names, 'label': labels, 'mean_abs_shap': np.abs(sv).mean(axis=0)}) \
            .sort_values('mean_abs_shap', ascending=False) \
            .to_csv(os.path.join(output_dir, f"shap_importance_{pipe_name}_{timepoint}.csv"), index=False)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(sv, X_transformed, feature_names=labels, show=False)
        plt.title(f"SHAP: {pipe_name} - {timepoint}")
        plt.savefig(os.path.join(working_dir, f"shap_{pipe_name}_{timepoint}.png"), bbox_inches='tight')
        plt.close()

print(f"Analysis complete. Results in {output_dir}")
