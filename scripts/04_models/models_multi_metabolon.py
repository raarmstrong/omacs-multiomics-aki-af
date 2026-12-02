# --------------------------------------------------------------------------------------------------
# scripts/04_models/models_multi_metabolon.py
#
# Elastic net and random forest models for postoperative AKI (kidneyinj) and AF (af2) at baseline,
# postoperative and delta timepoints: clinical-only, omic-only and combined (clinical + omic) feature sets,
# omic features chosen by SelectKBest (k = 5, 10, 20, 50) inside 20 x 3-fold cross-validation.
# Omic features: Olink proteins and Metabolon metabolites together.
#
# Reads:  omacs_data_loader.get_multi_data(), OUTCOMES_FILE
# Writes: models_multi_metabolon/: per-fold results (nested_cv_results_pipeline_*), summary over configurations
#         (summary_results_*), out-of-fold predictions (dca_data_*), feature selection counts (feature_consistency_*)
# Step:   models_multi_metabolon (run_all.py)
# --------------------------------------------------------------------------------------------------

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion, make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression, BayesianRidge
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import QuantileTransformer, StandardScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import SimpleImputer, IterativeImputer

from sklearn.metrics import recall_score, precision_score, f1_score, balanced_accuracy_score

# Import custom data loader
from omacs_data_loader import (
    output_path, get_cv_strategy, target_prevalence, n_jobs,
    get_multi_data, get_features_for_timepoint, RankInverseNormalTransformer, generate_dca_data, recalibrate_probabilities,
    get_calibrated_scorers
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# --- Load and Preprocess Data ---
df, final_metab_cols, cont_metab_cols, binary_metab_cols, final_prot_cols, base_covar_cols, outcome_cols = get_multi_data()

all_omics_cols = final_metab_cols + final_prot_cols
output_dir = output_path("models_multi_metabolon")
os.makedirs(output_dir, exist_ok=True)

# Results storage
summary_results = []

for outcome_col in ['kidneyinj', 'af2']:
    # Population prevalence for recalibration (AKI 25%, AF 35%)
    target_rho = target_prevalence(outcome_col)
    scoring = get_calibrated_scorers(target_rho)

    for timepoint in ['bl', 'post_op', 'delta']:
        print(f"\n======== Processing: {outcome_col} | {timepoint} (Target Rho: {target_rho}) ========")
        
        df_tp = df[df['timepoint_group'] == timepoint].copy()

        # Define features for this specific timepoint
        current_covar_cols = get_features_for_timepoint(base_covar_cols, timepoint)
        advanced_impute_cols = [col for col in current_covar_cols if col in ['a21a20actualcreatinineattimeofsu', 'postop_creatinine', 'on_pump', 'cpb_time', 'xc_time']]  # kept regardless of missingness (CPB variables only when adjusting)

        
        # Filter clinical features with >10% missingness
        missing_clinical = df_tp[current_covar_cols].isnull().mean()
        current_covar_cols_filtered = [col for col in current_covar_cols if missing_clinical[col] <= 0.1 or col in advanced_impute_cols]
        
        all_current_features = all_omics_cols + current_covar_cols_filtered

        # X, y preparation
        if outcome_col == 'delirium':
            y = df_tp[outcome_col].apply(lambda x: 1 if x == True else 0)
        elif outcome_col in ['death_yr1', 'kidneyinj_2plus']:
            y = df_tp[outcome_col]
        else:
            y = df_tp[outcome_col].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)

        X = df_tp[all_current_features]

        # Missingness check
        keep_idx = X.isnull().mean(axis=1) <= 0.8
        X, y = X.loc[keep_idx], y.loc[keep_idx]

        # Domain Preprocessors
        samples = X.shape[0]
        metab_cont_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("rint", RankInverseNormalTransformer())])
        prot_pipe = Pipeline([("imp", SimpleImputer(strategy='mean')), ("qnorm", QuantileTransformer(output_distribution='normal', n_quantiles=min(samples, 1000), subsample=1e5, random_state=42))])
        
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        clin_num_cols = [col for col in current_covar_cols_filtered if col in num_cols]
        clin_cat_cols = [col for col in current_covar_cols_filtered if col not in clin_num_cols]
        
        clin_num_pipe = Pipeline([
            ("imputer", IterativeImputer(
                estimator=BayesianRidge(), 
                max_iter=10, 
                min_value=0.0, 
                imputation_order='ascending', 
                random_state=42)), 
            ("scaler", StandardScaler())])
        clin_cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("encoder", OneHotEncoder(drop='first'))])

        omics_prep = ColumnTransformer([
            ("m_cont", metab_cont_pipe, cont_metab_cols),
            ("m_bin", "passthrough", binary_metab_cols),
            ("p_cont", prot_pipe, final_prot_cols)
        ])

        for k_val in [5, 10, 20, 50]:
            omics_selector = Pipeline([("prep", omics_prep), ("select", SelectKBest(score_func=f_classif, k=k_val))])

            pipelines = {
                "Combined": ColumnTransformer([
                    ("omics_select", omics_selector, all_omics_cols),
                    ("clin_num", clin_num_pipe, clin_num_cols),
                    ("clin_cat", clin_cat_pipe, clin_cat_cols)
                ], remainder="drop"),
                "Clinical": ColumnTransformer([
                    ("clin_num", clin_num_pipe, clin_num_cols),
                    ("clin_cat", clin_cat_pipe, clin_cat_cols)
                ]),
                "Multi": ColumnTransformer([
                    ("omics_select", omics_selector, all_omics_cols)
                ], remainder="drop")
            }

            for pipe_name, pre_pipe in pipelines.items():
                for model_name, model in {
                    "ElasticNet": LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000, l1_ratio=0.5, C=1, class_weight="balanced", random_state=42),
                    "RandomForest": RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=1, max_depth=10, class_weight="balanced", max_features="sqrt", max_samples=0.8, min_samples_leaf=5, min_samples_split=10)
                }.items():
                    print(f"Running {pipe_name} | {model_name} | k={k_val}")
                    pipe = make_pipeline(pre_pipe, model)
                    cv_strategy = get_cv_strategy()
                    
                    cv_results = cross_validate(pipe, X=X, y=y, cv=cv_strategy, scoring=scoring, return_train_score=True, n_jobs=n_jobs(), return_estimator=True)
                    
                    # DCA Data Generation
                    if pipe_name in ["Combined", "Clinical"]:
                        # Pass target_rho for recalibration of exported probabilities
                        dca_df = generate_dca_data(pipe, X, y, df_tp.loc[keep_idx, 'studyid'], cv_strategy, target_rho=target_rho,
                                               fitted_estimators=cv_results["estimator"])
                        dca_df.to_csv(os.path.join(output_dir, f"dca_data_{pipe_name}_{model_name}_{outcome_col}_{timepoint}_{k_val}.csv"), index=False)

                    # Consistency
                    if pipe_name in ["Combined", "Multi"]:
                        all_selected_features = []
                        for fold_model in cv_results["estimator"]:
                            # Navigate through the pipeline to find SelectKBest support
                            # Combined: pipeline -> columntransformer -> omics_select (pipeline) -> select
                            # Multi: pipeline -> columntransformer -> omics_select (pipeline) -> select
                            select_k_best = fold_model.named_steps["columntransformer"].named_transformers_["omics_select"].named_steps["select"]
                            mask = select_k_best.get_support()
                            input_names = cont_metab_cols + binary_metab_cols + final_prot_cols
                            all_selected_features.extend(np.array(input_names)[mask])
                        
                        if all_selected_features:
                            feature_counts = Counter(all_selected_features)
                            pd.DataFrame.from_dict(feature_counts, orient='index', columns=['count']).to_csv(
                                os.path.join(output_dir, f"feature_consistency_{pipe_name}_{model_name}_{outcome_col}_{timepoint}_{k_val}.csv")
                            )

                    # Aggregate scores
                    cv_results_df = pd.DataFrame(cv_results)
                    
                    # Export per-fold results for significance testing
                    fold_filename = f"nested_cv_results_pipeline_{pipe_name}_{model_name}_{outcome_col}_{timepoint}_{k_val}.csv"
                    cv_results_df.to_csv(os.path.join(output_dir, fold_filename), index=False)

                    mean_scores = cv_results_df.filter(like="test_").mean().round(2)
                    std_scores = cv_results_df.filter(like="test_").std().round(2)

                    summary = {
                        "pipeline": pipe_name, "model": model_name, "outcome": outcome_col,
                        "timepoint": timepoint, "n_cases": y.sum(), "n_controls": len(y) - y.sum(), "k_val": k_val
                    }
                    for metric in mean_scores.index:
                        summary[f"{metric}_mean"] = mean_scores[metric]
                        summary[f"{metric}_std"] = std_scores[metric]
                    summary_results.append(summary)

summary_results_df = pd.DataFrame(summary_results)
summary_results_df.to_csv(os.path.join(output_dir, "summary_results_multiomics_all_k.csv"), index=False)
print(f"Analysis complete. Results saved to {output_dir}")
