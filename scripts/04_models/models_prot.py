# --------------------------------------------------------------------------------------------------
# scripts/04_models/models_prot.py
#
# Elastic net and random forest models for postoperative AKI (kidneyinj) and AF (af2) at baseline,
# postoperative and delta timepoints: clinical-only, omic-only and combined (clinical + omic) feature sets,
# omic features chosen by SelectKBest (k = 5, 10, 20, 50) inside 20 x 3-fold cross-validation.
# Omic features: Olink proteins (24 h postoperative sample).
#
# Reads:  Olink data via omacs_data_loader, OUTCOMES_FILE, creatinine and bypass variables
# Writes: models_prot/: per-fold results (nested_cv_results_pipeline_*), summary over configurations
#         (summary_results_*), out-of-fold predictions (dca_data_*), feature selection counts (feature_consistency_*)
# Step:   models_prot (run_all.py)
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
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score, balanced_accuracy_score

# Import custom data loader
from omacs_data_loader import (
    output_path, get_cv_strategy, target_prevalence, n_jobs,
    load_data, preprocess_omics, get_covariates, get_outcomes, 
    create_delta_timepoint, get_features_for_timepoint,
    generate_dca_data, recalibrate_probabilities,
    get_calibrated_scorers
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# --- Load and Preprocess Data ---
prot, outcomes, exclude_cols = load_data(omics_type="prot")
prot, final_prot_cols, _ = preprocess_omics(prot, exclude_cols)

df = pd.merge(prot, outcomes, on="studyid", how="inner")
df, base_covar_cols = get_covariates(df)
df, outcome_cols = get_outcomes(df)

# Create delta timepoint (using 24hr for proteomics)
df = create_delta_timepoint(df, final_prot_cols, outcome_cols, base_covar_cols, post_op_timepoint='24hr')

# Results storage
summary_results = []
output_dir = output_path("models_prot")
os.makedirs(output_dir, exist_ok=True)

# Set loops for complications and timepoints
for outcome_col in ['kidneyinj', 'af2', 'kidneyinj_2plus']:  # stage 2-3 AKI only for aki_severity.py
    # Population prevalence for recalibration (AKI 25%, AF 35%)
    target_rho = target_prevalence(outcome_col)
    scoring = get_calibrated_scorers(target_rho)
    
    for timepoint in ['bl', '24hr', 'delta']:
        print(f"\n======== Processing: {outcome_col} | {timepoint} (Target Rho: {target_rho}) ========")
        
        df_timepoint = df[df['SAMPLE_DESCRIPTION'] == timepoint].copy()

        # Define features for this specific timepoint
        current_covar_cols = get_features_for_timepoint(base_covar_cols, timepoint)
        advanced_impute_cols = [col for col in current_covar_cols if col in ['a21a20actualcreatinineattimeofsu', 'postop_creatinine', 'on_pump', 'cpb_time', 'xc_time']]  # kept regardless of missingness (CPB variables only when adjusting)

        # Filter clinical features with >10% missingness
        non_prot_missing = df_timepoint[current_covar_cols].isnull().mean()
        current_covar_cols_filtered = [col for col in current_covar_cols if non_prot_missing[col] <= 0.1 or col in advanced_impute_cols]
        
        all_current_features = final_prot_cols + current_covar_cols_filtered

        # X, y preparation
        if outcome_col == 'delirium':
            y = df_timepoint[outcome_col].apply(lambda x: 1 if x is True else 0)
        elif outcome_col in ['death_yr1', 'kidneyinj_2plus']:
            y = df_timepoint[outcome_col]
        else:
            y = df_timepoint[outcome_col].apply(lambda x: 1 if x == 'yes' else 0)

        X = df_timepoint[all_current_features]

        # Exclude individuals with >80% missing data
        keep_idx = X.isnull().mean(axis=1) <= 0.8
        X, y = X.loc[keep_idx], y.loc[keep_idx]

        # Identify types
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        
        non_prot_num_cols = [col for col in current_covar_cols_filtered if col in num_cols]
        non_prot_cat_cols = [col for col in current_covar_cols_filtered if col in cat_cols]

        # Pipelines
        num_pipeline = Pipeline([
            ("imputer", IterativeImputer(
                estimator=BayesianRidge(), 
                max_iter=10, 
                min_value=0.0, 
                imputation_order='ascending', 
                random_state=42)),
            ("scaler", StandardScaler())
        ])
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(drop='first'))
        ])

        samples = X.shape[0]
        for k_val in [5, 10, 20, 50]:
            prot_select_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('ranknorm', QuantileTransformer(output_distribution='normal', n_quantiles=min(samples, 1000), subsample=1e5, random_state=42)),
                ("select", SelectKBest(score_func=f_classif, k=k_val))
            ])

            preprocessor = ColumnTransformer([
                ("prot_select", prot_select_pipeline, final_prot_cols),
                ("num", num_pipeline, non_prot_num_cols),
                ("cat", cat_pipeline, non_prot_cat_cols),
            ], remainder="drop")

            clinical_preprocessor = ColumnTransformer([
                ("num", num_pipeline, non_prot_num_cols),
                ("cat", cat_pipeline, non_prot_cat_cols),
            ], remainder="drop")

            prot_preprocessor = ColumnTransformer([
                ("prot_select", prot_select_pipeline, final_prot_cols)
            ], remainder="drop")

            # Modelling
            model_rf = RandomForestClassifier(
                n_estimators=500, random_state=42, n_jobs=1, max_depth=10,
                class_weight="balanced", max_features="sqrt", max_samples=0.8,
                min_samples_leaf=5, min_samples_split=10
            )
            model_lr = LogisticRegression(
                penalty="elasticnet", solver="saga", random_state=42,
                max_iter=10000, l1_ratio=0.5, C=1, class_weight="balanced"
            )

            for model, name in [(model_rf, "Random Forest"), (model_lr, "ElasticNet Logistic Regression")]:
                cv_strategy = get_cv_strategy()
                
                for pipe, pipe_name in [
                    (make_pipeline(preprocessor, model), "Combined"),
                    (make_pipeline(clinical_preprocessor, model), "Clinical"),
                    (make_pipeline(prot_preprocessor, model), "Prot")
                ]:

                    if pipe_name == "Clinical" and k_val != 5: # clinical models don't use k: run once
                        continue

                    print(f"Running {pipe_name} | {name} | k={k_val}")
                    cv_results = cross_validate(
                        pipe, X=X, y=y, cv=cv_strategy, scoring=scoring, 
                        return_train_score=True, n_jobs=n_jobs(), return_estimator=True
                    )
                    
                    # DCA Data Generation
                    if pipe_name in ["Combined", "Clinical"]:
                        # Pass target_rho for recalibration of exported probabilities
                        dca_df = generate_dca_data(pipe, X, y, df_timepoint.loc[keep_idx, 'studyid'], cv_strategy, target_rho=target_rho,
                                               fitted_estimators=cv_results["estimator"])
                        dca_df.to_csv(os.path.join(output_dir, f"dca_data_{pipe_name}_{name}_{outcome_col}_{timepoint}_{k_val}.csv"), index=False)

                    # Consistency
                    if pipe_name in ["Combined", "Prot"]:
                        all_selected_features = []
                        for fold_model in cv_results["estimator"]:
                            prot_pipe = fold_model.named_steps["columntransformer"].named_transformers_["prot_select"]
                            mask = prot_pipe.named_steps["select"].get_support()
                            all_selected_features.extend(np.array(final_prot_cols)[mask])
                        
                        if all_selected_features:
                            feature_counts = Counter(all_selected_features)
                            pd.DataFrame.from_dict(feature_counts, orient='index', columns=['count']).to_csv(
                                os.path.join(output_dir, f"feature_consistency_{pipe_name}_{name}_{outcome_col}_{timepoint}_{k_val}.csv")
                            )

                    # Scores
                    cv_results_df = pd.DataFrame(cv_results)
                    
                    # Export per-fold results for significance testing
                    fold_filename = f"nested_cv_results_pipeline_{pipe_name}_{name}_{outcome_col}_{timepoint}_{k_val}.csv"
                    cv_results_df.to_csv(os.path.join(output_dir, fold_filename), index=False)

                    mean_scores = cv_results_df.filter(like="test_").mean().round(2)
                    std_scores = cv_results_df.filter(like="test_").std().round(2)

                    summary = {
                        "pipeline": pipe_name, "model": name, "outcome": outcome_col,
                        "timepoint": timepoint, "n_cases": y.sum(), "n_controls": len(y) - y.sum(), "k": k_val
                    }
                    for metric in mean_scores.index:
                        summary[f"{metric}_mean"] = mean_scores[metric]
                        summary[f"{metric}_std"] = std_scores[metric]
                    summary_results.append(summary)

summary_results_df = pd.DataFrame(summary_results)
summary_results_df.to_csv(os.path.join(output_dir, "summary_results_prot_all_k.csv"), index=False)
print(f"Analysis complete. Results saved to {output_dir}")
