"""Model training, cross-validation, SMOTE comparison, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except ImportError:
    SMOTE = None
    ImbPipeline = None
    IMBLEARN_AVAILABLE = False

from src.config import (
    CV_FOLDS,
    FEATURE_IMPORTANCE_PATH,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    VISUALIZATIONS_DIR,
)
from src.data_preprocessing import run_preprocessing_pipeline
from src.eda import generate_all_eda_plots
from src.evaluation import (
    evaluate_model,
    extract_feature_importance,
    save_evaluation_plots,
)
from src.feature_engineering import (
    DomainFeatureEngineer,
    build_column_transformer,
    compute_mutual_information_ranking,
)
from src.generate_dataset import generate_synthetic_rto_dataset

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


def get_candidate_estimators(
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Instantiate the four comparison classifiers with imbalance handling."""
    estimators: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            C=1.0,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            min_samples_split=30,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        estimators["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )
    return estimators


def build_model_pipeline(classifier: Any) -> Pipeline:
    """Create full end-to-end scikit-learn Pipeline for a given classifier."""
    return Pipeline(
        steps=[
            ("feature_engineer", DomainFeatureEngineer()),
            ("preprocessor", build_column_transformer()),
            ("classifier", classifier),
        ]
    )


def run_smote_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compare SMOTE oversampling inside CV folds (zero test leakage)."""
    if not IMBLEARN_AVAILABLE or SMOTE is None or ImbPipeline is None:
        return {}

    smote_candidates = {
        "Logistic Regression (SMOTE)": LogisticRegression(
            max_iter=1500, C=1.0, random_state=random_state
        ),
        "Random Forest (SMOTE)": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=8,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    for name, clf in smote_candidates.items():
        pipe = ImbPipeline(
            steps=[
                ("feature_engineer", DomainFeatureEngineer()),
                ("preprocessor", build_column_transformer()),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", clf),
            ]
        )
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "cv_accuracy": round(float(cv_res["test_accuracy"].mean()), 4),
            "cv_precision": round(float(cv_res["test_precision"].mean()), 4),
            "cv_recall": round(float(cv_res["test_recall"].mean()), 4),
            "cv_f1": round(float(cv_res["test_f1"].mean()), 4),
            "cv_roc_auc": round(float(cv_res["test_roc_auc"].mean()), 4),
        }
    return results


def train_and_evaluate_all(
    raw_path: Path = RAW_DATASET_PATH,
    generate_if_missing: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run complete training, cross-validation, evaluation, and saving workflow."""
    if generate_if_missing and not Path(raw_path).exists():
        generate_synthetic_rto_dataset(save_path=str(raw_path))

    prep = run_preprocessing_pipeline(raw_path=raw_path, save_outputs=save_artifacts)
    cleaned_df = prep["cleaned_df"]
    X_train, X_test = prep["X_train"], prep["X_test"]
    y_train, y_test = prep["y_train"], prep["y_test"]

    if save_artifacts:
        generate_all_eda_plots(cleaned_df, output_dir=VISUALIZATIONS_DIR)

    # Feature selection relevance ranking via Mutual Information on training set
    mi_df = compute_mutual_information_ranking(X_train, y_train)
    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        mi_df.to_csv(MODELS_DIR / "feature_selection_mi.csv", index=False)

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    estimators = get_candidate_estimators(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    trained_pipelines: dict[str, Pipeline] = {}
    eval_results: dict[str, dict[str, Any]] = {}
    cv_summary: dict[str, dict[str, float]] = {}
    comparison_rows: list[dict[str, Any]] = []

    for model_name, clf in estimators.items():
        pipe = build_model_pipeline(clf)

        # Stratified K-Fold CV on training partition
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_summary[model_name] = {
            "cv_accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
            "cv_precision_mean": round(float(cv_scores["test_precision"].mean()), 4),
            "cv_recall_mean": round(float(cv_scores["test_recall"].mean()), 4),
            "cv_recall_std": round(float(cv_scores["test_recall"].std()), 4),
            "cv_f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
        }

        # Fit on full training split and evaluate on unseen stratified test set
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test, model_name=model_name)

        # Business-aligned selection score: prioritizes ROC-AUC & RTO Recall alongside F1
        selection_score = round(
            0.40 * metrics["roc_auc"]
            + 0.35 * metrics["recall"]
            + 0.25 * metrics["f1_score"],
            4,
        )
        metrics["selection_score"] = selection_score

        trained_pipelines[model_name] = pipe
        eval_results[model_name] = metrics

        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1_Score": metrics["f1_score"],
                "ROC_AUC": metrics["roc_auc"],
                "PR_AUC": metrics["pr_auc"],
                "CV_ROC_AUC": cv_summary[model_name]["cv_roc_auc_mean"],
                "CV_Recall": cv_summary[model_name]["cv_recall_mean"],
                "Selection_Score": selection_score,
            }
        )

    smote_cv_results = run_smote_cv_benchmark(X_train, y_train, cv=cv)

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "Selection_Score", ascending=False, ignore_index=True
    )
    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_pipeline = trained_pipelines[best_model_name]

    feature_imp_df = extract_feature_importance(best_pipeline)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)
        feature_imp_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

        save_evaluation_plots(
            comparison_df=comparison_df,
            eval_results=eval_results,
            best_model_name=best_model_name,
            best_pipeline=best_pipeline,
            X_test=X_test,
            feature_imp_df=feature_imp_df,
            output_dir=VISUALIZATIONS_DIR,
        )

        # Persist serializable metrics bundle
        artifact_payload = {
            "best_model": best_model_name,
            "selection_criterion": "0.40 * ROC_AUC + 0.35 * Recall (RTO) + 0.25 * F1_Score",
            "xgboost_available": XGBOOST_AVAILABLE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_rto_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_rto_rate_pct": round(float(y_test.mean() * 100), 2),
            "model_comparison": comparison_df.to_dict(orient="records"),
            "cv_summary": cv_summary,
            "smote_cv_comparison": smote_cv_results,
            "evaluation_details": eval_results,
            "data_quality": {
                "rows": prep["quality_report"]["rows"],
                "columns": prep["quality_report"]["columns"],
                "duplicate_rows": prep["quality_report"]["duplicate_rows"],
                "total_missing_cells": prep["quality_report"]["total_missing_cells"],
                "rto_rate_pct": prep["quality_report"]["rto_rate_pct"],
            },
        }
        with open(METRICS_ARTIFACT_PATH, "w", encoding="utf-8") as f:
            json.dump(artifact_payload, f, indent=2)

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "comparison_df": comparison_df,
        "eval_results": eval_results,
        "cv_summary": cv_summary,
        "smote_cv_results": smote_cv_results,
        "feature_importance_df": feature_imp_df,
        "mi_df": mi_df,
    }


if __name__ == "__main__":
    summary = train_and_evaluate_all()
    print("=== Model Comparison (Stratified Test Set) ===")
    print(summary["comparison_df"].to_string(index=False))
    print(f"\nSelected Best Model: {summary['best_model_name']}")
    print(f"Saved model artifact to: {MODEL_ARTIFACT_PATH}")
