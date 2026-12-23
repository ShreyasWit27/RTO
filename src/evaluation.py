"""Model evaluation metrics, feature importance, SHAP explainability, and plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import PRE_SHIPMENT_BASE_FEATURES, TRAIN_DATASET_PATH, VISUALIZATIONS_DIR

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False


_BG_CACHE: dict[int, pd.DataFrame] = {}


def _get_shap_background(
    feat_eng: Any,
    preprocessor: Any,
    fallback_df: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Provide a multi-row background dataset for SHAP LinearExplainer."""
    if len(fallback_df) >= 30:
        return fallback_df
    key = id(preprocessor)
    if key not in _BG_CACHE and TRAIN_DATASET_PATH.exists():
        train_raw = pd.read_csv(TRAIN_DATASET_PATH, dtype={"Delivery_Pincode": str})
        bg_raw = train_raw[PRE_SHIPMENT_BASE_FEATURES].iloc[:150].copy()
        bg_eng = feat_eng.transform(bg_raw)
        bg_proc = preprocessor.transform(bg_eng)
        _BG_CACHE[key] = pd.DataFrame(bg_proc, columns=feature_names)
    cached = _BG_CACHE.get(key)
    if cached is not None and list(cached.columns) == feature_names:
        return cached
    return pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)


def evaluate_model(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute classification metrics with focus on RTO class recall and ROC-AUC."""
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    report_str = classification_report(
        y_test, y_pred, target_names=["Delivered (0)", "RTO (1)"], digits=4
    )
    report_dict = classification_report(
        y_test, y_pred, target_names=["Delivered", "RTO"], output_dict=True
    )

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": report_str,
        "classification_report_dict": report_dict,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def extract_feature_importance(pipeline: Any) -> pd.DataFrame:
    """Extract normalized feature importance scores from the trained pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        raw_imp = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_imp = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        raw_imp = np.zeros(len(feature_names), dtype=float)

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp

    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": np.round(norm_imp, 6),
            "Raw_Importance": np.round(raw_imp, 6),
        }
    ).sort_values("Importance", ascending=False, ignore_index=True)
    return imp_df


def compute_shap_values(
    pipeline: Any,
    X_sample: pd.DataFrame,
    max_rows: int = 250,
) -> dict[str, Any] | None:
    """Compute SHAP values for model explainability when shap is installed."""
    if not SHAP_AVAILABLE:
        return None

    sample = X_sample.iloc[:max_rows].copy()
    feat_eng = pipeline.named_steps["feature_engineer"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_eng = feat_eng.transform(sample)
    X_proc = preprocessor.transform(X_eng)
    feature_names = list(preprocessor.get_feature_names_out())
    X_df = pd.DataFrame(X_proc, columns=feature_names)

    cls_name = type(classifier).__name__.lower()
    if "logistic" in cls_name:
        bg_df = _get_shap_background(feat_eng, preprocessor, X_df, feature_names)
        masker = shap.maskers.Independent(bg_df, max_samples=min(150, len(bg_df)))
        explainer = shap.LinearExplainer(classifier, masker=masker)
        shap_vals = explainer.shap_values(X_df)
        expected_val = float(np.atleast_1d(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(classifier)
        raw_shap = explainer.shap_values(X_df)
        if isinstance(raw_shap, list):
            shap_vals = raw_shap[1]
            expected_val = float(np.atleast_1d(explainer.expected_value)[-1])
        elif getattr(raw_shap, "ndim", 2) == 3:
            shap_vals = raw_shap[:, :, 1]
            expected_val = float(np.atleast_1d(explainer.expected_value)[-1])
        else:
            shap_vals = raw_shap
            expected_val = float(np.atleast_1d(explainer.expected_value)[0])

    mean_abs = np.abs(shap_vals).mean(axis=0)
    shap_summary_df = pd.DataFrame(
        {"Feature": feature_names, "Mean_Abs_SHAP": np.round(mean_abs, 5)}
    ).sort_values("Mean_Abs_SHAP", ascending=False, ignore_index=True)

    return {
        "shap_values": shap_vals,
        "X_transformed": X_df,
        "expected_value": expected_val,
        "summary_df": shap_summary_df,
    }


def save_evaluation_plots(
    comparison_df: pd.DataFrame,
    eval_results: dict[str, dict[str, Any]],
    best_model_name: str,
    best_pipeline: Any,
    X_test: pd.DataFrame,
    feature_imp_df: pd.DataFrame,
    output_dir: Path = VISUALIZATIONS_DIR,
) -> list[Path]:
    """Generate and save model evaluation & explainability charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Model Comparison Bar Chart
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    melted = comparison_df.melt(
        id_vars="Model", value_vars=metrics_cols, var_name="Metric", value_name="Score"
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison Across Evaluation Metrics", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=3)
    fig.tight_layout()
    p1 = output_dir / "09_model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. ROC Curves Comparison
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, res in eval_results.items():
        rc = res["roc_curve"]
        ax.plot(rc["fpr"], rc["tpr"], linewidth=2.2, label=f"{name} (AUC = {res['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline (0.500)")
    ax.set_title("ROC Curves — RTO Classification", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (RTO Recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p2 = output_dir / "10_roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Confusion Matrix for Best Model
    cm = np.array(eval_results[best_model_name]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Delivered (0)", "Predicted RTO (1)"],
        yticklabels=["Actual Delivered (0)", "Actual RTO (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p3 = output_dir / "11_confusion_matrix.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Feature Importance Top 15
    top_imp = feature_imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_imp["Feature"], top_imp["Importance"], color="#0EA5E9")
    ax.set_title(f"Top 15 Influential Features ({best_model_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Normalized Importance")
    fig.tight_layout()
    p4 = output_dir / "12_feature_importance.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. SHAP Summary Plot
    shap_bundle = compute_shap_values(best_pipeline, X_test, max_rows=300)
    if shap_bundle is not None:
        top_shap = shap_bundle["summary_df"].head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top_shap["Feature"], top_shap["Mean_Abs_SHAP"], color="#8B5CF6")
        ax.set_title(
            f"SHAP Global Feature Impact — Top 15 ({best_model_name})",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds / Margin)")
        fig.tight_layout()
        p5 = output_dir / "13_shap_feature_impact.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved.append(p5)

    return saved
