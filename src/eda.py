"""Exploratory Data Analysis (EDA) metrics and visualization generators."""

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

from src.config import LOCATION_TIERS, MONTH_NAMES, VISUALIZATIONS_DIR

sns.set_theme(style="whitegrid", palette="muted")


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core EDA tables and statistics from the raw/cleaned dataset."""
    total_orders = len(df)
    rto_orders = int(df["RTO"].sum())
    delivered_orders = total_orders - rto_orders
    rto_rate_pct = round(rto_orders / total_orders * 100, 2) if total_orders else 0.0

    numeric_summary = df.select_dtypes(include=[np.number]).describe().round(2)
    missing_counts = df.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Column": missing_counts.index,
            "Missing_Count": missing_counts.values,
            "Missing_Pct": np.round(missing_counts.values / max(total_orders, 1) * 100, 2),
        }
    )

    payment_rto = (
        df.groupby("Payment_Method", dropna=False)["RTO"]
        .agg(Orders="count", RTO_Count="sum", RTO_Rate="mean")
        .reset_index()
    )
    payment_rto["RTO_Rate_Pct"] = (payment_rto["RTO_Rate"] * 100).round(2)

    category_rto = (
        df.groupby("Product_Category", dropna=False)["RTO"]
        .agg(Orders="count", RTO_Count="sum", RTO_Rate="mean")
        .reset_index()
        .sort_values("RTO_Rate", ascending=False)
    )
    category_rto["RTO_Rate_Pct"] = (category_rto["RTO_Rate"] * 100).round(2)

    location_rto = (
        df.groupby("Customer_Location", dropna=False)["RTO"]
        .agg(Orders="count", RTO_Count="sum", RTO_Rate="mean")
        .reset_index()
        .sort_values("RTO_Rate", ascending=False)
    )
    location_rto["RTO_Rate_Pct"] = (location_rto["RTO_Rate"] * 100).round(2)

    return {
        "shape": df.shape,
        "total_orders": total_orders,
        "rto_orders": rto_orders,
        "delivered_orders": delivered_orders,
        "rto_rate_pct": rto_rate_pct,
        "duplicate_count": int(df.duplicated().sum()),
        "numeric_summary": numeric_summary,
        "missing_df": missing_df[missing_df["Missing_Count"] > 0].reset_index(drop=True),
        "payment_rto": payment_rto,
        "category_rto": category_rto,
        "location_rto": location_rto,
    }


def generate_all_eda_plots(
    df: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> list[Path]:
    """Generate and save all static EDA charts to `visualizations/`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    work = df.copy()
    tier_map = {city: meta[0] for city, meta in LOCATION_TIERS.items()}
    work["Location_Tier"] = work["Customer_Location"].map(tier_map).fillna("Other")
    work["RTO_Label"] = work["RTO"].map({0: "Successful Delivery (0)", 1: "RTO (1)"})

    # 1. RTO vs Non-RTO Distribution
    fig, ax = plt.subplots(figsize=(7, 4.8))
    counts = work["RTO_Label"].value_counts()
    colors = ["#0EA5E9", "#EF4444"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.52, edgecolor="none")
    total = len(work)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + total * 0.012,
            f"{int(h):,} ({h / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Order Outcome Distribution: Successful Delivery vs RTO", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Orders")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    p1 = output_dir / "01_rto_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Payment Method vs RTO Rate
    fig, ax = plt.subplots(figsize=(8.5, 5))
    pay_stats = (
        work.groupby("Payment_Method")["RTO"]
        .agg(Orders="count", RTO_Rate="mean")
        .reset_index()
        .sort_values("RTO_Rate", ascending=False)
    )
    pay_stats["RTO_Pct"] = pay_stats["RTO_Rate"] * 100
    sns.barplot(data=pay_stats, x="Payment_Method", y="RTO_Pct", hue="Payment_Method", palette="Reds_r", legend=False, ax=ax)
    for idx, row in enumerate(pay_stats.itertuples()):
        ax.text(idx, row.RTO_Pct + 0.8, f"{row.RTO_Pct:.1f}%\n(n={row.Orders})", ha="center", va="bottom", fontsize=9)
    ax.set_title("RTO Rate by Payment Method", fontsize=13, fontweight="bold")
    ax.set_ylabel("RTO Rate (%)")
    ax.set_xlabel("Payment Method")
    ax.set_ylim(0, pay_stats["RTO_Pct"].max() * 1.22)
    fig.tight_layout()
    p2 = output_dir / "02_payment_method_vs_rto.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Product Category vs RTO
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cat_stats = (
        work.groupby("Product_Category")["RTO"]
        .mean()
        .mul(100)
        .sort_values(ascending=True)
    )
    bars = ax.barh(cat_stats.index, cat_stats.values, color="#6366F1", height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9.5)
    ax.set_title("RTO Rate by Product Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("RTO Rate (%)")
    ax.set_xlim(0, cat_stats.max() * 1.18)
    fig.tight_layout()
    p3 = output_dir / "03_product_category_vs_rto.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Previous RTO Count vs RTO
    fig, ax = plt.subplots(figsize=(8, 4.8))
    work["Prev_RTO_Bucket"] = np.where(
        work["Previous_RTO_Count"] >= 3, "3+", work["Previous_RTO_Count"].astype(int).astype(str)
    )
    order_buckets = ["0", "1", "2", "3+"]
    prev_stats = (
        work.groupby("Prev_RTO_Bucket")["RTO"]
        .agg(Orders="count", RTO_Rate="mean")
        .reindex(order_buckets)
        .reset_index()
    )
    prev_stats["RTO_Pct"] = prev_stats["RTO_Rate"] * 100
    sns.barplot(data=prev_stats, x="Prev_RTO_Bucket", y="RTO_Pct", hue="Prev_RTO_Bucket", palette="YlOrRd", legend=False, ax=ax)
    for idx, row in enumerate(prev_stats.itertuples()):
        ax.text(idx, row.RTO_Pct + 1.2, f"{row.RTO_Pct:.1f}%\n(n={int(row.Orders)})", ha="center", va="bottom", fontsize=9)
    ax.set_title("Current Order RTO Rate by Customer's Previous RTO Count", fontsize=13, fontweight="bold")
    ax.set_xlabel("Previous RTO Count")
    ax.set_ylabel("RTO Rate (%)")
    ax.set_ylim(0, prev_stats["RTO_Pct"].max() * 1.22)
    fig.tight_layout()
    p4 = output_dir / "04_previous_rto_vs_rto.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Order Value vs RTO
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(
        data=work,
        x="RTO_Label",
        y="Order_Value",
        hue="RTO_Label",
        palette={"Successful Delivery (0)": "#38BDF8", "RTO (1)": "#F87171"},
        legend=False,
        ax=ax,
    )
    ax.set_title("Order Value Distribution by Delivery Outcome", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Order Value (INR)")
    ax.set_ylim(0, work["Order_Value"].quantile(0.98) * 1.1)
    fig.tight_layout()
    p5 = output_dir / "05_order_value_vs_rto.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Customer Location & Tier vs RTO
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    tier_stats = work.groupby("Location_Tier")["RTO"].mean().mul(100).reindex(["Tier-1", "Tier-2", "Tier-3"])
    sns.barplot(x=tier_stats.index, y=tier_stats.values, hue=tier_stats.index, palette="Blues_d", legend=False, ax=axes[0])
    for idx, val in enumerate(tier_stats.values):
        axes[0].text(idx, val + 0.6, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[0].set_title("RTO Rate by City Tier", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("RTO Rate (%)")
    axes[0].set_ylim(0, tier_stats.max() * 1.2)

    city_stats = work.groupby("Customer_Location")["RTO"].mean().mul(100).sort_values(ascending=False).head(12)
    sns.barplot(y=city_stats.index, x=city_stats.values, hue=city_stats.index, palette="mako", legend=False, ax=axes[1])
    axes[1].set_title("Top 12 Cities by RTO Rate", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("RTO Rate (%)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    p6 = output_dir / "06_location_vs_rto.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(p6)

    # 7. Correlation Heatmap (pre-shipment numeric features + target)
    num_cols = [
        "Customer_Age",
        "Order_Value",
        "Product_Price",
        "Shipping_Charges",
        "Delivery_Distance",
        "Previous_Orders",
        "Previous_RTO_Count",
        "Customer_Rating",
        "Is_First_Order",
        "Order_Month",
        "RTO",
    ]
    avail_num = [c for c in num_cols if c in work.columns]
    corr = work[avail_num].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap (Pre-Shipment Numerical Features & RTO)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p7 = output_dir / "07_correlation_heatmap.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved_paths.append(p7)

    # 8. Feature Distributions & Monthly Trend
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    sns.histplot(data=work, x="Customer_Age", hue="RTO_Label", bins=25, kde=True, ax=axes[0, 0], palette=["#0EA5E9", "#EF4444"])
    axes[0, 0].set_title("Customer Age Distribution by RTO", fontweight="bold")

    sns.histplot(data=work, x="Delivery_Distance", hue="RTO_Label", bins=25, kde=True, ax=axes[0, 1], palette=["#0EA5E9", "#EF4444"])
    axes[0, 1].set_title("Delivery Distance (km) by RTO", fontweight="bold")

    sns.kdeplot(data=work, x="Customer_Rating", hue="RTO_Label", fill=True, ax=axes[1, 0], palette=["#0EA5E9", "#EF4444"])
    axes[1, 0].set_title("Customer Rating Density by RTO", fontweight="bold")

    month_stats = work.groupby("Order_Month")["RTO"].mean().mul(100)
    month_labels = [MONTH_NAMES.get(int(m), str(m)) for m in month_stats.index]
    axes[1, 1].plot(month_labels, month_stats.values, marker="o", linewidth=2.3, color="#EF4444")
    axes[1, 1].set_title("Monthly RTO Rate Trend (%)", fontweight="bold")
    axes[1, 1].set_ylabel("RTO Rate (%)")
    axes[1, 1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    p8 = output_dir / "08_feature_distributions.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved_paths.append(p8)

    return saved_paths
