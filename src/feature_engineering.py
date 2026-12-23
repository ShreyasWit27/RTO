"""Feature engineering, preprocessing pipelines, and feature selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import LOCATION_TIERS, RANDOM_STATE

ENGINEERED_NUMERIC_FEATURES = [
    "Customer_Age",
    "Order_Value",
    "Previous_Orders",
    "Previous_RTO_Count",
    "Customer_Rating",
    "Shipping_Charges",
    "Delivery_Distance",
    "Order_Month",
    "Is_First_Order",
    "Product_Price",
    "Is_COD",
    "Previous_RTO_Rate",
    "Shipping_to_Order_Ratio",
    "Price_to_Order_Ratio",
    "COD_High_Value_Interaction",
    "COD_Distance_Interaction",
    "Is_Weekend_Order",
    "Is_Peak_Season",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "Customer_Location",
    "Location_Tier",
    "Pincode_Zone",
    "Product_Category",
    "Payment_Method",
    "Order_Day",
    "Courier_Partner",
    "Age_Group",
    "Distance_Bucket",
]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create leakage-free domain features from pre-shipment order attributes.

    Drops raw `Delivery_Pincode` after extracting its regional `Pincode_Zone`
    so high-cardinality postal codes do not cause overfitting or sparsity.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Numeric coercions for safe inference on arbitrary inputs
        num_cols = [
            "Customer_Age",
            "Order_Value",
            "Previous_Orders",
            "Previous_RTO_Count",
            "Customer_Rating",
            "Shipping_Charges",
            "Delivery_Distance",
            "Order_Month",
            "Is_First_Order",
            "Product_Price",
        ]
        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = np.nan

        # Ensure Product_Price defaults sensibly if missing during inference
        df["Product_Price"] = df["Product_Price"].fillna(
            (df["Order_Value"] - df["Shipping_Charges"].fillna(0.0)).clip(lower=1.0)
        )

        # Location Tier mapping
        tier_map = {city: meta[0] for city, meta in LOCATION_TIERS.items()}
        df["Location_Tier"] = (
            df["Customer_Location"].astype(str).str.strip().map(tier_map).fillna("Tier-2")
        )

        # Pincode Zone (first digit of Indian 6-digit pincode)
        def _extract_zone(val: Any) -> str:
            if pd.isna(val):
                return "Unknown"
            s = str(val).strip()
            if s.endswith(".0"):
                s = s[:-2]
            for ch in s:
                if ch.isdigit():
                    return f"Zone_{ch}"
            return "Unknown"

        if "Delivery_Pincode" in df.columns:
            df["Pincode_Zone"] = df["Delivery_Pincode"].apply(_extract_zone)
        else:
            df["Pincode_Zone"] = "Unknown"

        # Payment & Behavioral indicators
        pay_str = df["Payment_Method"].astype(str).str.strip().str.upper()
        df["Is_COD"] = (pay_str == "COD").astype(float)

        prev_orders = df["Previous_Orders"].fillna(0).clip(lower=0)
        prev_rto = np.minimum(df["Previous_RTO_Count"].fillna(0).clip(lower=0), prev_orders)
        df["Previous_Orders"] = prev_orders
        df["Previous_RTO_Count"] = prev_rto
        df["Previous_RTO_Rate"] = np.where(
            prev_orders > 0, prev_rto / np.maximum(prev_orders, 1.0), 0.0
        )

        order_val = df["Order_Value"].fillna(df["Product_Price"]).clip(lower=1.0)
        ship_chg = df["Shipping_Charges"].fillna(0.0).clip(lower=0.0)
        dist = df["Delivery_Distance"].fillna(0.0).clip(lower=0.0)

        df["Shipping_to_Order_Ratio"] = ship_chg / order_val
        df["Price_to_Order_Ratio"] = np.clip(df["Product_Price"] / order_val, 0.0, 2.0)
        df["COD_High_Value_Interaction"] = df["Is_COD"] * order_val
        df["COD_Distance_Interaction"] = df["Is_COD"] * dist

        # Temporal risk indicators
        day_str = df["Order_Day"].astype(str).str.strip().str.lower()
        df["Is_Weekend_Order"] = day_str.isin(["saturday", "sunday"]).astype(float)
        df["Is_Peak_Season"] = (
            df["Order_Month"].fillna(6).isin([10, 11]).astype(float)
        )

        # Interpretable buckets
        age_vals = df["Customer_Age"].fillna(30.0)
        df["Age_Group"] = pd.cut(
            age_vals,
            bins=[0, 24, 34, 44, 120],
            labels=["18-24", "25-34", "35-44", "45+"],
            include_lowest=True,
        ).astype(str)

        dist_vals = df["Delivery_Distance"].fillna(500.0)
        df["Distance_Bucket"] = pd.cut(
            dist_vals,
            bins=[-1, 200, 600, 1200, 10000],
            labels=["Local", "Regional", "Long-Haul", "Remote"],
        ).astype(str)

        # Select finalized model columns (explicitly omits Delivery_Pincode)
        selected_cols = ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
        for col in ENGINEERED_CATEGORICAL_FEATURES:
            df[col] = df[col].where(df[col].notna(), np.nan)
        return df[selected_cols].copy()


def build_column_transformer() -> ColumnTransformer:
    """Create preprocessing ColumnTransformer for engineered numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ENGINEERED_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_pipeline() -> Pipeline:
    """Combine domain feature engineering and column preprocessing."""
    return Pipeline(
        steps=[
            ("feature_engineer", DomainFeatureEngineer()),
            ("preprocessor", build_column_transformer()),
        ]
    )


def compute_mutual_information_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate pre-shipment engineered feature relevance via Mutual Information."""
    feature_pipe = build_feature_pipeline()
    X_transformed = feature_pipe.fit_transform(X_train, y_train)
    feature_names = feature_pipe.named_steps["preprocessor"].get_feature_names_out()

    mi_scores = mutual_info_classif(
        X_transformed, y_train, random_state=random_state
    )
    mi_df = pd.DataFrame(
        {"Feature": feature_names, "MI_Score": np.round(mi_scores, 5)}
    ).sort_values("MI_Score", ascending=False, ignore_index=True)
    return mi_df
