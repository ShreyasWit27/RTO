"""Data loading, quality inspection, cleaning, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLEANED_DATASET_PATH,
    ID_COL,
    LEAKAGE_COLS,
    PRE_SHIPMENT_BASE_FEATURES,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    TARGET_COL,
    TEST_DATASET_PATH,
    TEST_SIZE,
    TRAIN_DATASET_PATH,
)


def load_raw_data(file_path: str | Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load raw order dataset from CSV with validated schema."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, dtype={"Delivery_Pincode": str})
    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {path}")
    return df


def inspect_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Return comprehensive data quality summary for EDA and diagnostics."""
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_table = pd.DataFrame(
        {"Missing_Count": missing_counts, "Missing_Percent": missing_pct}
    )

    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = (
        int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else 0
    )

    target_dist = (
        df[TARGET_COL].value_counts(dropna=False).to_dict()
        if TARGET_COL in df.columns
        else {}
    )
    rto_rate = (
        round(float(df[TARGET_COL].mean() * 100), 2)
        if TARGET_COL in df.columns
        else None
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": duplicate_rows,
        "duplicate_order_ids": duplicate_ids,
        "missing_summary": missing_table[missing_table["Missing_Count"] > 0],
        "total_missing_cells": int(missing_counts.sum()),
        "target_distribution": target_dist,
        "rto_rate_pct": rto_rate,
        "leakage_columns_present": [c for c in LEAKAGE_COLS if c in df.columns],
    }


def clean_dataset(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean types, sanitize domain ranges, and remove duplicates without leakage.

    Note: Does NOT fill missing values using global statistics so that imputation
    in the ML pipeline is fitted strictly on training folds.
    """
    cleaned = df.copy()

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()
        if ID_COL in cleaned.columns:
            cleaned = cleaned.drop_duplicates(subset=[ID_COL], keep="first")

    # Standardize string columns
    str_cols = [
        "Order_ID",
        "Customer_Location",
        "Product_Category",
        "Payment_Method",
        "Order_Day",
        "Courier_Partner",
        "Order_Status",
    ]
    for col in str_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(
                lambda v: v.strip() if isinstance(v, str) else v
            )

    # Standardize Delivery_Pincode to 6-digit string or NaN
    if "Delivery_Pincode" in cleaned.columns:
        def _clean_pin(val: Any) -> Any:
            if pd.isna(val):
                return np.nan
            s = str(val).strip()
            if s.endswith(".0"):
                s = s[:-2]
            digits = "".join(ch for ch in s if ch.isdigit())
            return digits[:6].zfill(6) if len(digits) >= 3 else np.nan

        cleaned["Delivery_Pincode"] = cleaned["Delivery_Pincode"].apply(_clean_pin)

    # Coerce numeric columns cleanly
    numeric_cols = [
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
        "Delivery_Attempts",
        "RTO",
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Domain validity bounds
    if "Customer_Age" in cleaned.columns:
        cleaned["Customer_Age"] = cleaned["Customer_Age"].clip(lower=18, upper=90)
    if "Customer_Rating" in cleaned.columns:
        cleaned["Customer_Rating"] = cleaned["Customer_Rating"].clip(lower=1.0, upper=5.0)
    if "Order_Value" in cleaned.columns:
        cleaned["Order_Value"] = cleaned["Order_Value"].clip(lower=1.0)
    if "Product_Price" in cleaned.columns:
        cleaned["Product_Price"] = cleaned["Product_Price"].clip(lower=1.0)
    if "Shipping_Charges" in cleaned.columns:
        cleaned["Shipping_Charges"] = cleaned["Shipping_Charges"].clip(lower=0.0)
    if "Delivery_Distance" in cleaned.columns:
        cleaned["Delivery_Distance"] = cleaned["Delivery_Distance"].clip(lower=0.0)
    if "Order_Month" in cleaned.columns:
        cleaned["Order_Month"] = cleaned["Order_Month"].clip(lower=1, upper=12)

    if "Previous_Orders" in cleaned.columns:
        cleaned["Previous_Orders"] = (
            cleaned["Previous_Orders"].fillna(0).clip(lower=0).astype(int)
        )
    if "Previous_RTO_Count" in cleaned.columns and "Previous_Orders" in cleaned.columns:
        cleaned["Previous_RTO_Count"] = (
            cleaned["Previous_RTO_Count"].fillna(0).clip(lower=0).astype(int)
        )
        cleaned["Previous_RTO_Count"] = np.minimum(
            cleaned["Previous_RTO_Count"], cleaned["Previous_Orders"]
        )
    if "Is_First_Order" in cleaned.columns:
        if "Previous_Orders" in cleaned.columns:
            inferred_first = (cleaned["Previous_Orders"] == 0).astype(int)
            cleaned["Is_First_Order"] = (
                cleaned["Is_First_Order"].fillna(inferred_first).clip(0, 1).astype(int)
            )
        else:
            cleaned["Is_First_Order"] = (
                cleaned["Is_First_Order"].fillna(0).clip(0, 1).astype(int)
            )

    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL])
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    return cleaned.reset_index(drop=True)


def impute_missing_values(
    df: pd.DataFrame,
    imputation_stats: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing values safely using training-set medians and modes.

    Useful for standalone data preparation, analytics export, and testing.
    """
    result = df.copy()
    stats = imputation_stats.copy() if imputation_stats is not None else {}

    numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)

    categorical_cols = result.select_dtypes(exclude=[np.number]).columns.tolist()
    if ID_COL in categorical_cols:
        categorical_cols.remove(ID_COL)

    if imputation_stats is None:
        for col in numeric_cols:
            median_val = result[col].median()
            stats[col] = 0.0 if pd.isna(median_val) else float(median_val)
        for col in categorical_cols:
            mode_series = result[col].dropna().mode()
            stats[col] = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"

    for col in numeric_cols:
        if col in result.columns and result[col].isna().any():
            result[col] = result[col].fillna(stats.get(col, 0.0))

    for col in categorical_cols:
        if col in result.columns and result[col].isna().any():
            result[col] = result[col].fillna(stats.get(col, "Unknown"))

    return result, stats


def prepare_model_inputs(
    df: pd.DataFrame,
    include_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Strip identifier and post-shipment leakage columns before ML modeling.

    Explicitly excludes `Order_ID`, `Delivery_Attempts`, and `Order_Status`.
    """
    cols_to_drop = [c for c in [ID_COL, *LEAKAGE_COLS] if c in df.columns]
    cleaned = df.drop(columns=cols_to_drop)

    y = None
    if include_target:
        if TARGET_COL not in cleaned.columns:
            raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")
        y = cleaned[TARGET_COL].astype(int)
        X = cleaned.drop(columns=[TARGET_COL])
    else:
        X = cleaned.drop(columns=[TARGET_COL], errors="ignore")

    # Keep consistent pre-shipment feature order (missing optional cols padded as NaN)
    for col in PRE_SHIPMENT_BASE_FEATURES:
        if col not in X.columns:
            X[col] = np.nan
    X = X[PRE_SHIPMENT_BASE_FEATURES].copy()
    return X, y


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train-test split on pre-shipment features."""
    X, y = prepare_model_inputs(df, include_target=True)
    assert y is not None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def run_preprocessing_pipeline(
    raw_path: Path = RAW_DATASET_PATH,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Load, clean, split, and persist processed train/test artifacts."""
    raw_df = load_raw_data(raw_path)
    quality_report = inspect_data_quality(raw_df)
    cleaned_df = clean_dataset(raw_df)

    # Create stratified train/test split on cleaned data
    X_train, X_test, y_train, y_test = split_train_test(cleaned_df)

    if save_outputs:
        CLEANED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Save analytics-ready cleaned copy (imputing missing values for dashboard EDA)
        analytics_df, _ = impute_missing_values(cleaned_df)
        analytics_df.to_csv(CLEANED_DATASET_PATH, index=False)

        train_out = X_train.copy()
        train_out[TARGET_COL] = y_train.values
        train_out.to_csv(TRAIN_DATASET_PATH, index=False)

        test_out = X_test.copy()
        test_out[TARGET_COL] = y_test.values
        test_out.to_csv(TEST_DATASET_PATH, index=False)

    return {
        "quality_report": quality_report,
        "cleaned_df": cleaned_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


if __name__ == "__main__":
    output = run_preprocessing_pipeline()
    qr = output["quality_report"]
    print(f"Loaded {qr['rows']} rows x {qr['columns']} cols | RTO rate: {qr['rto_rate_pct']}%")
    print(f"Duplicates: {qr['duplicate_rows']} | Total missing cells: {qr['total_missing_cells']}")
    print(
        f"Train shape: {output['X_train'].shape} | Test shape: {output['X_test'].shape}"
    )
