"""SQLite database integration for persistent RTO prediction history."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH


def _is_dir_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _resolve_db_path(db_path: str | Path | None) -> tuple[Path, bool]:
    """Resolve SQLite path, falling back to temp storage if repo dir is read-only."""
    preferred = Path(DB_PATH if db_path is None else db_path)
    if db_path is not None:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        return preferred, False
    if _is_dir_writable(preferred.parent):
        return preferred, False
    fallback = Path(tempfile.gettempdir()) / preferred.name
    return fallback, True


def get_database_status(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return active SQLite path and whether temporary fallback storage is in use."""
    path, is_fallback = _resolve_db_path(db_path)
    return {
        "path": str(path),
        "using_temp_fallback": is_fallback,
        "exists": path.exists(),
    }


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or pd.isna(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path, _ = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """Initialize SQLite schema safely if it does not already exist."""
    try:
        with _get_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    prediction_source TEXT NOT NULL DEFAULT 'single',
                    customer_age REAL,
                    customer_location TEXT,
                    product_category TEXT,
                    order_value REAL,
                    payment_method TEXT,
                    previous_orders INTEGER,
                    previous_rto_count INTEGER,
                    customer_rating REAL,
                    shipping_charges REAL,
                    delivery_distance REAL,
                    is_first_order INTEGER,
                    courier_partner TEXT,
                    rto_probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    recommended_actions TEXT NOT NULL,
                    explanation_summary TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to initialize SQLite database: {exc}") from exc


def save_prediction_record(
    prediction_result: dict[str, Any],
    source: str = "single",
    db_path: str | Path | None = None,
) -> int:
    """Safely insert a single prediction record using parameterized SQL."""
    init_db(db_path)
    order = prediction_result["order_data"]
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    actions_serialized = json.dumps(prediction_result["recommended_actions"])

    try:
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    order_id, prediction_source, customer_age, customer_location,
                    product_category, order_value, payment_method, previous_orders,
                    previous_rto_count, customer_rating, shipping_charges,
                    delivery_distance, is_first_order, courier_partner,
                    rto_probability, risk_level, recommended_actions,
                    explanation_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(prediction_result["order_id"]),
                    str(source),
                    _safe_float(order.get("Customer_Age"), 0.0),
                    str(order.get("Customer_Location", "")),
                    str(order.get("Product_Category", "")),
                    _safe_float(order.get("Order_Value"), 0.0),
                    str(order.get("Payment_Method", "")),
                    _safe_int(order.get("Previous_Orders"), 0),
                    _safe_int(order.get("Previous_RTO_Count"), 0),
                    _safe_float(order.get("Customer_Rating"), 0.0),
                    _safe_float(order.get("Shipping_Charges"), 0.0),
                    _safe_float(order.get("Delivery_Distance"), 0.0),
                    _safe_int(order.get("Is_First_Order"), 0),
                    str(order.get("Courier_Partner", "")),
                    _safe_float(prediction_result["rto_probability_pct"], 0.0),
                    str(prediction_result["risk_level"]),
                    actions_serialized,
                    str(prediction_result.get("explanation_summary", "")),
                    created_at,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to save prediction record: {exc}") from exc


def save_batch_predictions(
    batch_df: pd.DataFrame,
    db_path: str | Path | None = None,
) -> int:
    """Persist batch prediction rows atomically into SQLite."""
    if batch_df.empty:
        return 0
    init_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    rows = []
    for row in batch_df.to_dict(orient="records"):
        actions_list = [
            a.strip() for a in str(row.get("Recommended_Action", "")).split("|") if a.strip()
        ]
        rows.append(
            (
                str(row.get("Order_ID", "BATCH")),
                "batch",
                _safe_float(row.get("Customer_Age"), 0.0),
                str(row.get("Customer_Location", "")),
                str(row.get("Product_Category", "")),
                _safe_float(row.get("Order_Value"), 0.0),
                str(row.get("Payment_Method", "")),
                _safe_int(row.get("Previous_Orders"), 0),
                _safe_int(row.get("Previous_RTO_Count"), 0),
                _safe_float(row.get("Customer_Rating"), 0.0),
                _safe_float(row.get("Shipping_Charges"), 0.0),
                _safe_float(row.get("Delivery_Distance"), 0.0),
                _safe_int(row.get("Is_First_Order"), 0),
                str(row.get("Courier_Partner", "")),
                _safe_float(row.get("Predicted_RTO_Probability_Pct"), 0.0),
                str(row.get("Risk_Category", "Medium Risk")),
                json.dumps(actions_list),
                "Batch CSV prediction",
                created_at,
            )
        )

    try:
        with _get_connection(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO prediction_history (
                    order_id, prediction_source, customer_age, customer_location,
                    product_category, order_value, payment_method, previous_orders,
                    previous_rto_count, customer_rating, shipping_charges,
                    delivery_distance, is_first_order, courier_partner,
                    rto_probability, risk_level, recommended_actions,
                    explanation_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to save batch predictions: {exc}") from exc


def fetch_prediction_history(
    limit: int = 500,
    risk_filter: str | None = None,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch stored prediction history ordered from newest to oldest."""
    init_db(db_path)
    query = "SELECT * FROM prediction_history"
    params: list[Any] = []
    if risk_filter and risk_filter != "All":
        query += " WHERE risk_level = ?"
        params.append(risk_filter)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    try:
        with _get_connection(db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to read prediction history: {exc}") from exc


def clear_prediction_history(db_path: str | Path | None = None) -> int:
    """Delete all stored prediction history records and return count deleted."""
    init_db(db_path)
    try:
        with _get_connection(db_path) as conn:
            cursor = conn.execute("DELETE FROM prediction_history")
            conn.commit()
            return int(cursor.rowcount)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to clear prediction history: {exc}") from exc
