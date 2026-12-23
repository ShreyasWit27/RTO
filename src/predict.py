"""RTO Risk Prediction, configurable risk classification, and order explanations."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    COURIER_PARTNERS,
    DEFAULT_LOW_RISK_MAX,
    DEFAULT_MEDIUM_RISK_MAX,
    LEAKAGE_COLS,
    LOCATION_TIERS,
    MODEL_ARTIFACT_PATH,
    ORDER_DAYS,
    PAYMENT_METHODS,
    PRE_SHIPMENT_BASE_FEATURES,
    PRODUCT_CATEGORIES,
)
from src.evaluation import compute_shap_values

DISCLAIMER_TEXT = (
    "Note: Risk probabilities and recommendations are statistical decision-support "
    "estimates based on historical patterns, not proof of causation or guaranteed RTO prevention."
)

REQUIRED_BATCH_COLUMNS = [
    "Customer_Age",
    "Customer_Location",
    "Product_Category",
    "Order_Value",
    "Payment_Method",
    "Previous_Orders",
    "Previous_RTO_Count",
    "Customer_Rating",
    "Shipping_Charges",
    "Delivery_Distance",
    "Is_First_Order",
    "Courier_Partner",
]


def load_trained_model(model_path: str | Path = MODEL_ARTIFACT_PATH) -> Any:
    """Load the persisted scikit-learn prediction pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train_model` first."
        )
    return joblib.load(path)


def classify_risk(
    probability_pct: float,
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    medium_risk_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> str:
    """Map predicted RTO probability (0-100%) into configurable risk bands."""
    if not (0.0 <= low_risk_max < medium_risk_max <= 100.0):
        raise ValueError(
            "Thresholds must satisfy 0 <= low_risk_max < medium_risk_max <= 100."
        )
    if probability_pct <= low_risk_max:
        return "Low Risk"
    if probability_pct <= medium_risk_max:
        return "Medium Risk"
    return "High Risk"


def validate_single_order_input(order: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize single-order input dictionary."""
    required = [
        "Customer_Age",
        "Customer_Location",
        "Product_Category",
        "Order_Value",
        "Payment_Method",
        "Previous_Orders",
        "Previous_RTO_Count",
        "Customer_Rating",
        "Shipping_Charges",
        "Delivery_Distance",
        "Is_First_Order",
        "Courier_Partner",
    ]
    missing = [f for f in required if f not in order or order[f] is None or order[f] == ""]
    if missing:
        raise ValueError(f"Missing required order fields: {', '.join(missing)}")

    try:
        age = float(order["Customer_Age"])
        order_value = float(order["Order_Value"])
        prev_orders = int(order["Previous_Orders"])
        prev_rto = int(order["Previous_RTO_Count"])
        rating = float(order["Customer_Rating"])
        shipping = float(order["Shipping_Charges"])
        distance = float(order["Delivery_Distance"])
        is_first = int(order["Is_First_Order"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field in order input: {exc}") from exc

    if not (18 <= age <= 100):
        raise ValueError("Customer_Age must be between 18 and 100.")
    if order_value <= 0:
        raise ValueError("Order_Value must be greater than 0.")
    if prev_orders < 0 or prev_rto < 0:
        raise ValueError("Previous_Orders and Previous_RTO_Count cannot be negative.")
    if is_first == 1 and prev_orders > 0:
        raise ValueError("If Is_First_Order is 1, Previous_Orders must be 0.")
    if prev_rto > prev_orders:
        raise ValueError("Previous_RTO_Count cannot exceed Previous_Orders.")
    if not (1.0 <= rating <= 5.0):
        raise ValueError("Customer_Rating must be between 1.0 and 5.0.")
    if shipping < 0 or distance < 0:
        raise ValueError("Shipping_Charges and Delivery_Distance cannot be negative.")
    if is_first not in (0, 1):
        raise ValueError("Is_First_Order must be 0 or 1.")

    location = str(order["Customer_Location"]).strip()
    category = str(order["Product_Category"]).strip()
    payment = str(order["Payment_Method"]).strip()
    courier = str(order["Courier_Partner"]).strip()
    if not location or not category or not payment or not courier:
        raise ValueError("Categorical fields cannot be empty.")

    # Fill optional pre-shipment context if omitted
    now = datetime.now()
    default_pin_prefix = LOCATION_TIERS.get(location, ("Tier-2", "400"))[1]
    pincode = str(order.get("Delivery_Pincode") or f"{default_pin_prefix}001").strip()
    product_price = float(
        order.get("Product_Price")
        if order.get("Product_Price") not in (None, "")
        else max(order_value - shipping, 1.0)
    )
    if product_price <= 0:
        raise ValueError("Product_Price must be greater than 0.")

    order_day = str(order.get("Order_Day") or ORDER_DAYS[now.weekday()]).strip()
    order_month = int(order.get("Order_Month") or now.month)
    if not (1 <= order_month <= 12):
        raise ValueError("Order_Month must be between 1 and 12.")

    normalized = {
        "Order_ID": str(order.get("Order_ID") or f"ORD-{now.strftime('%Y%m%d%H%M%S')}"),
        "Customer_Age": age,
        "Customer_Location": location,
        "Product_Category": category,
        "Order_Value": order_value,
        "Payment_Method": payment,
        "Delivery_Pincode": pincode,
        "Previous_Orders": prev_orders,
        "Previous_RTO_Count": prev_rto,
        "Customer_Rating": rating,
        "Shipping_Charges": shipping,
        "Delivery_Distance": distance,
        "Order_Day": order_day,
        "Order_Month": order_month,
        "Is_First_Order": is_first,
        "Product_Price": product_price,
        "Courier_Partner": courier,
    }
    return normalized


def validate_batch_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded CSV DataFrame for batch RTO prediction."""
    if df is None or df.empty:
        raise ValueError("Uploaded CSV is empty. Please provide at least one order row.")

    missing_cols = [c for c in REQUIRED_BATCH_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in uploaded CSV: {', '.join(missing_cols)}"
        )

    cleaned = df.copy()
    # Explicitly strip post-shipment leakage columns if present
    cleaned = cleaned.drop(columns=[c for c in LEAKAGE_COLS if c in cleaned.columns])

    order_val_num = pd.to_numeric(cleaned["Order_Value"], errors="coerce")
    if order_val_num.isna().any() or (order_val_num <= 0).any():
        raise ValueError("Order_Value must contain positive numeric values for all rows.")

    if "Order_ID" not in cleaned.columns:
        cleaned["Order_ID"] = [f"BATCH-{i + 1:04d}" for i in range(len(cleaned))]

    # Ensure optional pre-shipment columns exist
    now = datetime.now()
    if "Delivery_Pincode" not in cleaned.columns:
        cleaned["Delivery_Pincode"] = cleaned["Customer_Location"].map(
            lambda loc: f"{LOCATION_TIERS.get(str(loc).strip(), ('Tier-2', '400'))[1]}001"
        )
    if "Product_Price" not in cleaned.columns:
        cleaned["Product_Price"] = np.maximum(
            pd.to_numeric(cleaned["Order_Value"], errors="coerce")
            - pd.to_numeric(cleaned["Shipping_Charges"], errors="coerce").fillna(0.0),
            1.0,
        )
    if "Order_Day" not in cleaned.columns:
        cleaned["Order_Day"] = ORDER_DAYS[now.weekday()]
    if "Order_Month" not in cleaned.columns:
        cleaned["Order_Month"] = now.month

    return cleaned


def get_recommended_actions(
    risk_level: str,
    order: dict[str, Any],
) -> list[str]:
    """Generate actionable decision-support recommendations tailored to the order."""
    actions: list[str] = []
    is_cod = str(order.get("Payment_Method", "")).strip().upper() == "COD"
    prev_rto = int(order.get("Previous_RTO_Count", 0) or 0)
    is_first = int(order.get("Is_First_Order", 0) or 0)
    order_val = float(order.get("Order_Value", 0.0) or 0.0)
    distance = float(order.get("Delivery_Distance", 0.0) or 0.0)

    if risk_level == "High Risk":
        actions.append("Verify customer contact details via phone call or automated WhatsApp/IVR confirmation.")
        actions.append("Confirm the delivery address, landmark, and pincode serviceability prior to dispatch.")
        if is_cod:
            actions.append(
                "Review Cash-on-Delivery (COD) eligibility; consider requesting prepaid conversion or a partial confirmation fee."
            )
        if prev_rto > 0:
            actions.append(
                f"Review customer order history ({prev_rto} prior RTOs) and require manual fulfillment approval."
            )
        if order_val >= 3000:
            actions.append("Apply heightened pre-dispatch verification due to elevated high-value order exposure.")
        if distance >= 900:
            actions.append("Assign a high-SLA courier partner with proactive NDR follow-up for long-haul transit.")
    elif risk_level == "Medium Risk":
        actions.append("Send an automated pre-shipment order confirmation message via SMS or WhatsApp.")
        actions.append("Validate delivery address completeness and customer phone reachability.")
        if is_cod and is_first:
            actions.append("Consider nudging first-time COD buyer toward UPI/prepaid checkout incentive.")
        actions.append("Monitor courier tracking early for Non-Delivery Report (NDR) triggers.")
    else:
        actions.append("Proceed with standard automated fulfillment and dispatch workflow.")
        actions.append("Share live tracking updates with the customer to support smooth first-attempt delivery.")

    return actions


def _humanize_feature_name(raw_name: str, order: dict[str, Any]) -> str:
    """Convert transformed pipeline feature names into readable business labels."""
    mapping = {
        "Is_COD": f"Payment mode ({order.get('Payment_Method', 'N/A')})",
        "Payment_Method_COD": "Cash on Delivery (COD) selected",
        "Previous_RTO_Rate": (
            f"Historical RTO ratio ({order.get('Previous_RTO_Count', 0)}/"
            f"{max(int(order.get('Previous_Orders', 0) or 0), 1)})"
        ),
        "Previous_RTO_Count": f"Prior RTO count ({order.get('Previous_RTO_Count', 0)})",
        "Previous_Orders": f"Prior order history ({order.get('Previous_Orders', 0)} orders)",
        "Is_First_Order": (
            "First-time buyer" if int(order.get("Is_First_Order", 0) or 0) == 1 else "Repeat buyer"
        ),
        "Customer_Rating": f"Customer rating ({order.get('Customer_Rating', 'N/A')}/5.0)",
        "Delivery_Distance": f"Delivery distance ({order.get('Delivery_Distance', 'N/A')} km)",
        "COD_High_Value_Interaction": f"COD × Order Value (INR {order.get('Order_Value', 0):,.0f})",
        "COD_Distance_Interaction": f"COD × Distance ({order.get('Delivery_Distance', 0)} km)",
        "Order_Value": f"Order value (INR {order.get('Order_Value', 0):,.0f})",
        "Shipping_Charges": f"Shipping charges (INR {order.get('Shipping_Charges', 0):,.0f})",
        "Shipping_to_Order_Ratio": "Shipping cost proportion of order value",
        "Customer_Age": f"Customer age ({int(float(order.get('Customer_Age', 30)))} yrs)",
        "Is_Weekend_Order": f"Order day ({order.get('Order_Day', 'N/A')})",
        "Is_Peak_Season": f"Order month ({order.get('Order_Month', 'N/A')})",
    }
    if raw_name in mapping:
        return mapping[raw_name]
    if raw_name.startswith("Product_Category_"):
        return f"Product category ({raw_name.replace('Product_Category_', '')})"
    if raw_name.startswith("Location_Tier_"):
        return f"City tier ({raw_name.replace('Location_Tier_', '')})"
    if raw_name.startswith("Courier_Partner_"):
        return f"Courier partner ({raw_name.replace('Courier_Partner_', '')})"
    if raw_name.startswith("Customer_Location_"):
        return f"Customer city ({raw_name.replace('Customer_Location_', '')})"
    if raw_name.startswith("Payment_Method_"):
        return f"Payment method ({raw_name.replace('Payment_Method_', '')})"
    return raw_name.replace("_", " ")


def explain_order_prediction(
    pipeline: Any,
    order_df: pd.DataFrame,
    order_dict: dict[str, Any],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Generate human-readable local risk factor explanations (via SHAP when available)."""
    try:
        shap_bundle = compute_shap_values(pipeline, order_df, max_rows=1)
        if shap_bundle is not None:
            vals = np.asarray(shap_bundle["shap_values"][0], dtype=float)
            names = list(shap_bundle["X_transformed"].columns)
            ranked_idx = np.argsort(np.abs(vals))[::-1]

            seen_labels: set[str] = set()
            factors: list[dict[str, Any]] = []
            for idx in ranked_idx:
                impact = float(vals[idx])
                if abs(impact) < 1e-4:
                    continue
                label = _humanize_feature_name(names[idx], order_dict)
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                factors.append(
                    {
                        "factor": label,
                        "raw_feature": names[idx],
                        "impact": round(impact, 4),
                        "direction": "Increases RTO risk" if impact > 0 else "Reduces RTO risk",
                    }
                )
                if len(factors) >= top_k:
                    break
            if factors:
                return factors
    except Exception:
        pass

    # Clean deterministic fallback if SHAP fails or is unavailable
    fallback: list[dict[str, Any]] = []
    if str(order_dict.get("Payment_Method", "")).upper() == "COD":
        fallback.append(
            {
                "factor": "Cash on Delivery (COD) selected",
                "raw_feature": "Is_COD",
                "impact": 0.45,
                "direction": "Increases RTO risk",
            }
        )
    else:
        fallback.append(
            {
                "factor": f"Prepaid payment ({order_dict.get('Payment_Method')})",
                "raw_feature": "Payment_Method",
                "impact": -0.35,
                "direction": "Reduces RTO risk",
            }
        )
    prev_rto = int(order_dict.get("Previous_RTO_Count", 0) or 0)
    if prev_rto > 0:
        fallback.append(
            {
                "factor": f"Prior RTO history ({prev_rto} previous RTOs)",
                "raw_feature": "Previous_RTO_Count",
                "impact": 0.40,
                "direction": "Increases RTO risk",
            }
        )
    if int(order_dict.get("Is_First_Order", 0) or 0) == 1:
        fallback.append(
            {
                "factor": "First-time buyer without prior delivery history",
                "raw_feature": "Is_First_Order",
                "impact": 0.25,
                "direction": "Increases RTO risk",
            }
        )
    rating = float(order_dict.get("Customer_Rating", 4.0) or 4.0)
    fallback.append(
        {
            "factor": f"Customer rating ({rating}/5.0)",
            "raw_feature": "Customer_Rating",
            "impact": 0.22 if rating < 3.5 else -0.18,
            "direction": "Increases RTO risk" if rating < 3.5 else "Reduces RTO risk",
        }
    )
    dist = float(order_dict.get("Delivery_Distance", 300) or 300)
    fallback.append(
        {
            "factor": f"Delivery distance ({dist:.0f} km)",
            "raw_feature": "Delivery_Distance",
            "impact": 0.18 if dist > 700 else -0.10,
            "direction": "Increases RTO risk" if dist > 700 else "Reduces RTO risk",
        }
    )
    return fallback[:top_k]


def predict_single_order(
    order_input: dict[str, Any],
    pipeline: Any | None = None,
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    medium_risk_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> dict[str, Any]:
    """Predict RTO probability, risk classification, explanation, and actions."""
    normalized = validate_single_order_input(order_input)
    model = pipeline if pipeline is not None else load_trained_model()

    input_df = pd.DataFrame([normalized])[PRE_SHIPMENT_BASE_FEATURES]
    prob = float(model.predict_proba(input_df)[0, 1]) * 100.0
    prob_rounded = round(prob, 2)

    risk_level = classify_risk(
        prob_rounded, low_risk_max=low_risk_max, medium_risk_max=medium_risk_max
    )
    actions = get_recommended_actions(risk_level, normalized)
    factors = explain_order_prediction(model, input_df, normalized, top_k=5)

    summary_parts = [f"{f['factor']} ({f['direction']})" for f in factors[:3]]
    explanation_summary = "; ".join(summary_parts)

    return {
        "order_id": normalized["Order_ID"],
        "order_data": normalized,
        "rto_probability_pct": prob_rounded,
        "risk_level": risk_level,
        "explanation_factors": factors,
        "explanation_summary": explanation_summary,
        "recommended_actions": actions,
        "disclaimer": DISCLAIMER_TEXT,
    }


def predict_batch_orders(
    df: pd.DataFrame,
    pipeline: Any | None = None,
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    medium_risk_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> pd.DataFrame:
    """Predict RTO probability and recommended actions for a batch CSV DataFrame."""
    validated_df = validate_batch_dataframe(df)
    model = pipeline if pipeline is not None else load_trained_model()

    X_batch = validated_df[PRE_SHIPMENT_BASE_FEATURES].copy()
    probs = model.predict_proba(X_batch)[:, 1] * 100.0

    results = validated_df.copy()
    results["Predicted_RTO_Probability_Pct"] = np.round(probs, 2)
    results["Risk_Category"] = [
        classify_risk(p, low_risk_max=low_risk_max, medium_risk_max=medium_risk_max)
        for p in results["Predicted_RTO_Probability_Pct"]
    ]

    recommended_col: list[str] = []
    for row_dict, risk in zip(
        validated_df.to_dict(orient="records"), results["Risk_Category"]
    ):
        actions = get_recommended_actions(risk, row_dict)
        recommended_col.append(" | ".join(actions[:2]))
    results["Recommended_Action"] = recommended_col

    return results
