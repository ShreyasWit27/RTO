"""RTO Intelligence – AI-Powered Risk Prediction (Streamlit SaaS Dashboard)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLEANED_DATASET_PATH,
    COURIER_PARTNERS,
    DEFAULT_LOW_RISK_MAX,
    DEFAULT_MEDIUM_RISK_MAX,
    FEATURE_IMPORTANCE_PATH,
    LOCATION_TIERS,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    MONTH_NAMES,
    ORDER_DAYS,
    PAYMENT_METHODS,
    PRODUCT_CATEGORIES,
    RAW_DATASET_PATH,
    VISUALIZATIONS_DIR,
)
from src.database import (
    clear_prediction_history,
    fetch_prediction_history,
    get_database_status,
    init_db,
    save_batch_predictions,
    save_prediction_record,
)
from src.predict import (
    DISCLAIMER_TEXT,
    load_trained_model,
    predict_batch_orders,
    predict_single_order,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RTO Intelligence – AI-Powered Risk Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.0rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.3rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
    }
    .risk-low { background-color: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .risk-medium { background-color: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .risk-high { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .action-card {
        background: #F8FAFC;
        border-left: 4px solid #0EA5E9;
        padding: 0.85rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
        font-size: 0.94rem;
        color: #1E293B;
    }
    .disclaimer-box {
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #334155;
        margin-top: 0.8rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_orders_data() -> pd.DataFrame:
    path = CLEANED_DATASET_PATH if CLEANED_DATASET_PATH.exists() else RAW_DATASET_PATH
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"Delivery_Pincode": str})
    tier_map = {c: meta[0] for c, meta in LOCATION_TIERS.items()}
    if "Customer_Location" in df.columns:
        df["Location_Tier"] = df["Customer_Location"].map(tier_map).fillna("Other")
    if "Order_Month" in df.columns:
        df["Month_Name"] = df["Order_Month"].map(lambda m: MONTH_NAMES.get(int(m), str(m)) if pd.notna(m) else "N/A")
    return df


@st.cache_data(ttl=300)
def load_metrics_bundle() -> dict[str, Any]:
    if not METRICS_ARTIFACT_PATH.exists():
        return {}
    with open(METRICS_ARTIFACT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=300)
def load_feature_importance() -> pd.DataFrame:
    if not FEATURE_IMPORTANCE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


@st.cache_resource
def get_model_pipeline() -> Any | None:
    if not MODEL_ARTIFACT_PATH.exists():
        return None
    return load_trained_model(MODEL_ARTIFACT_PATH)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    css_cls = {
        "Low Risk": "risk-low",
        "Medium Risk": "risk-medium",
        "High Risk": "risk-high",
    }.get(risk_level, "risk-medium")
    return f'<span class="risk-badge {css_cls}">{risk_level}</span>'


def get_optional_secret(section: str, key: str, default: str | None = None) -> str | None:
    """Safely read optional Streamlit Cloud secrets without failing if none exist."""
    try:
        if section in st.secrets and key in st.secrets[section]:
            return str(st.secrets[section][key])
    except Exception:
        pass
    return default


@st.cache_resource(show_spinner="Initializing dataset and ML pipeline artifacts for first cloud run...")
def _bootstrap_artifacts_once() -> str | None:
    """Thread-safe one-time bootstrap when data/ or models/ are missing in cloud deploy."""
    try:
        from src.train_model import train_and_evaluate_all

        train_and_evaluate_all(
            raw_path=RAW_DATASET_PATH,
            generate_if_missing=True,
            save_artifacts=True,
        )
        return None
    except Exception as exc:
        return str(exc)


def ensure_runtime_artifacts() -> str | None:
    """Generate synthetic dataset and train model only if artifacts are missing on disk."""
    has_data = CLEANED_DATASET_PATH.exists() or RAW_DATASET_PATH.exists()
    has_model = MODEL_ARTIFACT_PATH.exists() and METRICS_ARTIFACT_PATH.exists()
    if has_data and has_model:
        return None

    err = _bootstrap_artifacts_once()
    if err is None:
        load_orders_data.clear()
        load_metrics_bundle.clear()
        load_feature_importance.clear()
        get_model_pipeline.clear()
    return err


# ---------------------------------------------------------------------------
# Sidebar Navigation & Configurable Thresholds
# ---------------------------------------------------------------------------
bootstrap_error = ensure_runtime_artifacts()
if bootstrap_error:
    st.error(f"Automatic dataset/model bootstrap failed: {bootstrap_error}")

db_init_error: str | None = None
try:
    init_db()
except Exception as exc:
    db_init_error = str(exc)

orders_df = load_orders_data()
metrics_bundle = load_metrics_bundle()
feature_imp_df = load_feature_importance()
model_pipeline = get_model_pipeline()

with st.sidebar:
    st.markdown("## 📦 RTO Intelligence")
    st.caption("AI-Powered Risk Prediction for D2C Sellers")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Home Dashboard",
            "Predict RTO Risk",
            "Data Analytics",
            "Model Performance",
            "Batch Prediction",
            "Prediction History",
        ],
        index=0,
    )

    st.divider()
    st.markdown("### ⚙️ Risk Thresholds")
    low_max = st.slider(
        "Low Risk Upper Bound (%)",
        min_value=10,
        max_value=45,
        value=int(DEFAULT_LOW_RISK_MAX),
        step=1,
        help="Orders at or below this probability are classified as Low Risk.",
    )
    med_max = st.slider(
        "Medium Risk Upper Bound (%)",
        min_value=max(low_max + 5, 40),
        max_value=85,
        value=max(int(DEFAULT_MEDIUM_RISK_MAX), low_max + 10),
        step=1,
        help="Orders above Low Risk up to this bound are Medium Risk; above are High Risk.",
    )

    st.divider()
    st.info(
        "**Synthetic Data Notice:** Historical analytics and model training use a "
        "synthetic 6,500-order D2C dataset. Pre-shipment features only (`Delivery_Attempts` "
        "and `Order_Status` excluded to prevent leakage)."
    )


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    st.markdown(
        '<div class="main-header">RTO Intelligence – AI-Powered Risk Prediction</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">Executive pre-shipment risk intelligence to reduce Return-to-Origin (RTO) losses and improve first-attempt delivery performance.</div>',
        unsafe_allow_html=True,
    )

    if orders_df.empty:
        st.error("Dataset not found. Run `python -m src.train_model` to generate data and train the model.")
        st.stop()

    total_orders = len(orders_df)
    total_rto = int(orders_df["RTO"].sum())
    successful_deliveries = total_orders - total_rto
    rto_rate = total_rto / total_orders * 100
    avg_order_value = float(orders_df["Order_Value"].mean())

    best_model = metrics_bundle.get("best_model", "N/A")
    best_row = next(
        (r for r in metrics_bundle.get("model_comparison", []) if r["Model"] == best_model),
        {},
    )
    best_auc = best_row.get("ROC_AUC", "N/A")
    best_recall = best_row.get("Recall", "N/A")

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        render_kpi_card("Total Orders", f"{total_orders:,}", "Historical synthetic dataset")
    with col2:
        render_kpi_card("Total RTO Orders", f"{total_rto:,}", "Returned before/at delivery")
    with col3:
        render_kpi_card("Successful Deliveries", f"{successful_deliveries:,}", "Completed orders")
    with col4:
        render_kpi_card("Overall RTO Rate", f"{rto_rate:.2f}%", "Target positive class rate")
    with col5:
        render_kpi_card("Avg Order Value", f"₹{avg_order_value:,.0f}", "Across all orders")
    with col6:
        auc_txt = f"{best_auc:.3f}" if isinstance(best_auc, (int, float)) else str(best_auc)
        rec_txt = f"{best_recall:.1%}" if isinstance(best_recall, (int, float)) else str(best_recall)
        render_kpi_card("Model Performance", f"AUC {auc_txt}", f"{best_model} | Recall {rec_txt}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1 Charts: RTO vs Successful Orders + Payment Method Analysis
    c1, c2 = st.columns(2)
    with c1:
        outcome_df = pd.DataFrame(
            {
                "Outcome": ["Successful Delivery", "RTO"],
                "Orders": [successful_deliveries, total_rto],
            }
        )
        fig_donut = px.pie(
            outcome_df,
            names="Outcome",
            values="Orders",
            hole=0.58,
            color="Outcome",
            color_discrete_map={"Successful Delivery": "#0EA5E9", "RTO": "#EF4444"},
            title="RTO vs Successful Orders",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(margin=dict(t=45, b=10, l=10, r=10), legend=dict(orientation="h"))
        st.plotly_chart(fig_donut, width="stretch")

    with c2:
        pay_df = (
            orders_df.groupby("Payment_Method")["RTO"]
            .agg(Orders="count", RTO_Rate="mean")
            .reset_index()
            .sort_values("RTO_Rate", ascending=False)
        )
        pay_df["RTO_Rate_Pct"] = pay_df["RTO_Rate"] * 100
        fig_pay = px.bar(
            pay_df,
            x="Payment_Method",
            y="RTO_Rate_Pct",
            color="RTO_Rate_Pct",
            text=pay_df["RTO_Rate_Pct"].map(lambda x: f"{x:.1f}%"),
            color_continuous_scale="Reds",
            title="Payment Method Analysis (RTO Rate %)",
            hover_data={"Orders": True, "RTO_Rate_Pct": ":.2f"},
        )
        fig_pay.update_layout(coloraxis_showscale=False, yaxis_title="RTO Rate (%)", xaxis_title="Payment Method")
        st.plotly_chart(fig_pay, width="stretch")

    # Row 2 Charts: Product Category Analysis + Monthly RTO Trends
    c3, c4 = st.columns(2)
    with c3:
        cat_df = (
            orders_df.groupby("Product_Category")["RTO"]
            .agg(Orders="count", RTO_Rate="mean")
            .reset_index()
            .sort_values("RTO_Rate", ascending=True)
        )
        cat_df["RTO_Rate_Pct"] = cat_df["RTO_Rate"] * 100
        fig_cat = px.bar(
            cat_df,
            y="Product_Category",
            x="RTO_Rate_Pct",
            orientation="h",
            text=cat_df["RTO_Rate_Pct"].map(lambda x: f"{x:.1f}%"),
            color="RTO_Rate_Pct",
            color_continuous_scale="YlOrRd",
            title="Product Category Analysis (RTO Rate %)",
            hover_data={"Orders": True},
        )
        fig_cat.update_layout(coloraxis_showscale=False, xaxis_title="RTO Rate (%)", yaxis_title="")
        st.plotly_chart(fig_cat, width="stretch")

    with c4:
        month_df = (
            orders_df.groupby("Order_Month")["RTO"]
            .agg(Orders="count", RTO_Rate="mean")
            .reset_index()
            .sort_values("Order_Month")
        )
        month_df["Month"] = month_df["Order_Month"].map(lambda m: MONTH_NAMES.get(int(m), str(m)))
        month_df["RTO_Rate_Pct"] = month_df["RTO_Rate"] * 100
        fig_month = px.line(
            month_df,
            x="Month",
            y="RTO_Rate_Pct",
            markers=True,
            title="Monthly RTO Trends (%)",
            hover_data={"Orders": True, "RTO_Rate_Pct": ":.2f"},
        )
        fig_month.update_traces(line=dict(color="#EF4444", width=3), marker=dict(size=8))
        fig_month.update_layout(yaxis_title="RTO Rate (%)", xaxis_title="Month")
        st.plotly_chart(fig_month, width="stretch")

    # Row 3: High-Risk Customer Distribution
    st.subheader("High-Risk Customer Distribution")
    cust_df = orders_df.copy()
    cust_df["Prev_RTO_Group"] = np.where(
        cust_df["Previous_RTO_Count"] == 0,
        "0 Prior RTOs",
        np.where(cust_df["Previous_RTO_Count"] == 1, "1 Prior RTO", "2+ Prior RTOs"),
    )
    cust_df["Order_Type"] = np.where(cust_df["Is_First_Order"] == 1, "First-Time Buyer", "Repeat Buyer")
    dist_df = (
        cust_df.groupby(["Order_Type", "Prev_RTO_Group"])["RTO"]
        .agg(Orders="count", RTO_Rate="mean")
        .reset_index()
    )
    dist_df["RTO_Rate_Pct"] = dist_df["RTO_Rate"] * 100
    fig_cust = px.bar(
        dist_df,
        x="Prev_RTO_Group",
        y="RTO_Rate_Pct",
        color="Order_Type",
        barmode="group",
        text=dist_df["RTO_Rate_Pct"].map(lambda x: f"{x:.1f}%"),
        color_discrete_map={"First-Time Buyer": "#F59E0B", "Repeat Buyer": "#0EA5E9"},
        title="RTO Rate by Buyer History & Previous RTO Count",
        hover_data={"Orders": True},
    )
    fig_cust.update_layout(yaxis_title="RTO Rate (%)", xaxis_title="Customer Prior RTO Profile")
    st.plotly_chart(fig_cust, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: PREDICT RTO RISK
# ---------------------------------------------------------------------------
elif page == "Predict RTO Risk":
    st.markdown('<div class="main-header">Predict Order RTO Risk</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Score pre-shipment orders before dispatch using our trained ML pipeline and SHAP local explainability.</div>',
        unsafe_allow_html=True,
    )

    if model_pipeline is None:
        st.error("Model artifact missing. Run `python -m src.train_model` first.")
        st.stop()

    with st.form("single_order_form"):
        st.markdown("#### Customer & Behavioral Details")
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            customer_age = st.number_input("Customer Age", min_value=18, max_value=95, value=28)
            customer_location = st.selectbox(
                "Customer Location", options=sorted(LOCATION_TIERS.keys()), index=0
            )
        with r1c2:
            customer_rating = st.slider(
                "Customer Rating (1.0 - 5.0)", min_value=1.0, max_value=5.0, value=3.8, step=0.1
            )
            is_first_label = st.selectbox("Is This the Customer's First Order?", options=["No (Repeat Customer)", "Yes (First Order)"])
            is_first_order = 1 if is_first_label.startswith("Yes") else 0
        with r1c3:
            previous_orders = st.number_input("Previous Order Count", min_value=0, max_value=100, value=0 if is_first_order == 1 else 3)
            previous_rto_count = st.number_input("Previous RTO Count", min_value=0, max_value=100, value=0)

        st.markdown("#### Order, Payment & Logistics Details")
        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            product_category = st.selectbox("Product Category", options=PRODUCT_CATEGORIES)
            payment_method = st.selectbox("Payment Method", options=PAYMENT_METHODS)
        with r2c2:
            order_value = st.number_input("Order Value (INR)", min_value=50.0, max_value=200000.0, value=2499.0, step=50.0)
            shipping_charges = st.number_input("Shipping Charges (INR)", min_value=0.0, max_value=2000.0, value=79.0, step=10.0)
        with r2c3:
            delivery_distance = st.number_input("Delivery Distance (km)", min_value=1.0, max_value=4000.0, value=650.0, step=25.0)
            courier_partner = st.selectbox("Courier Partner", options=COURIER_PARTNERS)

        with st.expander("Optional Pre-Shipment Context (Auto-derived if left as default)"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                order_id = st.text_input("Order ID (optional)", value="")
            with ec2:
                order_day = st.selectbox("Order Day of Week", options=ORDER_DAYS, index=5)
            with ec3:
                order_month = st.selectbox("Order Month", options=list(range(1, 13)), index=9)

        submitted = st.form_submit_button("Predict RTO Risk", type="primary", width="stretch")

    if submitted:
        if is_first_order == 1 and previous_orders > 0:
            st.warning(
                "Note: Since 'First Order' is selected, Previous Orders was validated against first-order rules. "
                "Please set Previous Order Count to 0 for a first-time buyer, or select 'No (Repeat Customer)'."
            )
        payload = {
            "Order_ID": order_id.strip() if order_id.strip() else None,
            "Customer_Age": customer_age,
            "Customer_Location": customer_location,
            "Product_Category": product_category,
            "Order_Value": order_value,
            "Payment_Method": payment_method,
            "Previous_Orders": previous_orders,
            "Previous_RTO_Count": previous_rto_count,
            "Customer_Rating": customer_rating,
            "Shipping_Charges": shipping_charges,
            "Delivery_Distance": delivery_distance,
            "Is_First_Order": is_first_order,
            "Courier_Partner": courier_partner,
            "Order_Day": order_day,
            "Order_Month": order_month,
        }
        try:
            res = predict_single_order(
                payload,
                pipeline=model_pipeline,
                low_risk_max=float(low_max),
                medium_risk_max=float(med_max),
            )
            record_id: int | None = None
            db_save_error: str | None = None
            try:
                record_id = save_prediction_record(res, source="single")
            except Exception as exc:
                db_save_error = str(exc)

            st.divider()
            left_col, right_col = st.columns([1.1, 1.4])

            prob = res["rto_probability_pct"]
            risk_lvl = res["risk_level"]

            with left_col:
                st.markdown(f"### Prediction Result (`{res['order_id']}`)")
                st.markdown(
                    f"**Predicted RTO Probability:** `{prob:.1f}%` &nbsp;&nbsp; {risk_badge_html(risk_lvl)}",
                    unsafe_allow_html=True,
                )
                gauge_color = (
                    "#16A34A"
                    if risk_lvl == "Low Risk"
                    else ("#D97706" if risk_lvl == "Medium Risk" else "#DC2626")
                )
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob,
                        number={"suffix": "%"},
                        title={"text": "RTO Risk Score"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": gauge_color},
                            "steps": [
                                {"range": [0, low_max], "color": "#DCFCE7"},
                                {"range": [low_max, med_max], "color": "#FEF3C7"},
                                {"range": [med_max, 100], "color": "#FEE2E2"},
                            ],
                            "threshold": {
                                "line": {"color": "#0F172A", "width": 3},
                                "thickness": 0.75,
                                "value": prob,
                            },
                        },
                    )
                )
                fig_gauge.update_layout(height=280, margin=dict(t=45, b=10, l=20, r=20))
                st.plotly_chart(fig_gauge, width="stretch")
                if record_id is not None:
                    st.caption(f"Saved to Prediction History database (Record #{record_id}).")
                elif db_save_error:
                    st.warning(f"Prediction scored, but could not persist to SQLite: {db_save_error}")

            with right_col:
                st.markdown("### Key Prediction Explanation Factors")
                factors_df = pd.DataFrame(res["explanation_factors"])
                if not factors_df.empty:
                    fig_exp = px.bar(
                        factors_df.iloc[::-1],
                        x="impact",
                        y="factor",
                        orientation="h",
                        color="direction",
                        color_discrete_map={
                            "Increases RTO risk": "#EF4444",
                            "Reduces RTO risk": "#0EA5E9",
                        },
                        title="Local Factor Contributions (SHAP / Model Explanation)",
                    )
                    fig_exp.update_layout(
                        height=260,
                        margin=dict(t=40, b=10, l=10, r=10),
                        xaxis_title="Contribution Impact (+ Increases Risk, - Reduces Risk)",
                        yaxis_title="",
                        legend_title="",
                    )
                    st.plotly_chart(fig_exp, width="stretch")

                st.markdown("### Recommended Preventive Actions")
                for act in res["recommended_actions"]:
                    st.markdown(f'<div class="action-card">• {act}</div>', unsafe_allow_html=True)

                st.markdown(
                    f'<div class="disclaimer-box">{DISCLAIMER_TEXT}</div>',
                    unsafe_allow_html=True,
                )

        except ValueError as err:
            st.error(f"Input Validation Error: {err}")


# ---------------------------------------------------------------------------
# PAGE 3: DATA ANALYTICS
# ---------------------------------------------------------------------------
elif page == "Data Analytics":
    st.markdown('<div class="main-header">Exploratory Data Analytics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Slice and inspect historical order data across payment methods, product categories, customer behavior, and courier partners.</div>',
        unsafe_allow_html=True,
    )

    if orders_df.empty:
        st.error("Dataset not available.")
        st.stop()

    with st.expander("Dataset Documentation & Limitations (Synthetic Data)", expanded=False):
        st.markdown(
            """
            - **Source & Nature:** Synthetic D2C e-commerce dataset (`6,500` unique orders, `20` attributes) created with realistic probabilistic behavioral relationships.
            - **Leakage Controls:** `Delivery_Attempts` and `Order_Status` are post-shipment attributes and are strictly excluded from all ML feature pipelines.
            - **Limitations:** Synthetic distributions approximate real Indian D2C logistics trends and do not capture external shocks (courier strikes, severe weather, or SKU-level defects).
            """
        )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_pay = st.multiselect("Payment Method", options=sorted(orders_df["Payment_Method"].dropna().unique()))
    with f2:
        sel_cat = st.multiselect("Product Category", options=sorted(orders_df["Product_Category"].dropna().unique()))
    with f3:
        sel_tier = st.multiselect("City Tier", options=["Tier-1", "Tier-2", "Tier-3"])
    with f4:
        sel_courier = st.multiselect("Courier Partner", options=sorted(orders_df["Courier_Partner"].dropna().unique()))

    filtered = orders_df.copy()
    if sel_pay:
        filtered = filtered[filtered["Payment_Method"].isin(sel_pay)]
    if sel_cat:
        filtered = filtered[filtered["Product_Category"].isin(sel_cat)]
    if sel_tier:
        filtered = filtered[filtered["Location_Tier"].isin(sel_tier)]
    if sel_courier:
        filtered = filtered[filtered["Courier_Partner"].isin(sel_courier)]

    if filtered.empty:
        st.warning("No records match the selected filters. Adjust filters above.")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Filtered Orders", f"{len(filtered):,}")
    with m2:
        render_kpi_card("Filtered RTO Rate", f"{filtered['RTO'].mean() * 100:.2f}%")
    with m3:
        render_kpi_card("Avg Order Value", f"₹{filtered['Order_Value'].mean():,.0f}")
    with m4:
        render_kpi_card("Avg Distance", f"{filtered['Delivery_Distance'].mean():,.0f} km")

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Dataset Preview", "Customer Behavior", "Product & Courier Performance", "Payment & Value Analysis"]
    )

    with tab1:
        st.dataframe(filtered.head(200), width="stretch", height=380)
        st.caption(f"Showing first {min(200, len(filtered))} of {len(filtered):,} matching records.")

    with tab2:
        cb1, cb2 = st.columns(2)
        with cb1:
            rating_bins = pd.cut(filtered["Customer_Rating"], bins=[0.9, 2.5, 3.5, 4.2, 5.0], labels=["1.0-2.5", "2.6-3.5", "3.6-4.2", "4.3-5.0"])
            rat_df = (
                filtered.assign(Rating_Band=rating_bins.astype(str))
                .groupby("Rating_Band")["RTO"]
                .agg(Orders="count", RTO_Rate="mean")
                .reset_index()
            )
            rat_df["RTO_Pct"] = rat_df["RTO_Rate"] * 100
            fig_r = px.bar(rat_df, x="Rating_Band", y="RTO_Pct", color="RTO_Pct", color_continuous_scale="OrRd", title="RTO Rate by Customer Rating Band")
            fig_r.update_layout(coloraxis_showscale=False, yaxis_title="RTO Rate (%)")
            st.plotly_chart(fig_r, width="stretch")
        with cb2:
            loc_df = (
                filtered.groupby("Customer_Location")["RTO"]
                .agg(Orders="count", RTO_Rate="mean")
                .reset_index()
                .sort_values("RTO_Rate", ascending=False)
                .head(12)
            )
            loc_df["RTO_Pct"] = loc_df["RTO_Rate"] * 100
            fig_l = px.bar(loc_df, y="Customer_Location", x="RTO_Pct", orientation="h", color="RTO_Pct", color_continuous_scale="Blues", title="Top 12 Cities by RTO Rate")
            fig_l.update_layout(coloraxis_showscale=False, xaxis_title="RTO Rate (%)", yaxis_title="")
            st.plotly_chart(fig_l, width="stretch")

    with tab3:
        pc1, pc2 = st.columns(2)
        with pc1:
            prod_df = (
                filtered.groupby("Product_Category")
                .agg(Orders=("RTO", "count"), RTO_Rate=("RTO", "mean"), Avg_Value=("Order_Value", "mean"))
                .reset_index()
            )
            prod_df["RTO_Pct"] = prod_df["RTO_Rate"] * 100
            fig_p = px.scatter(
                prod_df,
                x="Avg_Value",
                y="RTO_Pct",
                size="Orders",
                color="Product_Category",
                text="Product_Category",
                title="Product Category: Avg Order Value vs RTO Rate",
            )
            fig_p.update_traces(textposition="top center")
            fig_p.update_layout(xaxis_title="Avg Order Value (INR)", yaxis_title="RTO Rate (%)", showlegend=False)
            st.plotly_chart(fig_p, width="stretch")
        with pc2:
            cour_df = (
                filtered.groupby("Courier_Partner")["RTO"]
                .agg(Orders="count", RTO_Rate="mean")
                .reset_index()
                .sort_values("RTO_Rate", ascending=False)
            )
            cour_df["RTO_Pct"] = cour_df["RTO_Rate"] * 100
            fig_cour = px.bar(cour_df, x="Courier_Partner", y="RTO_Pct", color="RTO_Pct", color_continuous_scale="Tealrose", title="Courier Partner RTO Comparison")
            fig_cour.update_layout(coloraxis_showscale=False, yaxis_title="RTO Rate (%)")
            st.plotly_chart(fig_cour, width="stretch")

    with tab4:
        pv1, pv2 = st.columns(2)
        with pv1:
            val_df = filtered.copy()
            val_df["Value_Bracket"] = pd.cut(
                val_df["Order_Value"],
                bins=[0, 1000, 2500, 5000, 100000],
                labels=["<= ₹1,000", "₹1k - ₹2.5k", "₹2.5k - ₹5k", "> ₹5,000"],
            ).astype(str)
            val_df["Payment_Group"] = np.where(val_df["Payment_Method"] == "COD", "COD", "Prepaid")
            grp = val_df.groupby(["Value_Bracket", "Payment_Group"])["RTO"].mean().mul(100).reset_index()
            fig_pv = px.bar(
                grp,
                x="Value_Bracket",
                y="RTO",
                color="Payment_Group",
                barmode="group",
                color_discrete_map={"COD": "#EF4444", "Prepaid": "#0EA5E9"},
                title="COD vs Prepaid RTO Rate Across Order Value Brackets",
            )
            fig_pv.update_layout(yaxis_title="RTO Rate (%)", xaxis_title="Order Value Bracket")
            st.plotly_chart(fig_pv, width="stretch")
        with pv2:
            fig_box = px.box(
                filtered,
                x=filtered["RTO"].map({0: "Delivered", 1: "RTO"}),
                y="Order_Value",
                color=filtered["RTO"].map({0: "Delivered", 1: "RTO"}),
                color_discrete_map={"Delivered": "#0EA5E9", "RTO": "#EF4444"},
                title="Order Value Distribution by Delivery Outcome",
            )
            fig_box.update_layout(xaxis_title="", yaxis_title="Order Value (INR)", showlegend=False)
            st.plotly_chart(fig_box, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.markdown('<div class="main-header">Model Evaluation & Explainability</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Stratified cross-validation, holdout test metrics, confusion matrices, and global SHAP/feature importance analysis.</div>',
        unsafe_allow_html=True,
    )

    if not metrics_bundle:
        st.error("Model metrics artifact not found. Run `python -m src.train_model` first.")
        st.stop()

    best_model = metrics_bundle["best_model"]
    comp_df = pd.DataFrame(metrics_bundle["model_comparison"])

    st.success(
        f"**Selected Production Model:** `{best_model}` | "
        f"**Selection Criterion:** `{metrics_bundle.get('selection_criterion')}` | "
        f"**Split:** {metrics_bundle['train_rows']:,} train / {metrics_bundle['test_rows']:,} stratified test rows "
        f"(Leakage columns `Delivery_Attempts` & `Order_Status` excluded)."
    )

    st.subheader("1. Holdout Test & Cross-Validation Comparison")
    st.dataframe(
        comp_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "Selection_Score"],
            color="#DCFCE7",
        ),
        width="stretch",
    )

    smote_comp = metrics_bundle.get("smote_cv_comparison", {})
    if smote_comp:
        with st.expander("View SMOTE Resampling vs Class-Weighting 5-Fold CV Comparison"):
            smote_df = pd.DataFrame.from_dict(smote_comp, orient="index").reset_index().rename(columns={"index": "Pipeline"})
            st.dataframe(smote_df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Test Metric Comparison Across Algorithms",
        )
        fig_bar.update_layout(yaxis=dict(range=[0, 1.05]))
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        eval_details = metrics_bundle.get("evaluation_details", {})
        fig_roc = go.Figure()
        for name, details in eval_details.items():
            rc = details["roc_curve"]
            fig_roc.add_trace(
                go.Scatter(
                    x=rc["fpr"],
                    y=rc["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {details['roc_auc']:.3f})",
                    line=dict(width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(dash="dash", color="gray"),
            )
        )
        fig_roc.update_layout(
            title="ROC Curves Across Candidate Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (RTO Recall)",
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.subheader("2. Confusion Matrix & Classification Report")
    if eval_details:
        selected_eval_model = st.selectbox(
            "Inspect Model Diagnostics",
            options=list(eval_details.keys()),
            index=list(eval_details.keys()).index(best_model) if best_model in eval_details else 0,
        )
        det = eval_details[selected_eval_model]

        cm_col, rep_col = st.columns([1, 1.3])
        with cm_col:
            cm = np.array(det["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Delivered (0)", "Predicted RTO (1)"],
                y=["Actual Delivered (0)", "Actual RTO (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {selected_eval_model}",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")
        with rep_col:
            st.markdown(f"**Classification Report — {selected_eval_model}**")
            st.code(det["classification_report"], language="text")
    else:
        st.warning("Detailed evaluation breakdown not available in metrics artifact.")

    st.subheader("3. Global Feature Importance & Explainability")
    if not feature_imp_df.empty:
        top15 = feature_imp_df.head(15).iloc[::-1]
        fig_fi = px.bar(
            top15,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
            title=f"Top 15 Predictive Features ({best_model})",
        )
        fig_fi.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="Normalized Importance")
        st.plotly_chart(fig_fi, width="stretch")

    shap_img = VISUALIZATIONS_DIR / "13_shap_feature_impact.png"
    if shap_img.exists():
        with st.expander("View SHAP Global Feature Impact Summary (Holdout Sample)"):
            st.image(str(shap_img), width="stretch")
            st.caption("Feature importance and SHAP values quantify statistical predictive contributions and do not imply causal proof.")


# ---------------------------------------------------------------------------
# PAGE 5: BATCH PREDICTION
# ---------------------------------------------------------------------------
elif page == "Batch Prediction":
    st.markdown('<div class="main-header">Batch Order Risk Scoring</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Upload a CSV file of pre-shipment orders to score RTO probabilities, classify risk bands, and download dispatch recommendations.</div>',
        unsafe_allow_html=True,
    )

    if model_pipeline is None:
        st.error("Model artifact not found.")
        st.stop()

    sample_template = pd.DataFrame(
        [
            {
                "Order_ID": "SAMPLE-101",
                "Customer_Age": 23,
                "Customer_Location": "Patna",
                "Product_Category": "Fashion & Apparel",
                "Order_Value": 3499,
                "Payment_Method": "COD",
                "Previous_Orders": 2,
                "Previous_RTO_Count": 1,
                "Customer_Rating": 2.8,
                "Shipping_Charges": 119,
                "Delivery_Distance": 1350,
                "Is_First_Order": 0,
                "Courier_Partner": "Shadowfax",
            },
            {
                "Order_ID": "SAMPLE-102",
                "Customer_Age": 36,
                "Customer_Location": "Bengaluru",
                "Product_Category": "Health & Wellness",
                "Order_Value": 1499,
                "Payment_Method": "UPI",
                "Previous_Orders": 6,
                "Previous_RTO_Count": 0,
                "Customer_Rating": 4.7,
                "Shipping_Charges": 0,
                "Delivery_Distance": 95,
                "Is_First_Order": 0,
                "Courier_Partner": "BlueDart",
            },
        ]
    )

    st.download_button(
        label="Download Sample Batch CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_rto_batch_orders.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Orders CSV", type=["csv"])
    save_to_db = st.checkbox("Log batch predictions into SQLite Prediction History", value=True)

    if uploaded_file is not None:
        try:
            raw_upload = pd.read_csv(uploaded_file)
            st.write(f"Uploaded file loaded: **{len(raw_upload):,} rows × {raw_upload.shape[1]} columns**")

            if st.button("Run Batch RTO Prediction", type="primary"):
                batch_results = predict_batch_orders(
                    raw_upload,
                    pipeline=model_pipeline,
                    low_risk_max=float(low_max),
                    medium_risk_max=float(med_max),
                )

                if save_to_db:
                    try:
                        inserted = save_batch_predictions(batch_results)
                        st.success(f"Completed scoring {len(batch_results):,} orders and logged {inserted:,} rows to SQLite.")
                    except Exception as exc:
                        st.success(f"Completed scoring {len(batch_results):,} orders.")
                        st.warning(f"Batch scored, but SQLite history logging failed: {exc}")
                else:
                    st.success(f"Completed scoring {len(batch_results):,} orders.")

                high_cnt = int((batch_results["Risk_Category"] == "High Risk").sum())
                med_cnt = int((batch_results["Risk_Category"] == "Medium Risk").sum())
                low_cnt = int((batch_results["Risk_Category"] == "Low Risk").sum())
                avg_prob = float(batch_results["Predicted_RTO_Probability_Pct"].mean())

                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    render_kpi_card("High Risk Orders", f"{high_cnt:,}", f"Prob > {med_max}%")
                with b2:
                    render_kpi_card("Medium Risk Orders", f"{med_cnt:,}", f"{low_max+1}% – {med_max}%")
                with b3:
                    render_kpi_card("Low Risk Orders", f"{low_cnt:,}", f"<= {low_max}%")
                with b4:
                    render_kpi_card("Avg Predicted Risk", f"{avg_prob:.1f}%", "Across uploaded batch")

                display_cols = [
                    "Order_ID",
                    "Customer_Location",
                    "Payment_Method",
                    "Order_Value",
                    "Predicted_RTO_Probability_Pct",
                    "Risk_Category",
                    "Recommended_Action",
                ]
                avail_display = [c for c in display_cols if c in batch_results.columns]
                st.dataframe(batch_results[avail_display], width="stretch", height=380)

                st.download_button(
                    label="Download Prediction Results CSV",
                    data=batch_results.to_csv(index=False).encode("utf-8"),
                    file_name="rto_batch_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Batch Processing Error: {exc}")


# ---------------------------------------------------------------------------
# PAGE 6: PREDICTION HISTORY (SQLite)
# ---------------------------------------------------------------------------
elif page == "Prediction History":
    st.markdown('<div class="main-header">Prediction History & Audit Log</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">SQLite log of single-order and batch predictions for operational review.</div>',
        unsafe_allow_html=True,
    )

    db_info = get_database_status()
    external_db_configured = bool(get_optional_secret("database", "url"))
    if not external_db_configured:
        st.info(
            f"**Cloud Storage Notice:** Prediction history uses local SQLite (`{Path(db_info['path']).name}`). "
            "On Streamlit Community Cloud, local container files are ephemeral across restarts or redeployments. "
            "Configure an external managed database (e.g., PostgreSQL/Supabase) via Streamlit Secrets (`[database].url`) "
            "if permanent multi-session persistence is required."
        )

    if db_init_error:
        st.error(f"Database initialization error: {db_init_error}")
        st.stop()

    h1, h2 = st.columns([2, 1])
    with h1:
        risk_filter = st.selectbox("Filter by Risk Level", options=["All", "High Risk", "Medium Risk", "Low Risk"])
    with h2:
        row_limit = st.number_input("Max Records", min_value=10, max_value=2000, value=250, step=50)

    try:
        history_df = fetch_prediction_history(limit=int(row_limit), risk_filter=risk_filter)
    except Exception as exc:
        st.error(f"Failed to load prediction history: {exc}")
        st.stop()

    if history_df.empty:
        st.info("No prediction records found for the current filter. Score an order on 'Predict RTO Risk' or 'Batch Prediction' first.")
    else:
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Logged Predictions", f"{len(history_df):,}")
        with k2:
            high_logged = int((history_df["risk_level"] == "High Risk").sum())
            render_kpi_card("High Risk Flagged", f"{high_logged:,}")
        with k3:
            render_kpi_card("Mean Risk Score", f"{history_df['rto_probability'].mean():.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(history_df, width="stretch", height=420)

        col_dl, col_clr = st.columns([1, 1])
        with col_dl:
            st.download_button(
                "Export History CSV",
                data=history_df.to_csv(index=False).encode("utf-8"),
                file_name="rto_prediction_history.csv",
                mime="text/csv",
            )
        with col_clr:
            if st.button("Clear All Stored History", type="secondary"):
                try:
                    deleted = clear_prediction_history()
                    st.success(f"Deleted {deleted} records from SQLite history.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to clear history: {exc}")
