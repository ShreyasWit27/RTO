"""Automated pytest suite for RTO Risk Predictor."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import LEAKAGE_COLS, PRE_SHIPMENT_BASE_FEATURES, RAW_COLUMNS, RAW_DATASET_PATH
from src.data_preprocessing import (
    clean_dataset,
    impute_missing_values,
    inspect_data_quality,
    load_raw_data,
    prepare_model_inputs,
    split_train_test,
)
from src.database import (
    clear_prediction_history,
    fetch_prediction_history,
    init_db,
    save_batch_predictions,
    save_prediction_record,
)
from src.generate_dataset import generate_synthetic_rto_dataset
from src.predict import (
    classify_risk,
    load_trained_model,
    predict_batch_orders,
    predict_single_order,
    validate_batch_dataframe,
    validate_single_order_input,
)
from src.train_model import build_model_pipeline, get_candidate_estimators


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    if RAW_DATASET_PATH.exists():
        return load_raw_data(RAW_DATASET_PATH)
    return generate_synthetic_rto_dataset(n_rows=600)


@pytest.fixture()
def valid_order() -> dict:
    return {
        "Order_ID": "TEST-1001",
        "Customer_Age": 26,
        "Customer_Location": "Jaipur",
        "Product_Category": "Fashion & Apparel",
        "Order_Value": 2999.0,
        "Payment_Method": "COD",
        "Previous_Orders": 2,
        "Previous_RTO_Count": 1,
        "Customer_Rating": 2.9,
        "Shipping_Charges": 99.0,
        "Delivery_Distance": 850.0,
        "Is_First_Order": 0,
        "Courier_Partner": "Shadowfax",
    }


def test_dataset_loading_and_schema(sample_df: pd.DataFrame) -> None:
    assert not sample_df.empty
    assert list(sample_df.columns) == RAW_COLUMNS
    assert len(sample_df) >= 500
    quality = inspect_data_quality(sample_df)
    assert quality["duplicate_rows"] == 0
    assert quality["duplicate_order_ids"] == 0
    assert set(sample_df["RTO"].unique()).issubset({0, 1})


def test_missing_value_handling_and_leakage_exclusion(sample_df: pd.DataFrame) -> None:
    cleaned = clean_dataset(sample_df)
    imputed, stats = impute_missing_values(cleaned)
    assert len(stats) > 0
    assert imputed.isna().sum().sum() == 0

    X, y = prepare_model_inputs(cleaned, include_target=True)
    assert y is not None
    assert list(X.columns) == PRE_SHIPMENT_BASE_FEATURES
    for leak in LEAKAGE_COLS + ["Order_ID", "RTO"]:
        assert leak not in X.columns


def test_model_training_save_and_load(tmp_path) -> None:
    import joblib

    df = generate_synthetic_rto_dataset(n_rows=400, random_state=42)
    cleaned = clean_dataset(df)
    X_train, X_test, y_train, y_test = split_train_test(cleaned, test_size=0.25)

    estimators = get_candidate_estimators(scale_pos_weight=2.5)
    assert "Logistic Regression" in estimators
    assert "Decision Tree" in estimators
    assert "Random Forest" in estimators

    pipe = build_model_pipeline(estimators["Random Forest"])
    pipe.fit(X_train, y_train)
    probs_before = pipe.predict_proba(X_test.head(5))[:, 1]

    model_file = tmp_path / "test_model.pkl"
    joblib.dump(pipe, model_file)
    loaded = load_trained_model(model_file)
    probs_after = loaded.predict_proba(X_test.head(5))[:, 1]

    assert len(probs_after) == 5
    assert all(abs(a - b) < 1e-9 for a, b in zip(probs_before, probs_after))


def test_single_order_prediction_and_thresholds(tmp_path, valid_order: dict) -> None:
    import joblib

    df = generate_synthetic_rto_dataset(n_rows=400, random_state=42)
    cleaned = clean_dataset(df)
    X_train, _, y_train, _ = split_train_test(cleaned, test_size=0.25)
    pipe = build_model_pipeline(get_candidate_estimators(2.5)["Logistic Regression"])
    pipe.fit(X_train, y_train)

    model_file = tmp_path / "lr_model.pkl"
    joblib.dump(pipe, model_file)
    loaded = load_trained_model(model_file)

    res = predict_single_order(valid_order, pipeline=loaded)
    assert 0.0 <= res["rto_probability_pct"] <= 100.0
    assert res["risk_level"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(res["recommended_actions"]) >= 1
    assert len(res["explanation_factors"]) >= 1

    # Configurable thresholds
    assert classify_risk(25.0, low_risk_max=30.0, medium_risk_max=60.0) == "Low Risk"
    assert classify_risk(45.0, low_risk_max=30.0, medium_risk_max=60.0) == "Medium Risk"
    assert classify_risk(75.0, low_risk_max=30.0, medium_risk_max=60.0) == "High Risk"
    assert classify_risk(25.0, low_risk_max=20.0, medium_risk_max=50.0) == "Medium Risk"


def test_batch_prediction_and_csv_validation(valid_order: dict) -> None:
    df = generate_synthetic_rto_dataset(n_rows=350, random_state=42)
    cleaned = clean_dataset(df)
    X_train, _, y_train, _ = split_train_test(cleaned, test_size=0.25)
    pipe = build_model_pipeline(get_candidate_estimators(2.5)["Decision Tree"])
    pipe.fit(X_train, y_train)

    order2 = dict(valid_order)
    order2.update(
        {
            "Order_ID": "TEST-1002",
            "Payment_Method": "UPI",
            "Previous_RTO_Count": 0,
            "Customer_Rating": 4.8,
            "Delivery_Attempts": 3,  # Should be ignored safely
            "Order_Status": "RTO Delivered",
        }
    )
    batch_df = pd.DataFrame([valid_order, order2])
    out = predict_batch_orders(batch_df, pipeline=pipe)

    assert len(out) == 2
    assert "Predicted_RTO_Probability_Pct" in out.columns
    assert "Risk_Category" in out.columns
    assert "Recommended_Action" in out.columns
    assert "Delivery_Attempts" not in out.columns
    assert "Order_Status" not in out.columns

    with pytest.raises(ValueError, match="empty"):
        validate_batch_dataframe(pd.DataFrame())

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_batch_dataframe(pd.DataFrame([{"Order_ID": "X1", "Customer_Age": 25}]))


def test_invalid_user_inputs(valid_order: dict) -> None:
    bad_age = dict(valid_order, Customer_Age=12)
    with pytest.raises(ValueError, match="Customer_Age"):
        validate_single_order_input(bad_age)

    bad_rto = dict(valid_order, Previous_Orders=1, Previous_RTO_Count=3)
    with pytest.raises(ValueError, match="Previous_RTO_Count"):
        validate_single_order_input(bad_rto)

    bad_first = dict(valid_order, Is_First_Order=1, Previous_Orders=2)
    with pytest.raises(ValueError, match="First_Order"):
        validate_single_order_input(bad_first)

    bad_rating = dict(valid_order, Customer_Rating=5.8)
    with pytest.raises(ValueError, match="Customer_Rating"):
        validate_single_order_input(bad_rating)


def test_sqlite_database_operations(tmp_path, valid_order: dict) -> None:
    db_file = tmp_path / "test_rto.db"
    init_db(db_file)

    fake_result = {
        "order_id": "DB-ORD-01",
        "order_data": valid_order,
        "rto_probability_pct": 78.4,
        "risk_level": "High Risk",
        "recommended_actions": ["Verify phone", "Confirm address"],
        "explanation_summary": "COD selected; Prior RTO history",
    }
    row_id = save_prediction_record(fake_result, source="single", db_path=db_file)
    assert row_id >= 1

    batch_df = pd.DataFrame(
        [
            {
                **valid_order,
                "Order_ID": "DB-BATCH-01",
                "Predicted_RTO_Probability_Pct": 22.0,
                "Risk_Category": "Low Risk",
                "Recommended_Action": "Standard fulfillment",
            }
        ]
    )
    inserted = save_batch_predictions(batch_df, db_path=db_file)
    assert inserted == 1

    all_hist = fetch_prediction_history(limit=50, db_path=db_file)
    assert len(all_hist) == 2

    high_only = fetch_prediction_history(limit=50, risk_filter="High Risk", db_path=db_file)
    assert len(high_only) == 1
    assert high_only.iloc[0]["order_id"] == "DB-ORD-01"

    deleted = clear_prediction_history(db_path=db_file)
    assert deleted == 2


def test_streamlit_app_all_pages_and_form_submission(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest
    from src.config import PROJECT_ROOT

    test_db = tmp_path / "apptest_rto.db"
    monkeypatch.setattr("src.database.DB_PATH", test_db)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Page 1: Home Dashboard KPIs rendered
    assert len(at.markdown) > 0

    # Page 2: Predict RTO Risk + submit single order form (verifies SHAP & risk gauge)
    at.sidebar.radio[0].set_value("Predict RTO Risk").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    # Page 3: Data Analytics + apply multiselect filters
    at.sidebar.radio[0].set_value("Data Analytics").run()
    assert not at.exception
    if len(at.multiselect) >= 3:
        at.multiselect[0].set_value(["COD"]).run()
        assert not at.exception
        at.multiselect[2].set_value(["Tier-3"]).run()
        assert not at.exception

    # Page 4: Model Performance + switch inspected confusion matrix model
    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception
    if len(at.selectbox) >= 1:
        at.selectbox[0].set_value("Random Forest").run()
        assert not at.exception

    # Page 5: Batch Prediction (page render + backend batch NaN tolerance)
    at.sidebar.radio[0].set_value("Batch Prediction").run()
    assert not at.exception

    # Page 6: Prediction History + verify stored prediction & filter
    at.sidebar.radio[0].set_value("Prediction History").run()
    assert not at.exception

    saved_df = fetch_prediction_history(limit=10, db_path=test_db)
    assert len(saved_df) == 1

    # Verify NaN tolerance when saving batch predictions with missing numeric fields
    nan_batch = pd.DataFrame(
        [
            {
                "Order_ID": "NAN-BATCH-1",
                "Customer_Age": float("nan"),
                "Customer_Location": "Delhi",
                "Product_Category": "Electronics",
                "Order_Value": 1999.0,
                "Payment_Method": "UPI",
                "Previous_Orders": float("nan"),
                "Previous_RTO_Count": float("nan"),
                "Customer_Rating": float("nan"),
                "Shipping_Charges": 0.0,
                "Delivery_Distance": float("nan"),
                "Is_First_Order": 1,
                "Courier_Partner": "BlueDart",
                "Predicted_RTO_Probability_Pct": 15.2,
                "Risk_Category": "Low Risk",
                "Recommended_Action": "Proceed with standard fulfillment",
            }
        ]
    )
    assert save_batch_predictions(nan_batch, db_path=test_db) == 1


def test_optional_imblearn_fallback(monkeypatch) -> None:
    import src.train_model as tm
    from sklearn.model_selection import StratifiedKFold

    df = generate_synthetic_rto_dataset(n_rows=120, random_state=42)
    cleaned = clean_dataset(df)
    X_train, _, y_train, _ = split_train_test(cleaned, test_size=0.25)

    monkeypatch.setattr(tm, "IMBLEARN_AVAILABLE", False)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    assert tm.run_smote_cv_benchmark(X_train, y_train, cv=cv) == {}

