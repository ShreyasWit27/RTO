"""Central configuration for the RTO Risk Predictor project."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Key file paths
RAW_DATASET_PATH = RAW_DATA_DIR / "rto_orders.csv"
CLEANED_DATASET_PATH = PROCESSED_DATA_DIR / "cleaned_orders.csv"
TRAIN_DATASET_PATH = PROCESSED_DATA_DIR / "train_orders.csv"
TEST_DATASET_PATH = PROCESSED_DATA_DIR / "test_orders.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "rto_prediction_model.pkl"
METRICS_ARTIFACT_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
DB_PATH = DATA_DIR / "rto_predictions.db"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
DATASET_ROWS = 6500

# Target & Leakage columns
TARGET_COL = "RTO"
ID_COL = "Order_ID"
LEAKAGE_COLS = ["Delivery_Attempts", "Order_Status"]

# All 20 raw dataset columns
RAW_COLUMNS = [
    "Order_ID",
    "Customer_Age",
    "Customer_Location",
    "Product_Category",
    "Order_Value",
    "Payment_Method",
    "Delivery_Pincode",
    "Previous_Orders",
    "Previous_RTO_Count",
    "Customer_Rating",
    "Shipping_Charges",
    "Delivery_Distance",
    "Order_Day",
    "Order_Month",
    "Is_First_Order",
    "Product_Price",
    "Courier_Partner",
    "Delivery_Attempts",
    "Order_Status",
    "RTO",
]

# Pre-shipment features available before dispatch
PRE_SHIPMENT_BASE_FEATURES = [
    "Customer_Age",
    "Customer_Location",
    "Product_Category",
    "Order_Value",
    "Payment_Method",
    "Delivery_Pincode",
    "Previous_Orders",
    "Previous_RTO_Count",
    "Customer_Rating",
    "Shipping_Charges",
    "Delivery_Distance",
    "Order_Day",
    "Order_Month",
    "Is_First_Order",
    "Product_Price",
    "Courier_Partner",
]

# Domain categorical values
LOCATION_TIERS = {
    "Mumbai": ("Tier-1", "400"),
    "Delhi": ("Tier-1", "110"),
    "Bengaluru": ("Tier-1", "560"),
    "Hyderabad": ("Tier-1", "500"),
    "Chennai": ("Tier-1", "600"),
    "Pune": ("Tier-1", "411"),
    "Kolkata": ("Tier-1", "700"),
    "Ahmedabad": ("Tier-1", "380"),
    "Jaipur": ("Tier-2", "302"),
    "Lucknow": ("Tier-2", "226"),
    "Surat": ("Tier-2", "395"),
    "Indore": ("Tier-2", "452"),
    "Chandigarh": ("Tier-2", "160"),
    "Kochi": ("Tier-2", "682"),
    "Nagpur": ("Tier-2", "440"),
    "Patna": ("Tier-3", "800"),
    "Ranchi": ("Tier-3", "834"),
    "Guwahati": ("Tier-3", "781"),
    "Jodhpur": ("Tier-3", "342"),
    "Varanasi": ("Tier-3", "221"),
    "Siliguri": ("Tier-3", "734"),
    "Udaipur": ("Tier-3", "313"),
}

PRODUCT_CATEGORIES = [
    "Fashion & Apparel",
    "Footwear",
    "Electronics",
    "Beauty & Personal Care",
    "Home & Kitchen",
    "Health & Wellness",
    "Accessories & Jewelry",
]

PAYMENT_METHODS = [
    "COD",
    "UPI",
    "Credit Card",
    "Debit Card",
    "Net Banking",
    "Wallet",
]

COURIER_PARTNERS = [
    "Delhivery",
    "BlueDart",
    "Ecom Express",
    "Xpressbees",
    "Shadowfax",
    "DTDC",
]

ORDER_DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}

# Configurable risk classification thresholds (percentages 0-100)
DEFAULT_LOW_RISK_MAX = 30.0
DEFAULT_MEDIUM_RISK_MAX = 60.0
