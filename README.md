# AI-Based RTO (Return-to-Origin) Risk Predictor for D2C/E-commerce Sellers

An end-to-end Machine Learning and interactive analytics platform (**RTO Intelligence – AI-Powered Risk Prediction**) that helps Direct-to-Consumer (D2C) and e-commerce sellers identify high-risk orders **before dispatch**, reduce two-way shipping losses, and make data-backed fulfillment decisions.

---

## 1. Problem Statement & Business Use Case

Return-to-Origin (RTO) occurs when a shipped order cannot be delivered (often due to Cash-on-Delivery refusal, unreachable customers, or impulse checkout abandonment) and returns to the warehouse. In high-COD markets, RTO leads to:
- Double logistics costs (forward + reverse shipping)
- Blocked inventory and working capital delays
- Damaged packaging and lost operational bandwidth

Instead of discovering failed deliveries post-dispatch, this system scores every incoming order **prior to shipment** using customer history, payment method, product category, order value, and logistics distance—flagging elevated RTO risks and recommending targeted verification workflows.

> **Important Decision-Support Disclaimer:** Risk scores and preventive recommendations are statistical decision-support estimates based on historical patterns, not guaranteed RTO prevention or proof of causation.

---

## 2. Key Features

- **Synthetic Data Generator (`src/generate_dataset.py`):** Produces 6,500 realistic e-commerce orders across 20 attributes with meaningful behavioral risk patterns, ~26.02% class imbalance, controlled missing values, and zero duplicates.
- **Leakage-Free Preprocessing & Feature Engineering (`src/data_preprocessing.py`, `src/feature_engineering.py`):** Strictly excludes identifiers (`Order_ID`) and post-shipment attributes (`Delivery_Attempts`, `Order_Status`). Engineers domain signals (`Previous_RTO_Rate`, `Is_COD`, `Location_Tier`, `Pincode_Zone`, `Shipping_to_Order_Ratio`, `COD_High_Value_Interaction`, `COD_Distance_Interaction`, `Is_Weekend_Order`, `Is_Peak_Season`).
- **Multi-Model Training & Selection (`src/train_model.py`):** Compares Logistic Regression, Decision Tree, Random Forest, and XGBoost using 5-fold Stratified Cross-Validation, class-imbalance handling (`class_weight="balanced"` / `scale_pos_weight` + SMOTE CV benchmark), and holdout evaluation prioritizing **RTO Recall** and **ROC-AUC**.
- **Model Explainability (`src/evaluation.py`, `src/predict.py`):** Global feature importance, Mutual Information feature ranking, and local/global **SHAP** explanations.
- **Interactive 6-Page Streamlit App (`app.py`):**
  1. **Home Dashboard** — Executive KPIs and interactive Plotly trend/breakdown charts.
  2. **Predict RTO Risk** — Single-order risk scoring with configurable thresholds, Plotly risk gauge, SHAP factor breakdown, and tailored actions.
  3. **Data Analytics** — Interactive slicing across payment modes, product categories, city tiers, and couriers.
  4. **Model Performance** — Algorithm comparison table, ROC curves, confusion matrices, classification reports, and SHAP summary.
  5. **Batch Prediction** — CSV upload with schema validation, bulk scoring, and CSV export.
  6. **Prediction History** — Persistent SQLite audit log (`src/database.py`) with filtering and export.
- **Executable Jupyter Notebook (`notebooks/RTO_Risk_Analysis.ipynb`):** Complete end-to-end analytical workflow from EDA to model selection and sample prediction.
- **Automated Test Suite (`tests/test_prediction.py`):** Pytest coverage for schema, missing values, leakage exclusion, training, persistence, single/batch scoring, input validation, and SQLite CRUD.

---

## 3. Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.14)
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `joblib`
- **Explainability:** `shap`
- **Visualization:** `plotly`, `matplotlib`, `seaborn`
- **Web App & Storage:** `streamlit`, `sqlite3`
- **Notebooks & Testing:** `jupyter`/`nbconvert`, `nbformat`, `pytest`

---

## 4. Dataset Description (Synthetic)

**Source:** `data/raw/rto_orders.csv` (**Synthetic dataset** — 6,500 rows × 20 columns, `26.02%` RTO rate).

| Column | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `Order_ID` | String | Identifier (Excluded) | Unique order identifier (`ORD-100001`–`ORD-106500`) |
| `Customer_Age` | Float | Pre-shipment Feature | Customer age (18–68) |
| `Customer_Location` | Categorical | Pre-shipment Feature | Delivery city (22 Tier-1/2/3 cities) |
| `Product_Category` | Categorical | Pre-shipment Feature | 7 D2C categories (`Fashion & Apparel`, `Footwear`, etc.) |
| `Order_Value` | Float | Pre-shipment Feature | Total order amount (INR) |
| `Payment_Method` | Categorical | Pre-shipment Feature | `COD`, `UPI`, `Credit Card`, `Debit Card`, `Net Banking`, `Wallet` |
| `Delivery_Pincode` | String | Pre-shipment Feature | 6-digit Indian postal pincode (mapped to `Pincode_Zone`) |
| `Previous_Orders` | Int | Pre-shipment Feature | Customer's historical order count |
| `Previous_RTO_Count` | Int | Pre-shipment Feature | Customer's historical RTO count (`<= Previous_Orders`) |
| `Customer_Rating` | Float | Pre-shipment Feature | Platform buyer reliability rating (1.0–5.0) |
| `Shipping_Charges` | Float | Pre-shipment Feature | Charged delivery/COD surcharge (INR) |
| `Delivery_Distance` | Float | Pre-shipment Feature | Estimated transit distance (km) |
| `Order_Day` | Categorical | Pre-shipment Feature | Day of week (`Monday`–`Sunday`) |
| `Order_Month` | Int | Pre-shipment Feature | Month number (`1`–`12`) |
| `Is_First_Order` | Binary | Pre-shipment Feature | `1` if first-time buyer, `0` otherwise |
| `Product_Price` | Float | Pre-shipment Feature | Unit product price (INR) |
| `Courier_Partner` | Categorical | Pre-shipment Feature | Logistics carrier (`Delhivery`, `BlueDart`, etc.) |
| `Delivery_Attempts` | Int | **Post-shipment (Excluded)** | Delivery attempt count (dropped to prevent leakage) |
| `Order_Status` | Categorical | **Post-shipment (Excluded)** | Final fulfillment status (dropped to prevent leakage) |
| `RTO` | Binary | **Target Variable** | `1` = Return-to-Origin, `0` = Delivered |

**Limitations:** Because the dataset is synthetically generated using a calibrated probabilistic risk model, it captures realistic behavioral dynamics (such as elevated COD and repeat-RTO risk) but does not model external shocks like severe weather, courier network outages, or SKU-level manufacturing defects.

---

## 5. Project Architecture

```text
RTO-Risk-Predictor/
│
├── app.py                          # Multi-page Streamlit web application
├── requirements.txt                # Project dependencies
├── README.md                       # Project documentation
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── rto_orders.csv          # Synthetic 6,500-order dataset
│   └── processed/                  # Cleaned & stratified train/test splits
│
├── notebooks/
│   └── RTO_Risk_Analysis.ipynb     # End-to-end executable analysis notebook
│
├── models/
│   ├── rto_prediction_model.pkl    # Persisted best scikit-learn pipeline
│   ├── model_metrics.json          # Test, CV, SMOTE & ROC evaluation metrics
│   ├── feature_importance.csv      # Normalized model feature importances
│   └── feature_selection_mi.csv    # Mutual Information feature ranking
│
├── src/
│   ├── config.py                   # Paths, domain constants & risk thresholds
│   ├── generate_dataset.py         # Synthetic dataset generator
│   ├── data_preprocessing.py       # Cleaning, quality checks & stratified splitting
│   ├── feature_engineering.py      # DomainFeatureEngineer & ColumnTransformer
│   ├── eda.py                      # EDA statistics & static visualization suite
│   ├── evaluation.py               # Metrics, feature importance, SHAP & eval plots
│   ├── train_model.py              # Training, 5-fold CV, SMOTE benchmark & selection
│   ├── predict.py                  # Single/batch validation, scoring & explanations
│   └── database.py                 # Safe SQLite persistence for prediction history
│
├── visualizations/                 # Saved EDA & evaluation PNG charts
│
└── tests/
    └── test_prediction.py          # Automated pytest suite
```

---

## 6. Installation & How to Run

### 1. Clone / Enter Project Directory & Install Dependencies
```bash
cd RTO-Risk-Predictor
# Runtime dependencies (Streamlit Community Cloud / production app)
pip install -r requirements.txt

# Or install full dev, training, notebook, and test dependencies
pip install -r requirements-dev.txt
```
*(Note: `requirements.txt` pins `scikit-learn==1.8.0` and `numpy>=2.0.0,<3.0.0` to match the serialized model artifact `models/rto_prediction_model.pkl` and maintain Windows Python 3.14 compatibility. See [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Community Cloud instructions.)*

### 2. Generate Dataset & Train Models
```bash
python -m src.generate_dataset
python -m src.train_model
```

### 3. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
*(If `streamlit` is not directly on PATH on Windows, run `python -m streamlit run app.py`.)*

### 4. Execute the Jupyter Notebook
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/RTO_Risk_Analysis.ipynb
```

### 5. Run Automated Tests
```bash
pytest -v
```

---

## 7. Machine Learning Workflow & Model Evaluation

1. **Stratified Split:** 80% Train (`5,200` orders, `26.02%` RTO) / 20% Test (`1,300` orders, `26.00%` RTO) with `random_state=42`.
2. **Preprocessing Pipeline:** Median numeric imputation + `StandardScaler`; most-frequent categorical imputation + `OneHotEncoder(handle_unknown="ignore")`, fitted strictly on training folds.
3. **Class Imbalance Handling:** Balanced class weights (`class_weight="balanced"`, `scale_pos_weight`) compared alongside a 5-fold CV SMOTE benchmark.
4. **Model Comparison (Holdout Test Set):**

| Model | Accuracy | Precision | Recall (RTO) | F1-Score | ROC-AUC | PR-AUC | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | **0.7438** | 0.5052 | **0.7189** | **0.5934** | **0.8140** | **0.6268** | **0.8049** |
| Random Forest | 0.7631 | 0.5364 | 0.6538 | 0.5893 | 0.8060 | 0.5986 | 0.7936 |
| XGBoost | 0.7669 | 0.5432 | 0.6509 | 0.5922 | 0.7958 | 0.5878 | 0.7830 |
| Decision Tree | 0.7192 | 0.4706 | 0.6391 | 0.5420 | 0.7404 | 0.5160 | 0.7388 |

**Selection Rationale:** Using a composite score (`0.40 * ROC_AUC + 0.35 * Recall + 0.25 * F1_Score`) that prioritizes capturing actual RTO orders alongside ranking calibration, **Logistic Regression** achieved the strongest holdout ROC-AUC (`0.8140`), F1-score (`0.5934`), and RTO recall (`71.89%`).

---

## 8. Dashboard & Visualizations Preview

Static EDA and model evaluation outputs are saved in `visualizations/`:
- `01_rto_distribution.png` – `08_feature_distributions.png`: Exploratory data distributions, COD vs prepaid breakdown, city tier analysis, and correlation heatmap.
- `09_model_comparison.png` – `13_shap_feature_impact.png`: Model metric comparison, ROC curves, confusion matrix, feature importance, and SHAP impact chart.

Run `streamlit run app.py` to explore the interactive 6-page SaaS dashboard (`Home Dashboard`, `Predict RTO Risk`, `Data Analytics`, `Model Performance`, `Batch Prediction`, and `Prediction History`).

---

## 9. Future Improvements

- Calibrate probability outputs with isotonic regression / Platt scaling on real merchant production logs.
- Integrate address-quality NLP scoring and pincode-level historical courier SLA feeds.
- Add automated WhatsApp/IVR webhook integration for High-Risk order verification.
- Track post-shipment actual outcomes to detect data drift and trigger scheduled retraining.
