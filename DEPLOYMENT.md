# Streamlit Community Cloud Deployment Guide

This guide covers preparing and deploying **AI-Based RTO (Return-to-Origin) Risk Predictor for D2C/E-commerce Sellers** to **Streamlit Community Cloud** (Linux hosting).

---

## 1. Repository Structure for Deployment

```text
RTO-Risk-Predictor/
├── .streamlit/
│   ├── config.toml                 # Cloud theme, headless server, upload limit
│   └── secrets.toml.example        # Template for optional external DB secrets
├── .gitignore                      # Excludes secrets, SQLite .db files, caches
├── app.py                          # Main Streamlit entry-point
├── requirements.txt                # Production runtime dependencies only
├── requirements-dev.txt            # Training, notebook & pytest dependencies
├── README.md
├── DEPLOYMENT.md
├── data/
│   ├── raw/rto_orders.csv          # (~802 KB) Synthetic historical dataset
│   └── processed/                  # Cleaned & split datasets (~1.45 MB total)
├── models/
│   ├── rto_prediction_model.pkl    # (~9 KB) Serialized scikit-learn pipeline
│   ├── model_metrics.json          # (~85 KB) Evaluation & CV metrics
│   ├── feature_importance.csv
│   └── feature_selection_mi.csv
├── notebooks/
│   └── RTO_Risk_Analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── generate_dataset.py
│   ├── predict.py
│   └── train_model.py
├── visualizations/                 # Static EDA & evaluation PNGs
└── tests/
    └── test_prediction.py
```

---

## 2. Production Dependencies & Configuration

### `requirements.txt` (Production Runtime)
Contains only the runtime packages required by `app.py` and the serialized pipeline (`models/rto_prediction_model.pkl`), matching `scikit-learn==1.8.0` and `numpy>=2.0.0,<3.0.0` so pickle unserialization succeeds cleanly on Linux:
- `numpy>=2.0.0,<3.0.0`
- `pandas>=2.2.0,<4.0.0`
- `scikit-learn==1.8.0`
- `joblib>=1.4.0`
- `shap>=0.46.0`
- `matplotlib>=3.9.0`
- `seaborn>=0.13.0`
- `plotly>=5.22.0`
- `streamlit>=1.50.0`

### `.streamlit/config.toml`
Configures the SaaS palette, headless mode (`headless = true`), 50 MB CSV upload limit (`maxUploadSize = 50`), and disables telemetry (`gatherUsageStats = false`).

### Main Entry-Point File
- **`app.py`** (located at the root of `RTO-Risk-Predictor/`)

---

## 3. SQLite Storage Behavior on Streamlit Community Cloud

- The **Prediction History** page uses SQLite (`data/rto_predictions.db`, with automatic fallback to the OS temp directory if the repo folder is read-only).
- **Important Limitation:** Streamlit Community Cloud containers have an **ephemeral local filesystem**. Any records saved to local SQLite during live usage may be wiped when the app sleeps, restarts, or redeploys.
- **Recommended Production Upgrade:** If permanent multi-session audit history is required, configure an external managed database (e.g., PostgreSQL, Supabase, or Turso) and store connection credentials in **Streamlit Cloud App Settings → Secrets** (following `.streamlit/secrets.toml.example`). Never commit `.streamlit/secrets.toml` to GitHub.

---

## 4. Git Commands to Upload to GitHub

*(Run inside `RTO-Risk-Predictor/` only after reviewing `git status` and confirming no secrets or `.db` files are staged.)*

```bash
cd RTO-Risk-Predictor
git init -b main
git status
git add .
git commit -m "Prepare RTO Risk Predictor for Streamlit Community Cloud deployment"
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## 5. Step-by-Step Streamlit Community Cloud Deployment

1. Push the `RTO-Risk-Predictor` repository to your GitHub account (public or private).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **Create app** (or **New app**) → **Deploy a public app from GitHub** (or choose private repo access).
4. Set the deployment parameters:
   - **Repository:** `<your-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version (Advanced settings):** Choose **Python 3.12** or **Python 3.13** (compatible with `scikit-learn==1.8.0` and `numpy>=2.0.0`).
5. *(Optional)* Under **Advanced settings → Secrets**, paste TOML secrets if connecting an external database.
6. Click **Deploy!** and monitor the build logs until Streamlit finishes installing `requirements.txt` and starts the app.

---

## 6. Post-Deployment Public URL Verification Checklist

Once your `https://<app-name>.streamlit.app` URL loads:
- [ ] **Home Dashboard:** Confirm KPI cards (`6,500` orders, `26.02%` RTO rate, `AUC 0.814`) and all 5 Plotly charts load with zero errors.
- [ ] **Predict RTO Risk:** Submit a sample high-risk COD order and a low-risk UPI order; verify probability gauge, risk badge, SHAP factor bar chart, and preventive actions.
- [ ] **Sidebar Thresholds:** Adjust the Low/Medium threshold sliders and verify risk badges update accordingly.
- [ ] **Data Analytics:** Apply Payment Method, Product Category, City Tier, and Courier Partner filters; verify filtered KPIs and all 4 tabs render.
- [ ] **Model Performance:** Confirm comparison table, ROC curves, confusion matrix selector, classification report, and SHAP/feature importance display cleanly.
- [ ] **Batch Prediction:** Click **Download Sample Batch CSV Template**, upload that CSV back, run predictions, and download `rto_batch_predictions.csv`.
- [ ] **Prediction History:** Confirm newly scored single/batch records appear, test risk filtering, export CSV, and verify the cloud persistence notice renders.
