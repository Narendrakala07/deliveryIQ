# DeliverIQ — Intelligent Delivery Risk Prediction & Order Prioritization

End-to-end **classical machine learning** system that predicts delivery delay risk (`is_late`) and expected delivery duration (`actual_delivery_days`) strictly at order placement (`order_purchase_timestamp`) on the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), and prioritizes high-risk orders under a `5%` operational investigation budget (`500 / 10,000` daily orders).

## Key Highlights
- **Zero Post-Placement Leakage:** Excludes `order_approved_at`, `order_delivered_*`, `order_reviews`, and empirically proves `shipping_limit_date` is generated post-approval (`78.93%` exact 24h offset from `order_approved_at` vs `3.41%` from `order_purchase_timestamp`).
- **Strictly Causal Feature Pipeline:** Computes `114` placement-time features via a chronological sweep-line where historical outcomes enter entity averages only after `order_delivered_customer_date < t_order` (verified via adversarial future-perturbation tests in `tests/test_no_leakage.py`).
- **Comprehensive Classical ML Suite:** Benchmarks 8 classifiers (`Baseline_Prior`, `Baseline_DomainRule`, `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LightGBM`, `XGBoost`, `CatBoost`) and 9 regressors (`Baseline_Median`, `Baseline_PromisedDays`, `Baseline_CausalRouteHist`, `Ridge_LogTarget`, `RandomForest_Reg`, `HistGradientBoosting_Reg`, `LightGBM_Reg`, `XGBoost_Reg`, `CatBoost_Reg`) plus `P10`/`P90` quantile regressors, imbalance handling, and Platt calibration.
- **Operational Triage & Unseen Sellers:** Evaluated on strictly held-out future orders (`2018-06-01` to `2018-08-29`, `n = 18,603`) and separately on `2,399` previously unseen-seller orders (`Hybrid Risk Score` achieves `3.03×` daily-slot lift and `4.61×` global lift; `5.05×` lift on unseen sellers).
- **Interactive Dashboard:** 3-tab Streamlit app (`app/streamlit_app.py`) for operations queue triage, single-order placement risk simulation with live SHAP explanations, and evaluation inspection.

## Repository Structure

```text
├── app/
│   └── streamlit_app.py             # Interactive risk prediction & triage dashboard
├── data/
│   ├── raw/                         # Olist CSV tables (downloaded via Kaggle)
│   └── processed/                   # Causal parquet dataset & metadata
├── models/                          # Saved preprocessors, calibrators, causal snapshots & models
├── notebooks/
│   └── 01_eda.ipynb                 # Exploratory data analysis & leakage audit notebook
├── reports/
│   ├── figures/                     # 9 diagnostic EDA & evaluation plots
│   ├── technical_report.md          # Complete methodology, experiments & limitations
│   ├── eda_summary.json             # EDA audit statistics
│   ├── heldout_results.json         # Held-out test metrics summary
│   └── *.csv                        # Detailed val/test benchmark tables
├── scripts/
│   ├── generate_eda.py              # Generate EDA figures, summary JSON & 01_eda.ipynb
│   ├── build_dataset.py             # Build causal feature dataset & state snapshots
│   ├── train_models.py              # Train & tune classical ML models on train/val ONLY
│   └── evaluate_heldout.py          # Final held-out test evaluation, SHAP & error analysis
├── src/deliveriq/
│   ├── config.py                    # Paths, split dates, operational constants
│   ├── data.py                      # Table integration, geo cleaning & chronological splits
│   ├── features.py                  # Strictly causal sweep-line feature engine & preprocessors
│   ├── modeling.py                  # Calibration, categorical alignment, hybrid risk & LinearSHAP
│   ├── evaluation.py                # Classification, regression, budget sweep & daily simulation
│   └── inference.py                 # Real-time single-order & batch predictor
├── tests/
│   ├── test_no_leakage.py           # Adversarial causal invariance & leakage guard tests
│   ├── test_evaluation.py           # Ranking, calibration & regression metric tests
│   ├── test_inference.py            # Single-order prediction & SHAP smoke test
│   └── test_app.py                  # Streamlit AppTest UI verification
├── pyproject.toml
├── requirements.txt
└── DeliverIQ_Project_Statement.pdf
```

## Setup & Reproduction

1. **Create environment & install dependencies** (Python `>=3.11`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install --no-deps --no-build-isolation -e .
   ```

2. **Download the Olist dataset** into `data/raw/`:
   ```bash
   mkdir -p data/raw
   curl -fSL -o data/raw/brazilian-ecommerce.zip \
     https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce
   unzip -o data/raw/brazilian-ecommerce.zip -d data/raw/
   ```

3. **Run the reproducible end-to-end pipeline**:
   ```bash
   python scripts/generate_eda.py          # EDA summary, plots & notebooks/01_eda.ipynb
   python scripts/build_dataset.py         # Causal features + snapshots
   python scripts/train_models.py          # Train/tune on train & val strictly
   python scripts/evaluate_heldout.py      # Evaluate once on held-out test + SHAP + figures
   ```

4. **Run the automated test suite**:
   ```bash
   pytest -v tests/
   ```

5. **Launch the interactive Streamlit application**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

See [reports/technical_report.md](reports/technical_report.md) for the complete analysis, experimental tables, and operational caveats.
