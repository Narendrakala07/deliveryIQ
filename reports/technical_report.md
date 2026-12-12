# DeliverIQ Technical Report: Intelligent Delivery Risk Prediction and Order Prioritization

**Scope:** Classical Machine Learning (No Deep Learning, LLMs, or External Pretrained Models)  
**Dataset:** Brazilian E-Commerce Public Dataset by Olist (`99,441` total orders; `96,470` delivered orders with observed delivery timestamps)  
**Operational Benchmark:** `10,000` daily orders / `500` investigation slots (`5.0%` capacity)

---

## 1. Executive Summary

DeliverIQ predicts delivery delays and expected delivery durations strictly at order placement (`order_purchase_timestamp`) and prioritizes high-risk orders for manual logistics investigation under a fixed `5%` operational budget (`500 / 10,000` slots).

Key findings on the strictly held-out chronological test horizon (`2018-06-01` to `2018-08-29`, `n = 18,603`, base late rate `3.61%`):
- **Global Top-5% Prioritization (`930 / 18,603` slots):**
  - **Expected Excess Delay (`Ridge_LogTarget - promised_days`)** captures **169 / 672** late deliveries (**18.17% Precision@5%**, **25.15% Recall@5%**, **5.03× Lift** over random, `~91` catches per 10,000 daily orders vs `~15` for random selection).
  - **DeliverIQ Hybrid Risk Score (`w_reg = 0.30` combining Platt-calibrated `LogisticRegression` and `Ridge_LogTarget` margin)** captures **155 / 672** late deliveries (**16.67% Precision@5%**, **23.07% Recall@5%**, **4.61× Lift**).
- **Fixed Day-by-Day 5% Capacity Simulation (`90` test days, `931` daily slots total):**
  - **DeliverIQ Hybrid Risk Score (`w_reg = 0.30`)** ranks **#1 overall** across all models and heuristics (**10.96% Precision@5%**, **15.18% Recall@5%**, **3.03× Lift** vs `0.89×` random and `2.65×` Tightest Promised SLA). Within individual days, orders share the same checkout promise policy, making the fusion of calibrated probability and predicted transit duration decisively superior to deadline heuristics.
- **Temporal Robustness of Regularized Linear Models vs GBDTs:**
  - Across `train -> val` and `val -> test`, Olist underwent major non-stationary shifts: postal disruptions in Feb–Mar 2018 (`16–21%` late rate), faster summer 2018 transit times (`7.35d` median in test vs `11.64d` in train), and an abrupt tightening of checkout promises in Aug 2018 (`13.4d` median promised vs `27.3d` in Jun 2018).
  - Regularized linear models (**`LogisticRegression`**: `Test PR-AUC = 0.1063`, `ROC-AUC = 0.7418`, `ECE = 0.0070`; **`Ridge_LogTarget`**: `Test MAE = 3.97d`, `MdAE = 2.83d`, `<=3d = 52.2%`) significantly outperformed gradient-boosted trees (`LightGBM`, `XGBoost`, `CatBoost`, `HistGradientBoosting`), which latched onto monotonic temporal proxies (`platform_orders_7d` was LightGBM's #1 SHAP feature at `0.348`) and strike-era route spikes.
- **Cold-Start Generalization to Previously Unseen Sellers:**
  - On the `2,399` held-out orders from sellers **never seen prior to `2018-06-01`** (`12.90%` of test orders), DeliverIQ maintained strong ranking and duration accuracy (**`PR-AUC = 0.1314`**, **`ROC-AUC = 0.7415`**, **`Hybrid P@5% = 20.00%`**, **`5.05×` Lift**, **`MAE = 3.10d`**) by falling back cleanly via Empirical Bayes smoothing to stationary route, geographic, and product-level signals.

---

## 2. Data Architecture, Leakage Prevention & Selection Bias

### 2.1 Unit of Analysis & Multi-Table Integration
Prediction occurs at the **`order_id`** level at `order_purchase_timestamp` across 9 Olist tables (`orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`, `products`, `geolocation`, `product_category_name_translation`).
- **Multi-item / multi-seller orders:** `9,803` orders have `>1` item and `1,278` have `>1` distinct seller. We assign the highest-value item's seller/product as primary while retaining order-level aggregates (`n_items`, `n_distinct_sellers`, `is_multi_seller`, `max_seller_customer_km`, `min_seller_customer_km`, `any_cross_state`, `total_weight_g`, `total_volume_cm3`, Correios volumetric weight, `max_dim_cm`, and oversize indicators).
- **Geolocation outlier removal:** `42` raw geolocation points fall outside Brazil's bounding box (`lat ∈ [-34, 6]`, `lng ∈ [-75, -34]`). Filtering these out before computing per-ZIP medians (with state centroid -> national centroid fallbacks) yields `100%` clean geodesic distance coverage.

### 2.2 Strict At-Order-Placement Leakage Audit
All post-placement fields are strictly excluded: `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, `order_reviews.*`, `order_status`, and **`shipping_limit_date`**.
- **Empirical proof on `shipping_limit_date`:** In `olist_order_items_dataset.csv`, `(shipping_limit_date - order_approved_at)` is an exact integer multiple of `24h` for **`78.93%`** of items (median `144.0h`), compared to only **`3.41%`** from `order_purchase_timestamp`. Thus `shipping_limit_date` is generated *post-payment-approval* and would leak payment clearing delays (such as `boleto` clearing lag) if included.

### 2.3 Target Definitions & Empirical Review Validation
- **Regression Target (`actual_delivery_days`):** `(order_delivered_customer_date - order_purchase_timestamp)` in days (`mean = 12.56d`, `median = 10.22d`, `95th pct = 29.27d`, `max = 209.63d`, `0` negative values).
- **Classification Target (`is_late`):** Because `order_estimated_delivery_date` is stored at `00:00:00` midnight for all `99,441` orders (representing a promised calendar date), we validate the boundary using customer review scores (strictly in EDA):
  - Deliveries on the promised calendar date (`0 to +24h`, `n = 1,280`) retain a **`4.03`** mean review score (`12.4%` `<=2`-star rate), closely matching deliveries `-1d to 0d` early (`4.16` mean, `11.0%` low).
  - Deliveries `+1d to +2d` after the promised date (`n = 820`) drop to **`3.73`** (`19.6%` low), `+2d to +5d` drop to **`2.81`** (`46.2%` low), and `>+5d` plunge to **`1.78`** (`76.8%` low).
  - We therefore define **`is_late = (delivered_date > estimated_date)`** (`6.77%` overall) and also verify sensitivity on timestamp-level **`is_late_ts = (delivered_ts > estimated_ts)`** (`8.11%` overall).

### 2.4 Handling Undelivered/Cancelled Orders & Selection Bias
Of `99,441` total orders, `2,971` are excluded from supervised targets (`1,107` `shipped`, `625` `canceled`, `609` `unavailable`, `314` `invoiced`, `301` `processing`, `5` `created`, `2` `approved`, plus `8` `delivered` orders missing `order_delivered_customer_date`). Note that `6` `canceled` rows also carry a delivery timestamp and are excluded for status consistency.
- **Resulting Selection Bias:** Non-delivered orders are **not missing completely at random**. `unavailable` orders have a median price of **`204.45 BRL`** (over `2.3×` the `86.58 BRL` median for delivered orders) and higher boleto usage (`24.6%` vs `19.9%`); `processing` (`129.90 BRL`) and `invoiced` (`119.70 BRL`) orders are similarly costlier, while September–October 2018 orders are completely right-censored by the dataset snapshot cutoff (`2018-10-17`). Models trained only on surviving delivered orders therefore face survivorship bias and cannot directly distinguish cancellation/stockout risk from transit-delay risk.

![Temporal Dynamics](figures/01_temporal_dynamics.png)
![Target Validation and Duration](figures/02_target_validation_and_duration.png)
![Geography and Distance](figures/03_geography_and_distance.png)
![Selection Bias and Sellers](figures/04_selection_bias_and_sellers.png)

---

## 3. Chronological Splits & Strictly Causal Feature Engineering

### 3.1 Split Protocol
| Split | Date Window | Orders | Late Rate (`is_late`) | Late Rate (`is_late_ts`) | Median Delivery | Unseen-Seller Orders |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | `2016-09-15` → `2018-03-31` | 64,320 | 7.95% | 9.16% | 11.64 d | — |
| **Validation** | `2018-04-01` → `2018-05-31` | 13,547 | 5.53% | 6.77% | 9.25 d | 1,440 (10.63%) |
| **Held-Out Test** | `2018-06-01` → `2018-08-29` | 18,603 | 3.61% | 5.48% | 7.35 d | 2,399 (12.90%) |

All preprocessing (`StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`), hyperparameter tuning (Optuna), Platt calibration, and hybrid risk weights were fit strictly on `train`/`val` without inspecting `test`.

### 3.2 Causal Sweep-Line Feature Pipeline (`114` Features)
To guarantee zero leakage even *within* the training split, `src/deliveriq/features.py` processes orders in an explicit chronological sweep-line (`106` numeric + `8` categorical features):
1. **Static Placement Features:** Geodesic `haversine_km`, multi-seller min/max distance, CEP postal zone prefixes, Brazilian holiday-aware `promised_business_days`, payment flags (`uses_boleto`, installments), Correios volumetric weight & oversize indicators, and cyclical timestamp features.
2. **Causal Placement Workload Stream:** Counts orders placed strictly before `t_order` (`seller_prior_orders`, `seller_orders_7d`, `seller_orders_30d`, `seller_days_since_first_order`, `seller_is_cold_start`, `customer_prior_orders`, `platform_orders_7d`), batching identical timestamps so simultaneous orders never leak.
3. **Causal Resolved-Outcome Stream:** Outcomes (`is_late`, `actual_delivery_days`, `delay_days`) enter historical dictionaries **only** once `order_delivered_customer_date < t_order`. Seller (`m=10`), route (`m=20`), state (`m=20`), and category (`m=20`) statistics apply Empirical Bayes smoothing toward the causal recent global prior, producing expectation-gap features (`promised_vs_route_hist_gap`, `promised_vs_seller_hist_gap`).
- **Automated Verification:** `tests/test_no_leakage.py` adversarially mutates all unresolved outcomes (`order_delivered_customer_date >= t_cut`) and future placements (`order_purchase_timestamp > t_cut`) and verifies bit-for-bit identical earlier feature matrices.

---

## 4. Classical ML Benchmarks, Imbalance Handling & Calibration

### 4.1 Classification Results (`is_late`)

| Model | Val PR-AUC | Val ROC-AUC | Val P@5% | Test PR-AUC | Test ROC-AUC | Test P@5% | Test Lift@5% | Test Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** | **0.1909** | 0.7713 | **25.41%** | **0.1063** | **0.7418** | **14.41%** | **3.99×** | **0.0339** |
| **Baseline_DomainRule** | 0.0993 | 0.6759 | 13.74% | 0.0944 | 0.7370 | 12.80% | 3.54× | 0.0416 |
| **CatBoost** | 0.1790 | 0.7634 | 24.37% | 0.0712 | 0.7071 | 7.53% | 2.08× | 0.0416 |
| **LightGBM** | 0.1838 | 0.7690 | 23.63% | 0.0536 | 0.6351 | 6.45% | 1.79× | 0.0434 |
| **XGBoost** | 0.1659 | 0.7507 | 23.78% | 0.0519 | 0.6261 | 6.67% | 1.85× | 0.0391 |
| **RandomForest** | 0.1792 | 0.7518 | 23.63% | 0.0483 | 0.6001 | 5.48% | 1.52× | 0.1049 |
| **HistGradientBoosting** | 0.1888 | **0.7749** | **25.41%** | 0.0449 | 0.5778 | 6.13% | 1.70× | 0.0452 |
| **Baseline_Prior** | 0.0553 | 0.5000 | 10.93% | 0.0361 | 0.5000 | 2.90% | 0.80× | 0.0367 |

*(Target-definition sensitivity check on Test `is_late_ts`: `LogisticRegression` achieves `PR-AUC = 0.1510` and `P@5% = 20.22%`, confirming stability across target boundary choices.)*

### 4.2 Class Imbalance & Probability Calibration Ablation (`LightGBM`)
Under `~3.6–7.9%` late prevalence, aggressive positive reweighting (`scale_pos_weight = 11.58`) degraded ranking and severely miscalibrated probabilities:

| Variant | Val PR-AUC | Val ECE | Val P@5% | Test PR-AUC | Test Brier | Test ECE | Test P@5% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LightGBM_Unweighted` | **0.1838** | 0.0391 | 23.63% | **0.0536** | 0.0434 | 0.0530 | **6.45%** |
| `LightGBM_Balanced (scale_pos_weight)` | 0.1628 | 0.2621 | 20.68% | 0.0492 | 0.1278 | 0.2483 | 5.91% |
| `LightGBM_Unweighted + Platt` | 0.1818 | **0.0022** | **24.22%** | **0.0536** | 0.0374 | 0.0161 | **6.45%** |
| `LightGBM_Balanced + Platt` | 0.1600 | 0.0033 | 20.97% | 0.0492 | **0.0362** | **0.0127** | 5.91% |

Platt scaling on unweighted log-loss models (and on the selected `LogisticRegression`, reaching **`Test ECE = 0.0070`**, **`Brier = 0.0339`**) provides calibrated risk probabilities without sacrificing ranking precision.

### 4.3 Delivery Duration Regression Results (`actual_delivery_days`)

| Model | Val MAE (d) | Val MdAE (d) | Val <=3d | Test MAE (d) | Test RMSE (d) | Test MdAE (d) | Test R² | Test <=3d | Test <=5d |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ridge_LogTarget** | **4.361** | **2.911** | **51.2%** | **3.969** | **5.784** | **2.834** | **+0.013** | **52.2%** | **71.8%** |
| **LightGBM_Reg** | 4.710 | 3.685 | 41.0% | 4.599 | 6.097 | 3.822 | -0.097 | 40.3% | 61.7% |
| **CatBoost_Reg** | 4.954 | 3.915 | 38.8% | 4.932 | 6.571 | 3.912 | -0.274 | 40.0% | 60.3% |
| **HistGradientBoosting_Reg** | 4.932 | 3.914 | 39.3% | 5.041 | 6.688 | 4.089 | -0.320 | 38.6% | 58.4% |
| **XGBoost_Reg** | 4.962 | 3.965 | 37.7% | 5.162 | 6.669 | 4.276 | -0.313 | 35.2% | 57.1% |
| **Baseline_CausalRouteHist** | 5.187 | 4.466 | 33.2% | 5.205 | 6.494 | 4.842 | -0.245 | 28.9% | 52.0% |
| **Baseline_Median** | 6.005 | 4.957 | 28.4% | 5.218 | 6.552 | 4.765 | -0.267 | 28.0% | 52.0% |
| **RandomForest_Reg** | 6.081 | 5.204 | 27.9% | 6.646 | 8.082 | 6.033 | -0.928 | 23.6% | 41.2% |
| **Baseline_PromisedDays** | 12.857 | 12.234 | 6.5% | 12.718 | 15.430 | 11.370 | -6.026 | 11.2% | 18.4% |

- **Why `Ridge_LogTarget` beat all tree regressors:** A controlled validation ablation (`LightGBM_LogTarget` yielded `4.712d` MAE) proved that `log1p(y)` alone did not close the gap; rather, `Ridge_LogTarget` predicted near-unbiased durations (`-0.22d` val bias vs `+0.91d` for `LightGBM_Reg`) because tree splits memorized monotonic growth (`platform_orders_7d`) and Feb–Mar 2018 strike spikes. Meanwhile, `Ridge_LogTarget` cuts Olist's raw checkout estimation error (`12.72d` MAE) by **68.8%**.

![Model Comparison](figures/05_model_comparison.png)

---

## 5. Operational Prioritization (`10,000 / 500` Slots) & Budget Sensitivity

We evaluate prioritization under **both** (a) a global test pool (`930 / 18,603` slots = `5%`) and (b) a strict **day-by-day 5% slot cap** across all 90 test days (`931` slots total):

| Strategy | Global Test P@5% | Global Test Recall@5% | Global Lift@5% | Global Catches / 10k | Daily-Cap P@5% | Daily-Cap Recall@5% | Daily Lift@5% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hybrid Risk Score (`w_reg=0.30`)** | 16.67% | 23.07% | 4.61× | 83.3 | **10.96%** | **15.18%** | **3.03×** |
| **Regression Expected Margin (`Pred - Promised`)** | **18.17%** | **25.15%** | **5.03×** | **90.9** | 9.77% | 13.54% | 2.71× |
| **Tightest Promised SLA** | 17.63% | 24.40% | 4.88× | 88.2 | 9.56% | 13.24% | 2.65× |
| **Best Classifier (`LogisticRegression`)** | 14.41% | 19.94% | 3.99× | 72.0 | 10.53% | 14.58% | 2.91× |
| **Baseline Domain Rule** | 12.80% | 17.71% | 3.54× | 64.0 | 9.24% | 12.80% | 2.56× |
| **Causal Seller Hist Late Rate** | 4.09% | 5.65% | 1.13× | 20.4 | 5.05% | 6.99% | 1.40× |
| **Highest Freight Value** | 3.44% | 4.76% | 0.95× | 17.2 | 3.33% | 4.61% | 0.92× |
| **Random Selection** | 2.90% | 4.02% | 0.80× | 14.5 | 3.22% | 4.46% | 0.89× |

- **Budget Sweep (`1%` to `50%`):** With `Hybrid Risk Score (w=0.30)`, late-order capture rises smoothly from **`5.95%`** at `1%` budget (`5.95×` lift) -> **`23.07%`** at `5%` -> **`36.46%`** at `10%` -> **`56.40%`** at `20%` -> **`71.28%`** at `30%` -> **`86.61%`** at `50%`.

![Operational Prioritization](figures/06_operational_prioritization_budget.png)

---

## 6. Chronological Drift & Generalization to Unseen Sellers

| Held-Out Test Cohort | Orders | Late Rate | PR-AUC | ROC-AUC | Hybrid P@5% | Recall@5% | Lift@5% | Reg MAE | Reg <=3d |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All Test Orders** | 18,603 | 3.61% | 0.1063 | 0.7418 | 16.67% | 23.07% | 4.61× | 3.97 d | 52.2% |
| **Known Sellers (Seen pre-Test)** | 16,204 | 3.56% | 0.1063 | 0.7433 | 16.17% | 22.70% | 4.54× | 4.10 d | 50.9% |
| **Previously Unseen Sellers (New in Test)** | 2,399 | 3.96% | **0.1314** | 0.7415 | **20.00%** | **25.26%** | **5.05×** | **3.10 d** | **60.9%** |
| **Order-Level Cold Start (`0` prior orders)** | 516 | 3.68% | **0.2288** | **0.7861** | **26.92%** | **36.84%** | **7.31×** | 3.63 d | 54.3% |

- **Monthly Drift (`2018-06` → `2018-08`):** As Olist cut median promised windows from `27.3d` (`2018-06`, `1.16%` late) to `19.3d` (`2018-07`, `3.38%` late) to `13.4d` (`2018-08`, `6.19%` late), `Ridge_LogTarget` MAE steadily improved from `4.53d` (`06`) → `4.11d` (`07`) → **`3.30d`** (`08`), while classification lift remained strong (`4.79×` → `3.65×` → `2.74×`).

![Calibration and Unseen Sellers](figures/07_calibration_and_unseen_sellers.png)

---

## 7. Major Delay Drivers (SHAP Interpretability) & Error Analysis

- **Global Delay & Duration Drivers:** LinearSHAP attributions on `LogisticRegression` and `Ridge_LogTarget` highlight:
  1. **Active Seller Queue / Backlog** (`seller_prior_orders` vs `seller_resolved_count`: sellers accumulating unresolved orders face higher congestion delays).
  2. **Promised Window Tightness** (`promised_log_days`): tighter promised SLAs drive sharply higher lateness risk.
  3. **Geography & Distance** (`customer_cep_prefix1`, `customer_region`, `customer_state`, `min_seller_customer_km`, `log_haversine_km`, `same_state`, `route_state_pair`, `route_hist_mean_days`): Northeast/North and cross-state routes exhibit much longer transit tails than intra-São Paulo orders.
  4. **Payment Clearing Lag** (`primary_payment_type` / `uses_boleto`): bank-slip clearing consumes 1–3 days of the promised delivery window.
- **Triage Error Profile (`Top 5%` Investigated):**
  - `TP (n=155)`: tight deadlines (`6.59d` median promised), high `boleto` rate (`30.3%`), median `4.0d` late.
  - `FP (n=775)`: median `-6.0d` margin (arrived **7 days closer to the deadline** than `TN` `-13.0d`), long distance (`688.6 km` median vs `393.7 km` `TN`), high `boleto` share (`30.1%`). Many `FP`s are legitimately borderline orders rather than random noise.
  - `FN (n=517)`: short-haul orders (`149.8 km` median) with normal promises (`10.4d` median) that suffered unexpected localized fulfillment spikes (`16.5d` median actual).

![SHAP Feature Importance](figures/08_shap_feature_importance.png)
![Error Analysis](figures/09_error_analysis.png)

---

## 8. Limitations & Operational Caveats

1. **Observational Risk vs Causal Intervention:** Identifying an order as high-risk does **not** prove that manually investigating or intervening on that order would have prevented the delay. Estimating intervention uplift requires randomized A/B experiments.
2. **Non-Random Selection Bias:** Models evaluate only delivered orders (`96,470 / 99,441`); higher-priced `unavailable` (`204.45 BRL` median) and `canceled` orders are excluded, so live deployment at placement also encounters orders that cancel before shipping.
3. **Policy & Carrier Regime Non-Stationarity:** Olist altered its checkout promise formula mid-2018 and Brazilian carriers experienced discrete shocks (Black Friday, postal disruptions, truckers' strike). Production deployment should pair periodic sliding-window retraining with continuous recalibration of the `P10`/`P90` prediction bands (whose test coverage shifted to `57.2%` under faster summer 2018 delivery speeds).
4. **Unobserved External Variables:** Carrier handoff capacity, weather, and exact seller stock inventory are absent at order placement and impose an irreducible noise floor on short-haul unexpected delays (`FN`).
