"""Interactive DeliverIQ Risk Prediction and Order Prioritization Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import (
    DAILY_ORDERS_ASSUMED,
    DATA_PROCESSED_DIR,
    DEFAULT_INVESTIGATION_BUDGET_FRAC,
    MODELS_DIR,
    REPORTS_DIR,
)
from deliveriq.evaluation import top_k_metrics
from deliveriq.inference import DeliverIQPredictor

st.set_page_config(
    page_title="DeliverIQ — Delivery Risk & Order Prioritization",
    page_icon="📦",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> DeliverIQPredictor:
    return DeliverIQPredictor(MODELS_DIR)


@st.cache_data
def load_eval_artifacts() -> dict:
    test_pred = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
    full_feats = pd.read_parquet(
        DATA_PROCESSED_DIR / "deliveriq_features.parquet",
        columns=[
            "order_id",
            "seller_hist_late_rate",
            "route_hist_mean_days",
            "primary_payment_type",
            "primary_seller_state",
            "customer_state",
            "primary_category",
        ],
    )
    test_pred = test_pred.merge(
        full_feats[["order_id", "seller_hist_late_rate", "route_hist_mean_days", "primary_payment_type"]],
        on="order_id",
        how="left",
    )
    with open(REPORTS_DIR / "heldout_results.json") as f:
        heldout_json = json.load(f)

    return {
        "test_pred": test_pred,
        "heldout_json": heldout_json,
        "clf_table": pd.read_csv(REPORTS_DIR / "test_classification_results.csv"),
        "reg_table": pd.read_csv(REPORTS_DIR / "test_regression_results.csv"),
        "budget_sweep": pd.read_csv(REPORTS_DIR / "test_budget_sweep.csv"),
        "daily_sim": pd.read_csv(REPORTS_DIR / "test_daily_slot_simulation.csv"),
        "cohorts": pd.read_csv(REPORTS_DIR / "test_unseen_seller_cohorts.csv"),
        "shap_clf": pd.read_csv(REPORTS_DIR / "shap_importance_classifier.csv"),
        "shap_reg": pd.read_csv(REPORTS_DIR / "shap_importance_regressor.csv"),
        "error_analysis": pd.read_csv(REPORTS_DIR / "test_error_analysis.csv"),
        "states": sorted(full_feats["customer_state"].dropna().unique().tolist()),
        "categories": sorted(full_feats["primary_category"].dropna().unique().tolist()),
    }


def main() -> None:
    st.title("📦 DeliverIQ — Intelligent Delivery Risk Prediction & Order Prioritization")
    st.caption(
        "Classical ML system using strictly at-order-placement causal features • "
        "Operational benchmark: 10,000 daily orders / 500 investigation slots (5%)"
    )

    if not (REPORTS_DIR / "test_predictions.parquet").exists():
        st.error("Model evaluation artifacts not found. Run `scripts/train_models.py` and `scripts/evaluate_heldout.py` first.")
        return

    predictor = load_predictor()
    arts = load_eval_artifacts()
    test_df = arts["test_pred"]
    heldout = arts["heldout_json"]

    with st.sidebar:
        st.header("System Configuration")
        st.markdown(f"**Classifier:** `{predictor.best_clf_name}` (Platt-calibrated)")
        st.markdown(f"**Regressor:** `{predictor.best_reg_name}` (+ P10/P90 quantiles)")
        st.markdown(f"**Hybrid Weight (`reg`):** `{predictor.hybrid_weight:.2f}`")
        st.divider()
        st.markdown("**Held-Out Test Horizon:** `2018-06-01` → `2018-08-29`")
        st.markdown(f"**Test Orders:** `{len(test_df):,}`")
        st.markdown(f"**Unseen-Seller Orders:** `{int(test_df['is_unseen_seller_split'].sum()):,}` ({test_df['is_unseen_seller_split'].mean():.1%})")
        st.markdown(f"**Test Late Rate:** `{test_df['is_late'].mean():.2%}`")
        st.info(
            "Leakage Guard: Excludes `order_approved_at`, `shipping_limit_date`, "
            "`order_delivered_*`, and `order_reviews`. All historical statistics use "
            "strictly prior resolved outcomes."
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Operations Triage Queue",
            "🧪 Single-Order Placement Simulator",
            "📊 Model Performance & Unseen Sellers",
        ]
    )

    # =========================================================================
    # TAB 1: OPERATIONS TRIAGE QUEUE
    # =========================================================================
    with tab1:
        c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
        with c1:
            cohort_choice = st.selectbox(
                "Order Slice",
                [
                    "All Held-Out Test Orders (Jun–Aug 2018)",
                    "August 2018 (Tight Promised Windows)",
                    "July 2018",
                    "June 2018",
                    "Previously Unseen Sellers Only",
                    "Known Sellers Only",
                ],
            )
        with c2:
            strat_choice = st.selectbox(
                "Prioritization Strategy",
                [
                    "DeliverIQ Hybrid Risk Score",
                    "Calibrated Late Probability P(late)",
                    "Expected Excess Delay (Pred - Promised)",
                    "Causal Seller Hist Late Rate",
                    "Tightest Promised Window",
                    "Highest Freight Value",
                ],
            )
        with c3:
            budget_pct = st.slider(
                "Investigation Budget (% of daily orders; 5% = 500 / 10,000 slots)",
                min_value=1.0,
                max_value=30.0,
                value=5.0,
                step=0.5,
            )

        budget_frac = budget_pct / 100.0
        if cohort_choice == "August 2018 (Tight Promised Windows)":
            sub = test_df[test_df["ym"] == "2018-08"].copy()
        elif cohort_choice == "July 2018":
            sub = test_df[test_df["ym"] == "2018-07"].copy()
        elif cohort_choice == "June 2018":
            sub = test_df[test_df["ym"] == "2018-06"].copy()
        elif cohort_choice == "Previously Unseen Sellers Only":
            sub = test_df[test_df["is_unseen_seller_split"]].copy()
        elif cohort_choice == "Known Sellers Only":
            sub = test_df[~test_df["is_unseen_seller_split"]].copy()
        else:
            sub = test_df.copy()

        sub = sub.reset_index(drop=True)
        score_map = {
            "DeliverIQ Hybrid Risk Score": sub["risk_score"].to_numpy(),
            "Calibrated Late Probability P(late)": sub["p_late_cal"].to_numpy(),
            "Expected Excess Delay (Pred - Promised)": (sub["pred_days"] - sub["promised_days"]).to_numpy(),
            "Causal Seller Hist Late Rate": sub["seller_hist_late_rate"].fillna(0.0).to_numpy(),
            "Tightest Promised Window": -sub["promised_days"].to_numpy(),
            "Highest Freight Value": sub["total_freight"].fillna(0.0).to_numpy(),
        }
        active_scores = score_map[strat_choice]
        y_sub = sub["is_late"].to_numpy(dtype=int)
        metrics_k = top_k_metrics(y_sub, active_scores, budget_frac=budget_frac)

        k_col1, k_col2, k_col3, k_col4, k_col5 = st.columns(5)
        slots_10k = int(round(budget_frac * DAILY_ORDERS_ASSUMED))
        k_col1.metric("Slice Orders", f"{len(sub):,}", f"Base Late: {metrics_k['base_late_rate']:.2%}")
        k_col2.metric("Investigated Slots", f"{metrics_k['n_investigated']:,}", f"{slots_10k:,} / 10,000 daily")
        k_col3.metric("Precision@Budget", f"{metrics_k['precision_at_k']:.2%}", f"Hits: {metrics_k['hits']} / {metrics_k['n_total_late']}")
        k_col4.metric("Late Capture (Recall)", f"{metrics_k['recall_at_k']:.2%}", f"Oracle Max: {metrics_k['oracle_recall_at_k']:.1%}")
        k_col5.metric("Lift vs Random", f"{metrics_k['lift_at_k']:.2f}x", f"~{metrics_k['expected_hits_per_10k']:.0f} catches / 10k")

        # Budget Sweep Chart
        sweep_rows = []
        for s_name, s_vals in score_map.items():
            for b in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]:
                m = top_k_metrics(y_sub, s_vals, budget_frac=b)
                sweep_rows.append({"Strategy": s_name, "Budget (%)": b * 100, "Recall (%)": m["recall_at_k"] * 100, "Precision (%)": m["precision_at_k"] * 100})
        sweep_local = pd.DataFrame(sweep_rows)

        fig_sweep = px.line(
            sweep_local,
            x="Budget (%)",
            y="Recall (%)",
            color="Strategy",
            markers=True,
            title=f"Late-Order Capture Rate vs Investigation Budget — {cohort_choice}",
        )
        fig_sweep.add_vline(x=budget_pct, line_dash="dash", line_color="crimson", annotation_text=f"Selected: {budget_pct:.1f}%")
        st.plotly_chart(fig_sweep, use_container_width=True)

        # Top-K Queue Table
        tie_rng = np.random.default_rng(42)
        order_idx = np.lexsort((tie_rng.random(len(sub)), -active_scores))
        top_n_show = min(metrics_k["n_investigated"], 200)
        sub["active_score"] = active_scores
        top_queue = sub.iloc[order_idx[:metrics_k["n_investigated"]]].copy()
        top_queue["expected_excess_days"] = top_queue["pred_days"] - top_queue["promised_days"]
        top_queue["actual_outcome"] = np.where(top_queue["is_late"] == 1, "LATE", "On-Time")

        st.subheader(f"Top Prioritized Orders (Showing Top {top_n_show} of {metrics_k['n_investigated']} Flagged)")
        display_cols = [
            "order_id",
            "order_purchase_timestamp",
            "route_state_pair",
            "primary_category",
            "promised_days",
            "pred_days",
            "pred_p10",
            "pred_p90",
            "p_late_cal",
            "risk_score",
            "is_unseen_seller_split",
            "actual_delivery_days",
            "actual_outcome",
        ]
        st.dataframe(
            top_queue[display_cols].head(top_n_show).style.format(
                {
                    "promised_days": "{:.1f}d",
                    "pred_days": "{:.1f}d",
                    "pred_p10": "{:.1f}d",
                    "pred_p90": "{:.1f}d",
                    "p_late_cal": "{:.1%}",
                    "risk_score": "{:.3f}",
                    "actual_delivery_days": "{:.1f}d",
                }
            ),
            use_container_width=True,
            height=340,
        )

    # =========================================================================
    # TAB 2: SINGLE-ORDER PLACEMENT SIMULATOR
    # =========================================================================
    with tab2:
        st.subheader("Simulate Newly Placed Order at Checkout")
        st.write("Adjust order parameters strictly available at `order_purchase_timestamp` to evaluate risk, expected duration, and SHAP drivers.")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            seller_state = st.selectbox("Seller State (Origin)", arts["states"], index=arts["states"].index("SP") if "SP" in arts["states"] else 0)
            customer_state = st.selectbox("Customer State (Destination)", arts["states"], index=arts["states"].index("RJ") if "RJ" in arts["states"] else 0)
            seller_mode = st.radio("Seller History Mode", ["Previously Unseen / Cold-Start Seller", "Active Historical Seller (Low Delay)", "Active Historical Seller (High Delay)"])
            primary_category = st.selectbox("Product Category", arts["categories"], index=arts["categories"].index("health_beauty") if "health_beauty" in arts["categories"] else 0)

        with col_b:
            promised_days = st.slider("Promised Delivery Window (Days)", min_value=3.0, max_value=45.0, value=11.0, step=0.5)
            payment_type = st.selectbox("Primary Payment Method", ["credit_card", "boleto", "voucher", "debit_card"])
            installments = st.slider("Payment Installments", min_value=1, max_value=12, value=2)
            purchase_date = st.date_input("Placement Date", value=pd.Timestamp("2018-08-15").date())
            purchase_hour = st.slider("Placement Hour", min_value=0, max_value=23, value=14)

        with col_c:
            total_price = st.number_input("Order Price (BRL)", min_value=5.0, max_value=5000.0, value=149.90, step=10.0)
            total_freight = st.number_input("Freight Fee (BRL)", min_value=0.0, max_value=500.0, value=22.50, step=2.0)
            weight_g = st.number_input("Total Package Weight (g)", min_value=50, max_value=50000, value=1200, step=100)
            max_dim_cm = st.number_input("Largest Package Dimension (cm)", min_value=5, max_value=200, value=32, step=2)
            n_items = st.number_input("Items in Order", min_value=1, max_value=10, value=1)
            multi_seller = st.checkbox("Multi-Seller Order", value=False)

        # Pick real representative seller IDs for the simulator modes
        if seller_mode == "Previously Unseen / Cold-Start Seller":
            sim_seller = "NEW_UNSEEN_SELLER"
        elif seller_mode == "Active Historical Seller (Low Delay)":
            # Highest-volume low-late seller from causal state
            cand = [(sid, st_.count, st_.sum_late / st_.count) for sid, st_ in predictor.causal_state.seller_cum.items() if st_.count >= 50]
            cand.sort(key=lambda x: (x[2], -x[1]))
            sim_seller = cand[0][0] if cand else "NEW_UNSEEN_SELLER"
        else:
            cand = [(sid, st_.count, st_.sum_late / st_.count) for sid, st_ in predictor.causal_state.seller_cum.items() if st_.count >= 30]
            cand.sort(key=lambda x: (-x[2], -x[1]))
            sim_seller = cand[0][0] if cand else "NEW_UNSEEN_SELLER"

        ts_sim = pd.Timestamp(f"{purchase_date} {purchase_hour:02d}:00:00")
        feat_row = predictor.build_single_order_features(
            purchase_ts=ts_sim,
            promised_days=promised_days,
            customer_state=customer_state,
            seller_state=seller_state,
            primary_category=primary_category,
            primary_payment_type=payment_type,
            total_price=total_price,
            total_freight=total_freight,
            total_weight_g=weight_g,
            max_dim_cm=max_dim_cm,
            n_items=n_items,
            n_distinct_sellers=2 if multi_seller else 1,
            max_installments=installments,
            seller_id=sim_seller,
        )
        pred_out = predictor.predict_from_features(feat_row).iloc[0]

        # Compare against 5% operational threshold on held-out test
        top5_cutoff = float(np.quantile(test_df["risk_score"], 1.0 - DEFAULT_INVESTIGATION_BUDGET_FRAC))
        top15_cutoff = float(np.quantile(test_df["risk_score"], 0.85))
        r_score = float(pred_out["risk_score"])
        if r_score >= top5_cutoff:
            tier = "🔴 CRITICAL (Top 5% — Flag for Investigation)"
        elif r_score >= top15_cutoff:
            tier = "🟠 ELEVATED (Top 15% Watchlist)"
        else:
            tier = "🟢 LOW RISK (Standard Fulfillment)"

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Priority Tier", tier.split("(")[0].strip(), f"Risk Score: {r_score:.3f}")
        m2.metric("Calibrated Late Risk", f"{pred_out['p_late']:.1%}", f"Test Avg: {test_df['is_late'].mean():.1%}")
        m3.metric(
            "Expected Duration",
            f"{pred_out['pred_days']:.1f} days",
            f"Promised: {promised_days:.1f}d (gap {promised_days - pred_out['pred_days']:+.1f}d)",
        )
        m4.metric("80% Delivery Window", f"{pred_out['pred_p10']:.1f}d – {pred_out['pred_p90']:.1f}d", f"Route Dist: {feat_row.iloc[0]['haversine_km']:.0f} km")
        st.caption(f"Operational Decision: **{tier}** (Test 5% slot cutoff = `{top5_cutoff:.3f}`)")

        drivers = predictor.explain_single_order(feat_row, top_n=10)
        if drivers:
            drv_df = pd.DataFrame(drivers)
            drv_df["label"] = drv_df.apply(lambda r: f"{r['feature']} = {r['value']}", axis=1)
            drv_df["direction"] = np.where(drv_df["shap_impact"] >= 0, "Increases Late Risk", "Reduces Late Risk")
            fig_drv = px.bar(
                drv_df.iloc[::-1],
                x="shap_impact",
                y="label",
                color="direction",
                orientation="h",
                color_discrete_map={"Increases Late Risk": "#d62728", "Reduces Late Risk": "#2b5c8f"},
                title="Local SHAP Risk Explanation for This Order",
                labels={"shap_impact": "SHAP Log-Odds Contribution", "label": ""},
            )
            st.plotly_chart(fig_drv, use_container_width=True)

    # =========================================================================
    # TAB 3: MODEL PERFORMANCE & UNSEEN SELLERS
    # =========================================================================
    with tab3:
        st.subheader("Held-Out Test Benchmark (`2018-06-01` → `2018-08-29`, n = 18,603)")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Classification Models (`is_late`)**")
            st.dataframe(
                arts["clf_table"][["model", "pr_auc", "roc_auc", "precision_at_5pct", "recall_at_5pct", "lift_at_5pct", "brier_score"]].style.format(
                    {
                        "pr_auc": "{:.4f}",
                        "roc_auc": "{:.4f}",
                        "precision_at_5pct": "{:.2%}",
                        "recall_at_5pct": "{:.2%}",
                        "lift_at_5pct": "{:.2f}x",
                        "brier_score": "{:.4f}",
                    }
                ),
                use_container_width=True,
            )
        with c_right:
            st.markdown("**Duration Regression Models (`actual_delivery_days`)**")
            st.dataframe(
                arts["reg_table"][["model", "mae", "rmse", "mdae", "r2", "within_3d", "within_5d"]].style.format(
                    {
                        "mae": "{:.2f}d",
                        "rmse": "{:.2f}d",
                        "mdae": "{:.2f}d",
                        "r2": "{:.3f}",
                        "within_3d": "{:.1%}",
                        "within_5d": "{:.1%}",
                    }
                ),
                use_container_width=True,
            )

        st.subheader("Generalization to Chronologically Unseen & Cold-Start Sellers")
        st.dataframe(
            arts["cohorts"].style.format(
                {
                    "late_rate": "{:.2%}",
                    "pr_auc": "{:.4f}",
                    "roc_auc": "{:.4f}",
                    "brier": "{:.4f}",
                    "p_at_5pct": "{:.2%}",
                    "recall_at_5pct": "{:.2%}",
                    "lift_at_5pct": "{:.2f}x",
                    "mae": "{:.2f}d",
                    "rmse": "{:.2f}d",
                    "within_3d": "{:.1%}",
                }
            ),
            use_container_width=True,
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_sc = px.bar(
                arts["shap_clf"].head(12).iloc[::-1],
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title=f"Global Delay Drivers ({predictor.best_clf_name})",
            )
            st.plotly_chart(fig_sc, use_container_width=True)
        with col_s2:
            fig_sr = px.bar(
                arts["shap_reg"].head(12).iloc[::-1],
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title=f"Global Duration Drivers ({predictor.best_reg_name})",
                color_discrete_sequence=["#2ca02c"],
            )
            st.plotly_chart(fig_sr, use_container_width=True)

        st.warning(
            "Operational Caveat: Model scores identify orders with high observational risk of late arrival; "
            "flagging an order for investigation does not by itself establish that an intervention prevents delays."
        )


if __name__ == "__main__":
    main()
