"""Comprehensive strictly held-out test evaluation, operational prioritization, SHAP, and error analysis."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import (
    BUDGET_SWEEP_FRACTIONS,
    DATA_PROCESSED_DIR,
    DEFAULT_INVESTIGATION_BUDGET_FRAC,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from deliveriq.evaluation import (
    evaluate_budget_sweep,
    evaluate_classifier,
    evaluate_daily_batch_simulation,
    evaluate_regressor,
    top_k_metrics,
)
from deliveriq.features import ALL_MODEL_FEATURES
from deliveriq.modeling import (
    compute_hybrid_risk_score,
    compute_linear_shap_grouped,
    prepare_catboost_df,
    prepare_native_cat_df,
)

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
warnings.filterwarnings("ignore", category=UserWarning)


def _predict_clf(
    name: str,
    model: Any,
    df: pd.DataFrame,
    X_lin: Any,
    X_tree: np.ndarray,
    X_native: pd.DataFrame,
    X_cb: pd.DataFrame,
) -> np.ndarray:
    if name == "Baseline_DomainRule":
        return model.predict_proba(df[["promised_vs_route_hist_gap", "seller_hist_late_rate"]].fillna(0.0))[:, 1]
    if name in ("Baseline_Prior", "LogisticRegression"):
        return model.predict_proba(X_lin)[:, 1]
    if name in ("RandomForest", "HistGradientBoosting"):
        return model.predict_proba(X_tree)[:, 1]
    if name in ("LightGBM", "LightGBM_Balanced", "XGBoost"):
        return model.predict_proba(X_native)[:, 1]
    if name == "CatBoost":
        return model.predict_proba(X_cb)[:, 1]
    raise ValueError(f"Unknown classifier: {name}")


def _predict_reg(
    name: str,
    model: Any,
    df: pd.DataFrame,
    X_lin: Any,
    X_tree: np.ndarray,
    X_native: pd.DataFrame,
    X_cb: pd.DataFrame,
) -> np.ndarray:
    if name == "Baseline_PromisedDays":
        pred = df["promised_days"].to_numpy(dtype=float)
    elif name == "Baseline_CausalRouteHist":
        pred = df["route_hist_mean_days"].to_numpy(dtype=float)
    elif name == "Baseline_Median":
        pred = model.predict(X_lin)
    elif name == "Ridge_LogTarget":
        pred = np.expm1(model.predict(X_lin))
    elif name in ("RandomForest_Reg", "HistGradientBoosting_Reg"):
        pred = model.predict(X_tree)
    elif name in ("LightGBM_Reg", "XGBoost_Reg", "LightGBM_P10", "LightGBM_P90"):
        pred = model.predict(X_native)
    elif name == "CatBoost_Reg":
        pred = model.predict(X_cb)
    else:
        raise ValueError(f"Unknown regressor: {name}")
    return np.clip(np.asarray(pred, dtype=float), 0.5, None)


def _compute_shap_matrix(
    name: str,
    model: Any,
    lin_prep: Any,
    X_lin: Any,
    lin_bg_mean: np.ndarray,
    X_tree: np.ndarray,
    tree_feature_names: list[str],
    X_native: pd.DataFrame,
    X_cb: pd.DataFrame,
    idx: np.ndarray,
) -> Tuple[np.ndarray, list[str]]:
    if "Logistic" in name or "Ridge" in name:
        return compute_linear_shap_grouped(model, lin_prep, X_lin[idx], bg_mean=lin_bg_mean)
    if "CatBoost" in name:
        X_sub = X_cb.iloc[idx]
        cols = list(X_sub.columns)
    elif "LightGBM" in name or "XGBoost" in name:
        X_sub = X_native.iloc[idx]
        cols = list(X_sub.columns)
    else:
        X_sub = X_tree[idx]
        cols = tree_feature_names

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sub)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, cols


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PROCESSED_DIR / "deliveriq_features.parquet")
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    y_te_clf = test_df["is_late"].to_numpy(dtype=int)
    y_te_clf_ts = test_df["is_late_ts"].to_numpy(dtype=int)
    y_te_reg = test_df["actual_delivery_days"].to_numpy(dtype=float)

    with open(MODELS_DIR / "model_selection.json") as f:
        sel = json.load(f)

    vocab = joblib.load(MODELS_DIR / "category_vocab.joblib")
    lin_prep = joblib.load(MODELS_DIR / "linear_preprocessor.joblib")
    tree_prep = joblib.load(MODELS_DIR / "tree_preprocessor.joblib")
    best_platt = joblib.load(MODELS_DIR / "best_clf_platt_calibrator.joblib")
    bal_platt = joblib.load(MODELS_DIR / "lgb_bal_platt_calibrator.joblib")

    X_te_lin = lin_prep.transform(test_df[ALL_MODEL_FEATURES])
    X_te_tree = tree_prep.transform(test_df[ALL_MODEL_FEATURES])
    tree_feat_names = list(tree_prep.get_feature_names_out())
    X_te_native = prepare_native_cat_df(test_df, vocab)
    X_te_cb = prepare_catboost_df(test_df)

    # =========================================================================
    # 1. HELD-OUT TEST CLASSIFICATION & REGRESSION EVALUATION
    # =========================================================================
    clf_names = [
        "Baseline_Prior",
        "Baseline_DomainRule",
        "LogisticRegression",
        "RandomForest",
        "HistGradientBoosting",
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ]
    clf_rows = []
    test_clf_probs: Dict[str, np.ndarray] = {}
    for name in clf_names:
        model = joblib.load(MODELS_DIR / f"clf_{name}.joblib")
        p = _predict_clf(name, model, test_df, X_te_lin, X_te_tree, X_te_native, X_te_cb)
        thr = float(sel["clf_thresholds"][name])
        m = evaluate_classifier(y_te_clf, p, threshold=thr, budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC)
        m["model"] = name
        # Also sensitivity check under timestamp boundary is_late_ts
        m["pr_auc_ts_target"] = evaluate_classifier(y_te_clf_ts, p)["pr_auc"]
        m["p_at_5pct_ts_target"] = evaluate_classifier(y_te_clf_ts, p)["precision_at_5pct"]
        clf_rows.append(m)
        test_clf_probs[name] = p

    test_clf_df = pd.DataFrame(clf_rows).sort_values("pr_auc", ascending=False)
    test_clf_df.to_csv(REPORTS_DIR / "test_classification_results.csv", index=False)

    # Imbalance & calibration evaluation on held-out test
    lgb_bal_model = joblib.load(MODELS_DIR / "clf_LightGBM_Balanced.joblib")
    p_lgb_unw_te = test_clf_probs["LightGBM"]
    p_lgb_bal_te = _predict_clf("LightGBM_Balanced", lgb_bal_model, test_df, X_te_lin, X_te_tree, X_te_native, X_te_cb)
    p_lgb_bal_cal_te = bal_platt.predict(p_lgb_bal_te)

    # Also test Platt on raw LightGBM specifically if best_classifier != LightGBM
    from deliveriq.modeling import PlattCalibrator
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    lgb_raw_model = joblib.load(MODELS_DIR / "clf_LightGBM.joblib")
    lgb_unw_platt = PlattCalibrator.fit(
        lgb_raw_model.predict_proba(prepare_native_cat_df(val_df, vocab))[:, 1],
        val_df["is_late"].to_numpy(dtype=int),
    )
    p_lgb_only_cal_te = lgb_unw_platt.predict(p_lgb_unw_te)

    cal_rows = []
    for label, probs in [
        ("LightGBM_Unweighted", p_lgb_unw_te),
        ("LightGBM_Balanced (scale_pos_weight)", p_lgb_bal_te),
        ("LightGBM_Unweighted + Platt", p_lgb_only_cal_te),
        ("LightGBM_Balanced + Platt", p_lgb_bal_cal_te),
    ]:
        m = evaluate_classifier(y_te_clf, probs, threshold=0.5, budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC)
        m["variant"] = label
        cal_rows.append(m)
    pd.DataFrame(cal_rows).to_csv(REPORTS_DIR / "test_imbalance_ablation.csv", index=False)

    # Regression models on held-out test
    reg_names = [
        "Baseline_Median",
        "Baseline_PromisedDays",
        "Baseline_CausalRouteHist",
        "Ridge_LogTarget",
        "RandomForest_Reg",
        "HistGradientBoosting_Reg",
        "LightGBM_Reg",
        "XGBoost_Reg",
        "CatBoost_Reg",
    ]
    reg_rows = []
    test_reg_preds: Dict[str, np.ndarray] = {}
    for name in reg_names:
        model_path = MODELS_DIR / f"reg_{name}.joblib"
        model = joblib.load(model_path) if model_path.exists() else None
        pred = _predict_reg(name, model, test_df, X_te_lin, X_te_tree, X_te_native, X_te_cb)
        m = evaluate_regressor(y_te_reg, pred)
        m["model"] = name
        reg_rows.append(m)
        test_reg_preds[name] = pred

    test_reg_df = pd.DataFrame(reg_rows).sort_values("mae", ascending=True)
    test_reg_df.to_csv(REPORTS_DIR / "test_regression_results.csv", index=False)

    # Quantile predictions on test
    lgb_p10 = joblib.load(MODELS_DIR / "reg_LightGBM_P10.joblib")
    lgb_p90 = joblib.load(MODELS_DIR / "reg_LightGBM_P90.joblib")
    p10_te = _predict_reg("LightGBM_P10", lgb_p10, test_df, X_te_lin, X_te_tree, X_te_native, X_te_cb)
    p90_te = _predict_reg("LightGBM_P90", lgb_p90, test_df, X_te_lin, X_te_tree, X_te_native, X_te_cb)
    interval_cov = float(((y_te_reg >= p10_te) & (y_te_reg <= p90_te)).mean())

    best_clf_name = sel["best_classifier"]
    best_reg_name = sel["best_regressor"]
    best_w = float(sel["best_hybrid_weight_reg"])
    best_clf_raw_te = test_clf_probs[best_clf_name]
    best_clf_cal_te = best_platt.predict(best_clf_raw_te)
    best_reg_te = test_reg_preds[best_reg_name]
    promised_te = test_df["promised_days"].to_numpy(dtype=float)

    # =========================================================================
    # 2. OPERATIONAL PRIORITIZATION (10,000 / 500 = 5% BUDGET & SWEEP)
    # =========================================================================
    rng = np.random.default_rng(RANDOM_STATE)
    hybrid_te = compute_hybrid_risk_score(best_clf_cal_te, best_reg_te, promised_te, weight_reg=best_w)
    # Also test a fixed balanced 0.25 blend as a reference
    hybrid25_te = compute_hybrid_risk_score(best_clf_cal_te, best_reg_te, promised_te, weight_reg=0.25)

    strategies: Dict[str, np.ndarray] = {
        "Random Selection": rng.random(len(test_df)),
        "Highest Freight Value": test_df["total_freight"].fillna(0.0).to_numpy(dtype=float),
        "Tightest Promised SLA": -promised_te,
        "Causal Seller Hist Late Rate": test_df["seller_hist_late_rate"].to_numpy(dtype=float),
        "Baseline Domain Rule": test_clf_probs["Baseline_DomainRule"],
        "Regression Expected Margin (Pred - Promised)": best_reg_te - promised_te,
        "Quantile P90 Margin (P90 - Promised)": p90_te - promised_te,
        f"Best Classifier ({best_clf_name})": best_clf_cal_te,
        f"Hybrid Risk Score (w={best_w:.2f})": hybrid_te,
        "Hybrid Risk Score (w=0.25)": hybrid25_te,
    }

    sweep_df = evaluate_budget_sweep(y_te_clf, strategies, budgets=BUDGET_SWEEP_FRACTIONS)
    sweep_df.to_csv(REPORTS_DIR / "test_budget_sweep.csv", index=False)

    # Daily 5% slot simulation
    daily_df = evaluate_daily_batch_simulation(
        test_df["order_purchase_timestamp"],
        y_te_clf,
        strategies,
        budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC,
    )
    daily_df.to_csv(REPORTS_DIR / "test_daily_slot_simulation.csv", index=False)

    # =========================================================================
    # 3. CHRONOLOGICAL DRIFT & UNSEEN SELLER GENERALIZATION
    # =========================================================================
    test_eval = test_df[
        [
            "order_id",
            "order_purchase_timestamp",
            "primary_seller_id",
            "primary_seller_state",
            "customer_state",
            "route_state_pair",
            "primary_category",
            "promised_days",
            "actual_delivery_days",
            "days_past_promised_date",
            "haversine_km",
            "uses_boleto",
            "total_price",
            "total_freight",
            "is_late",
            "is_late_ts",
            "is_unseen_seller_split",
            "seller_prior_orders",
            "seller_resolved_count",
        ]
    ].copy()
    test_eval["ym"] = pd.to_datetime(test_eval["order_purchase_timestamp"]).dt.to_period("M").astype(str)
    test_eval["p_late_cal"] = best_clf_cal_te
    test_eval["pred_days"] = best_reg_te
    test_eval["pred_p10"] = p10_te
    test_eval["pred_p90"] = p90_te
    test_eval["risk_score"] = hybrid_te
    test_eval.to_parquet(REPORTS_DIR / "test_predictions.parquet", index=False)

    # Monthly breakdown
    monthly_rows = []
    for ym, grp in test_eval.groupby("ym", sort=True):
        m_c = evaluate_classifier(grp["is_late"].to_numpy(), grp["p_late_cal"].to_numpy())
        m_r = evaluate_regressor(grp["actual_delivery_days"].to_numpy(), grp["pred_days"].to_numpy())
        monthly_rows.append({"month": ym, **{f"clf_{k}": v for k, v in m_c.items()}, **{f"reg_{k}": v for k, v in m_r.items()}})
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(REPORTS_DIR / "test_monthly_drift.csv", index=False)

    # Seen vs Previously Unseen Sellers (plus Cold-start order history cohorts)
    cohort_rows = []
    cohorts = {
        "All Test Orders": np.ones(len(test_eval), dtype=bool),
        "Known Sellers (Seen pre-Test)": ~test_eval["is_unseen_seller_split"].to_numpy(),
        "Previously Unseen Sellers (New in Test)": test_eval["is_unseen_seller_split"].to_numpy(),
        "Order-Level Cold Start (0 prior orders)": (test_eval["seller_prior_orders"] == 0).to_numpy(),
        "Low-History Sellers (1-10 prior orders)": ((test_eval["seller_prior_orders"] >= 1) & (test_eval["seller_prior_orders"] <= 10)).to_numpy(),
        "Established Sellers (>10 prior orders)": (test_eval["seller_prior_orders"] > 10).to_numpy(),
    }
    for cname, mask in cohorts.items():
        sub = test_eval[mask]
        m_c = evaluate_classifier(sub["is_late"].to_numpy(), sub["p_late_cal"].to_numpy())
        m_r = evaluate_regressor(sub["actual_delivery_days"].to_numpy(), sub["pred_days"].to_numpy())
        tk_hyb = top_k_metrics(sub["is_late"].to_numpy(), sub["risk_score"].to_numpy(), DEFAULT_INVESTIGATION_BUDGET_FRAC)
        cohort_rows.append(
            {
                "cohort": cname,
                "n": int(len(sub)),
                "late_rate": m_c["pos_rate"],
                "pr_auc": m_c["pr_auc"],
                "roc_auc": m_c["roc_auc"],
                "brier": m_c["brier_score"],
                "p_at_5pct": tk_hyb["precision_at_k"],
                "recall_at_5pct": tk_hyb["recall_at_k"],
                "lift_at_5pct": tk_hyb["lift_at_k"],
                "mae": m_r["mae"],
                "rmse": m_r["rmse"],
                "within_3d": m_r["within_3d"],
            }
        )
    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(REPORTS_DIR / "test_unseen_seller_cohorts.csv", index=False)

    # =========================================================================
    # 4. SHAP INTERPRETABILITY (GLOBAL + UNSEEN SELLERS)
    # =========================================================================
    best_clf_model = joblib.load(MODELS_DIR / f"clf_{best_clf_name}.joblib")
    best_reg_model = joblib.load(MODELS_DIR / f"reg_{best_reg_name}.joblib")

    sample_n = min(2000, len(test_df))
    sample_idx = rng.choice(len(test_df), size=sample_n, replace=False)
    train_df = df[df["split"] == "train"]
    lin_bg_mean = np.asarray(lin_prep.transform(train_df[ALL_MODEL_FEATURES]).mean(axis=0)).ravel()

    sv_clf, sv_clf_cols = _compute_shap_matrix(
        best_clf_name, best_clf_model, lin_prep, X_te_lin, lin_bg_mean, X_te_tree, tree_feat_names, X_te_native, X_te_cb, sample_idx
    )
    sv_reg, sv_reg_cols = _compute_shap_matrix(
        best_reg_name, best_reg_model, lin_prep, X_te_lin, lin_bg_mean, X_te_tree, tree_feat_names, X_te_native, X_te_cb, sample_idx
    )

    clf_shap_df = pd.DataFrame({"feature": sv_clf_cols, "mean_abs_shap": np.abs(sv_clf).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    reg_shap_df = pd.DataFrame({"feature": sv_reg_cols, "mean_abs_shap": np.abs(sv_reg).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    clf_shap_df.to_csv(REPORTS_DIR / "shap_importance_classifier.csv", index=False)
    reg_shap_df.to_csv(REPORTS_DIR / "shap_importance_regressor.csv", index=False)

    # Also compute TreeSHAP on top GBDT classifier (LightGBM) for linear vs non-linear comparison
    lgb_clf_model = joblib.load(MODELS_DIR / "clf_LightGBM.joblib")
    sv_lgb, sv_lgb_cols = _compute_shap_matrix(
        "LightGBM", lgb_clf_model, lin_prep, X_te_lin, lin_bg_mean, X_te_tree, tree_feat_names, X_te_native, X_te_cb, sample_idx
    )
    pd.DataFrame({"feature": sv_lgb_cols, "mean_abs_shap": np.abs(sv_lgb).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False
    ).to_csv(REPORTS_DIR / "shap_importance_lgbm_classifier.csv", index=False)

    # Unseen seller SHAP subset
    unseen_idx = np.where(test_df["is_unseen_seller_split"].to_numpy())[0]
    unseen_sample_idx = unseen_idx if len(unseen_idx) <= 1000 else rng.choice(unseen_idx, size=1000, replace=False)
    sv_unseen, sv_u_cols = _compute_shap_matrix(
        best_clf_name, best_clf_model, lin_prep, X_te_lin, lin_bg_mean, X_te_tree, tree_feat_names, X_te_native, X_te_cb, unseen_sample_idx
    )
    unseen_shap_df = pd.DataFrame({"feature": sv_u_cols, "mean_abs_shap": np.abs(sv_unseen).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    unseen_shap_df.to_csv(REPORTS_DIR / "shap_importance_unseen_sellers.csv", index=False)

    # =========================================================================
    # 5. ERROR ANALYSIS (FP / FN / TAIL RESIDUALS)
    # =========================================================================
    # Analyze Top 5% prioritized orders (investigated) vs Non-investigated late orders (FN in operational triage)
    k5 = max(1, int(np.round(DEFAULT_INVESTIGATION_BUDGET_FRAC * len(test_eval))))
    tie_rng = np.random.default_rng(RANDOM_STATE)
    order_idx = np.lexsort((tie_rng.random(len(test_eval)), -test_eval["risk_score"].to_numpy()))
    investigated_mask = np.zeros(len(test_eval), dtype=bool)
    investigated_mask[order_idx[:k5]] = True
    y_true_arr = test_eval["is_late"].to_numpy(dtype=int)

    outcomes = np.where(
        investigated_mask & (y_true_arr == 1),
        "TP (Flagged & Late)",
        np.where(
            investigated_mask & (y_true_arr == 0),
            "FP (Flagged & On-Time)",
            np.where(
                (~investigated_mask) & (y_true_arr == 1),
                "FN (Missed Late)",
                "TN (Not Flagged & On-Time)",
            ),
        ),
    )
    test_eval["triage_outcome"] = outcomes
    error_summary = (
        test_eval.groupby("triage_outcome")
        .agg(
            count=("order_id", "count"),
            med_promised_days=("promised_days", "median"),
            med_actual_days=("actual_delivery_days", "median"),
            med_days_past_promised=("days_past_promised_date", "median"),
            med_haversine_km=("haversine_km", "median"),
            boleto_frac=("uses_boleto", "mean"),
            unseen_seller_frac=("is_unseen_seller_split", "mean"),
            med_price=("total_price", "median"),
        )
        .reset_index()
    )
    error_summary.to_csv(REPORTS_DIR / "test_error_analysis.csv", index=False)

    # =========================================================================
    # 6. GENERATE EVALUATION FIGURES
    # =========================================================================
    # --- Fig 5: Model Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    c_plot = test_clf_df.sort_values("pr_auc", ascending=True)
    colors_c = ["#2b5c8f" if m == best_clf_name else "#7fa8cf" if "Baseline" not in m else "#b0b0b0" for m in c_plot["model"]]
    axes[0].barh(c_plot["model"], c_plot["pr_auc"], color=colors_c)
    for i, (_, row) in enumerate(c_plot.iterrows()):
        axes[0].text(row["pr_auc"] + 0.004, i, f"AP={row['pr_auc']:.3f} | P@5%={row['precision_at_5pct']:.1%}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, c_plot["pr_auc"].max() * 1.42)
    axes[0].set_xlabel("Held-Out Test PR-AUC (Average Precision)")
    axes[0].set_title("Classification Models on Held-Out Test (Late Rate = 3.61%)")

    r_plot = test_reg_df.sort_values("mae", ascending=False)
    colors_r = ["#2b5c8f" if m == best_reg_name else "#7fa8cf" if "Baseline" not in m else "#b0b0b0" for m in r_plot["model"]]
    axes[1].barh(r_plot["model"], r_plot["mae"], color=colors_r)
    for i, (_, row) in enumerate(r_plot.iterrows()):
        axes[1].text(row["mae"] + 0.15, i, f"MAE={row['mae']:.2f}d | MdAE={row['mdae']:.2f}d", va="center", fontsize=8.5)
    axes[1].set_xlim(0, r_plot["mae"].max() * 1.38)
    axes[1].set_xlabel("Held-Out Test MAE (Days, Lower is Better)")
    axes[1].set_title("Delivery Duration Regression Models on Held-Out Test")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_model_comparison.png")
    plt.close(fig)

    # --- Fig 6: Operational Prioritization Budget Sweep ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    plot_strats = [
        f"Hybrid Risk Score (w={best_w:.2f})",
        f"Best Classifier ({best_clf_name})",
        "Regression Expected Margin (Pred - Promised)",
        "Causal Seller Hist Late Rate",
        "Tightest Promised SLA",
        "Highest Freight Value",
        "Random Selection",
    ]
    for st in plot_strats:
        sub = sweep_df[sweep_df["strategy"] == st].sort_values("budget_frac")
        lw = 2.6 if ("Hybrid" in st or "Classifier" in st) else 1.5
        ls = "-" if ("Hybrid" in st or "Classifier" in st or "Random" in st) else "--"
        axes[0].plot(sub["budget_frac"] * 100, sub["recall_at_k"] * 100, marker="o", linewidth=lw, linestyle=ls, label=st)
        axes[1].plot(sub["budget_frac"] * 100, sub["lift_at_k"], marker="o", linewidth=lw, linestyle=ls, label=st)

    # Add Oracle recall curve
    oracle_sub = sweep_df[sweep_df["strategy"] == plot_strats[0]].sort_values("budget_frac")
    axes[0].plot(oracle_sub["budget_frac"] * 100, oracle_sub["oracle_recall_at_k"] * 100, color="black", linestyle=":", linewidth=1.8, label="Oracle Ceiling")
    for ax in axes:
        ax.axvline(5.0, color="#d62728", linestyle="--", alpha=0.6, label="5% Budget (500 / 10,000)" if ax is axes[1] else None)
    axes[0].set_xlabel("Investigation Budget (% of Orders)")
    axes[0].set_ylabel("Recall / Capture Rate of Late Orders (%)")
    axes[0].set_title("Cumulative Late-Delivery Capture Across Investigation Budgets")
    axes[0].legend(fontsize=7.8, loc="lower right")

    axes[1].set_xlabel("Investigation Budget (% of Orders)")
    axes[1].set_ylabel("Lift Over Random Selection (x)")
    axes[1].set_title("Prioritization Lift Across Investigation Budgets (Test)")
    axes[1].legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_operational_prioritization_budget.png")
    plt.close(fig)

    # --- Fig 7: Calibration & Unseen Sellers / Monthly Drift ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    from sklearn.calibration import calibration_curve
    for lbl, probs, col in [
        ("LightGBM Unweighted", p_lgb_unw_te, "#1f77b4"),
        ("LightGBM Balanced (scale_pos_weight)", p_lgb_bal_te, "#ff7f0e"),
        (f"Selected ({best_clf_name}) + Platt Calibrated", best_clf_cal_te, "#2ca02c"),
    ]:
        prob_true, prob_pred = calibration_curve(y_te_clf, np.clip(probs, 0, 1), n_bins=10, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", linewidth=2, color=col, label=lbl)
    axes[0].plot([0, 0.6], [0, 0.6], "k--", alpha=0.5, label="Perfect Calibration")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Late Fraction")
    axes[0].set_title("Calibration Reliability on Held-Out Test")
    axes[0].legend(fontsize=8.5)

    # Cohort bar comparison: Known vs Unseen Sellers vs Cold Start
    c_sub = cohort_df[cohort_df["cohort"].isin([
        "All Test Orders",
        "Known Sellers (Seen pre-Test)",
        "Previously Unseen Sellers (New in Test)",
        "Order-Level Cold Start (0 prior orders)",
    ])]
    x = np.arange(len(c_sub))
    w_bar = 0.34
    axes[1].bar(x - w_bar / 2, c_sub["pr_auc"], width=w_bar, color="#2b5c8f", label="PR-AUC")
    axes[1].bar(x + w_bar / 2, c_sub["precision_at_5pct"] if "precision_at_5pct" in c_sub else c_sub["p_at_5pct"], width=w_bar, color="#e6550d", label="Precision@5%")
    short_names = {
        "All Test Orders": "All Test",
        "Known Sellers (Seen pre-Test)": "Known Sellers",
        "Previously Unseen Sellers (New in Test)": "Unseen Sellers",
        "Order-Level Cold Start (0 prior orders)": "0 Prior Orders",
    }
    x_labels = [f"{short_names[r['cohort']]}\n(n={int(r['n']):,})" for _, r in c_sub.iterrows()]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels, fontsize=8.5)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Generalization to Chronologically Unseen Sellers")
    axes[1].legend()
    for idx_b, (_, r_b) in enumerate(c_sub.iterrows()):
        axes[1].text(idx_b - w_bar / 2, r_b["pr_auc"] + 0.008, f"{r_b['pr_auc']:.3f}", ha="center", fontsize=8)
        axes[1].text(idx_b + w_bar / 2, r_b["p_at_5pct"] + 0.008, f"{r_b['p_at_5pct']:.1%}", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(c_sub["pr_auc"].max(), c_sub["p_at_5pct"].max()) * 1.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_calibration_and_unseen_sellers.png")
    plt.close(fig)

    # --- Fig 8: SHAP Feature Importance ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    top_c = clf_shap_df.head(15).iloc[::-1]
    axes[0].barh(top_c["feature"], top_c["mean_abs_shap"], color="#2b5c8f")
    axes[0].set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    axes[0].set_title(f"Top 15 Late-Delivery Drivers ({best_clf_name})")

    top_r = reg_shap_df.head(15).iloc[::-1]
    axes[1].barh(top_r["feature"], top_r["mean_abs_shap"], color="#2ca02c")
    reg_unit = "Log-Days Impact" if "LogTarget" in best_reg_name else "Days Impact"
    axes[1].set_xlabel(f"Mean |SHAP Value| ({reg_unit})")
    axes[1].set_title(f"Top 15 Delivery-Duration Drivers ({best_reg_name})")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_shap_feature_importance.png")
    plt.close(fig)

    # --- Fig 9: Error Analysis ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    order_cats = [
        "TP (Flagged & Late)",
        "FP (Flagged & On-Time)",
        "FN (Missed Late)",
        "TN (Not Flagged & On-Time)",
    ]
    sub_err = test_eval.copy()
    sub_err["days_past_clipped"] = sub_err["days_past_promised_date"].clip(-25, 25)
    sns.boxplot(
        data=sub_err,
        x="triage_outcome",
        y="days_past_clipped",
        order=order_cats,
        hue="triage_outcome",
        legend=False,
        palette=["#2ca02c", "#ff7f0e", "#d62728", "#7fa8cf"],
        ax=axes[0],
    )
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_xticklabels(["TP\n(Flagged Late)", "FP\n(Flagged On-Time)", "FN\n(Missed Late)", "TN\n(Unflagged On-Time)"], fontsize=8.5)
    axes[0].set_ylabel("Days Past Promised Date (Clipped [-25, 25])")
    axes[0].set_xlabel("")
    axes[0].set_title("Operational Triage Error Profile (Top 5% Flagged)")

    # Regression predicted vs actual by quantile bin
    test_eval["pred_bin"] = pd.qcut(test_eval["pred_days"], q=10, duplicates="drop")
    reg_cal = test_eval.groupby("pred_bin", observed=False).agg(
        pred_med=("pred_days", "median"),
        actual_med=("actual_delivery_days", "median"),
        actual_p90=("actual_delivery_days", lambda s: np.quantile(s, 0.90)),
        p90_pred_med=("pred_p90", "median"),
    )
    axes[1].plot(reg_cal["pred_med"], reg_cal["actual_med"], marker="o", linewidth=2.2, color="#2b5c8f", label="Observed Median vs Predicted Median")
    axes[1].plot(reg_cal["pred_med"], reg_cal["actual_p90"], marker="s", linestyle="--", color="#d62728", label="Observed 90th Pct")
    axes[1].plot(reg_cal["pred_med"], reg_cal["p90_pred_med"], marker="^", linestyle=":", color="#ff7f0e", label="Predicted P90 Model")
    mx = max(reg_cal["pred_med"].max(), reg_cal["actual_med"].max()) * 1.1
    axes[1].plot([0, mx], [0, mx], "k--", alpha=0.4, label="Ideal y = x")
    axes[1].set_xlabel("Predicted Delivery Duration (Days, Decile Medians)")
    axes[1].set_ylabel("Observed Delivery Duration (Days)")
    axes[1].set_title("Regression Calibration & Tail Uncertainty on Held-Out Test")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_error_analysis.png")
    plt.close(fig)

    # Save concise JSON summary
    summary = {
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "best_hybrid_weight_reg": best_w,
        "test_p10_p90_coverage": interval_cov,
        "test_classification_top3": test_clf_df.head(3).to_dict(orient="records"),
        "test_regression_top3": test_reg_df.head(3).to_dict(orient="records"),
        "test_top5pct_budget": sweep_df[sweep_df["budget_frac"] == DEFAULT_INVESTIGATION_BUDGET_FRAC]
        .sort_values("precision_at_k", ascending=False)
        .to_dict(orient="records"),
        "test_daily_5pct_sim": daily_df.to_dict(orient="records"),
        "unseen_seller_cohorts": cohort_df.to_dict(orient="records"),
        "monthly_drift": monthly_df.to_dict(orient="records"),
        "error_analysis": error_summary.to_dict(orient="records"),
        "top_10_shap_clf": clf_shap_df.head(10).to_dict(orient="records"),
        "top_10_shap_reg": reg_shap_df.head(10).to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "heldout_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Held-out evaluation complete! Results and figures saved to reports/.")


if __name__ == "__main__":
    main()
