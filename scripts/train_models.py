"""Train, tune, and calibrate classical ML classification and regression models on train/val ONLY."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_INVESTIGATION_BUDGET_FRAC,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from deliveriq.evaluation import (
    evaluate_classifier,
    evaluate_regressor,
    find_optimal_f1_threshold,
    top_k_metrics,
)
from deliveriq.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    make_linear_preprocessor,
    make_tree_preprocessor,
)
from deliveriq.modeling import (
    PlattCalibrator,
    compute_hybrid_risk_score,
    cross_fit_platt_oof,
    fit_category_vocab,
    prepare_catboost_df,
    prepare_native_cat_df,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PROCESSED_DIR / "deliveriq_features.parquet")
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    assert len(train_df) > 0 and len(val_df) > 0

    y_tr_clf = train_df["is_late"].to_numpy(dtype=int)
    y_va_clf = val_df["is_late"].to_numpy(dtype=int)
    y_tr_reg = train_df["actual_delivery_days"].to_numpy(dtype=float)
    y_va_reg = val_df["actual_delivery_days"].to_numpy(dtype=float)

    print(f"Train: {len(train_df)} rows (late={y_tr_clf.mean():.3%}) | Val: {len(val_df)} rows (late={y_va_clf.mean():.3%})")

    # Fit shared preprocessors strictly on train_df
    vocab = fit_category_vocab(train_df)
    joblib.dump(vocab, MODELS_DIR / "category_vocab.joblib")

    X_tr_native = prepare_native_cat_df(train_df, vocab)
    X_va_native = prepare_native_cat_df(val_df, vocab)

    X_tr_cb = prepare_catboost_df(train_df)
    X_va_cb = prepare_catboost_df(val_df)

    lin_prep = make_linear_preprocessor()
    X_tr_lin = lin_prep.fit_transform(train_df[ALL_MODEL_FEATURES])
    X_va_lin = lin_prep.transform(val_df[ALL_MODEL_FEATURES])
    joblib.dump(lin_prep, MODELS_DIR / "linear_preprocessor.joblib")

    tree_prep = make_tree_preprocessor()
    X_tr_tree = tree_prep.fit_transform(train_df[ALL_MODEL_FEATURES])
    X_va_tree = tree_prep.transform(val_df[ALL_MODEL_FEATURES])
    joblib.dump(tree_prep, MODELS_DIR / "tree_preprocessor.joblib")

    # =========================================================================
    # PART 1: CLASSIFICATION MODELS (is_late)
    # =========================================================================
    print("\n=== Training Classification Models ===")
    clf_results = []
    val_clf_probs: Dict[str, np.ndarray] = {}
    clf_thresholds: Dict[str, float] = {}

    def record_clf(name: str, model: Any, va_prob: np.ndarray) -> None:
        thr, _ = find_optimal_f1_threshold(y_va_clf, va_prob)
        m = evaluate_classifier(y_va_clf, va_prob, threshold=thr, budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC)
        m["model"] = name
        clf_results.append(m)
        val_clf_probs[name] = va_prob
        clf_thresholds[name] = thr
        if model is not None:
            joblib.dump(model, MODELS_DIR / f"clf_{name}.joblib")
        print(f"  [CLF] {name:24s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | P@5%={m['precision_at_5pct']:.4f} | Lift@5%={m['lift_at_5pct']:.2f}x | Brier={m['brier_score']:.4f}")

    # 1. Baseline Prior
    dummy_clf = DummyClassifier(strategy="prior")
    dummy_clf.fit(X_tr_lin, y_tr_clf)
    record_clf("Baseline_Prior", dummy_clf, dummy_clf.predict_proba(X_va_lin)[:, 1])

    # 2. Baseline Domain Rule (2-feature logistic rule: route gap + seller hist late rate)
    rule_cols = ["promised_vs_route_hist_gap", "seller_hist_late_rate"]
    rule_clf = Pipeline([("lr", LogisticRegression(C=1.0))])
    rule_clf.fit(train_df[rule_cols].fillna(0.0), y_tr_clf)
    record_clf("Baseline_DomainRule", rule_clf, rule_clf.predict_proba(val_df[rule_cols].fillna(0.0))[:, 1])

    # 3. Logistic Regression (tune C & class_weight)
    best_lr, best_lr_auc, best_lr_prob, best_lr_cfg = None, -1.0, None, {}
    for C in [0.03, 0.1, 0.3, 1.0]:
        for cw in [None, "balanced"]:
            lr = LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
            lr.fit(X_tr_lin, y_tr_clf)
            p = lr.predict_proba(X_va_lin)[:, 1]
            ap = evaluate_classifier(y_va_clf, p)["pr_auc"]
            if ap > best_lr_auc:
                best_lr, best_lr_auc, best_lr_prob = lr, ap, p
                best_lr_cfg = {"C": C, "class_weight": cw}
    print("  Best LogisticRegression params:", best_lr_cfg)
    record_clf("LogisticRegression", best_lr, best_lr_prob)

    # 4. Random Forest
    best_rf, best_rf_auc, best_rf_prob, best_rf_cfg = None, -1.0, None, {}
    for md in [12, 18]:
        for msl in [5, 15]:
            for cw in [None, "balanced_subsample"]:
                rf = RandomForestClassifier(
                    n_estimators=220,
                    max_depth=md,
                    min_samples_leaf=msl,
                    max_features="sqrt",
                    class_weight=cw,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )
                rf.fit(X_tr_tree, y_tr_clf)
                p = rf.predict_proba(X_va_tree)[:, 1]
                ap = evaluate_classifier(y_va_clf, p)["pr_auc"]
                if ap > best_rf_auc:
                    best_rf, best_rf_auc, best_rf_prob = rf, ap, p
                    best_rf_cfg = {"max_depth": md, "min_samples_leaf": msl, "class_weight": cw}
    print("  Best RandomForest params:", best_rf_cfg)
    record_clf("RandomForest", best_rf, best_rf_prob)

    # 5. HistGradientBoosting (Optuna)
    def obj_hgb_clf(trial: optuna.Trial) -> float:
        model = HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 20, 95),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 120),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-2, 20.0, log=True),
            max_iter=trial.suggest_int("max_iter", 150, 400),
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
        model.fit(X_tr_tree, y_tr_clf)
        p = model.predict_proba(X_va_tree)[:, 1]
        return evaluate_classifier(y_va_clf, p)["pr_auc"]

    st_hgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_hgb.optimize(obj_hgb_clf, n_trials=12)
    hgb_clf = HistGradientBoostingClassifier(**st_hgb.best_params, early_stopping=False, random_state=RANDOM_STATE)
    hgb_clf.fit(X_tr_tree, y_tr_clf)
    print("  Best HistGradientBoosting params:", st_hgb.best_params)
    record_clf("HistGradientBoosting", hgb_clf, hgb_clf.predict_proba(X_va_tree)[:, 1])

    # 6. LightGBM (Optuna)
    def obj_lgb_clf(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 750),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 96),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 50.0),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr_native, y_tr_clf)
        p = model.predict_proba(X_va_native)[:, 1]
        return evaluate_classifier(y_va_clf, p)["pr_auc"]

    st_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_lgb.optimize(obj_lgb_clf, n_trials=20)
    best_lgb_params = {**st_lgb.best_params, "subsample_freq": 1, "random_state": RANDOM_STATE, "n_jobs": -1, "verbose": -1}
    lgb_clf = lgb.LGBMClassifier(**best_lgb_params)
    lgb_clf.fit(X_tr_native, y_tr_clf)
    p_lgb_va = lgb_clf.predict_proba(X_va_native)[:, 1]
    print("  Best LightGBM params:", st_lgb.best_params)
    record_clf("LightGBM", lgb_clf, p_lgb_va)

    # 7. XGBoost (Optuna)
    def obj_xgb_clf(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 650),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            "max_cat_to_onehot": 4,
            "tree_method": "hist",
            "enable_categorical": True,
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr_native, y_tr_clf)
        p = model.predict_proba(X_va_native)[:, 1]
        return evaluate_classifier(y_va_clf, p)["pr_auc"]

    st_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_xgb.optimize(obj_xgb_clf, n_trials=15)
    best_xgb_params = {
        **st_xgb.best_params,
        "max_cat_to_onehot": 4,
        "tree_method": "hist",
        "enable_categorical": True,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    xgb_clf = xgb.XGBClassifier(**best_xgb_params)
    xgb_clf.fit(X_tr_native, y_tr_clf)
    print("  Best XGBoost params:", st_xgb.best_params)
    record_clf("XGBoost", xgb_clf, xgb_clf.predict_proba(X_va_native)[:, 1])

    # 8. CatBoost (Optuna)
    def obj_cb_clf(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 400, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1,
        }
        model = CatBoostClassifier(**params, cat_features=CATEGORICAL_FEATURES)
        model.fit(X_tr_cb, y_tr_clf)
        p = model.predict_proba(X_va_cb)[:, 1]
        return evaluate_classifier(y_va_clf, p)["pr_auc"]

    st_cb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_cb.optimize(obj_cb_clf, n_trials=10)
    cb_clf = CatBoostClassifier(
        **st_cb.best_params,
        cat_features=CATEGORICAL_FEATURES,
        random_seed=RANDOM_STATE,
        verbose=0,
        thread_count=-1,
    )
    cb_clf.fit(X_tr_cb, y_tr_clf)
    print("  Best CatBoost params:", st_cb.best_params)
    record_clf("CatBoost", cb_clf, cb_clf.predict_proba(X_va_cb)[:, 1])

    clf_df = pd.DataFrame(clf_results).sort_values("pr_auc", ascending=False)
    clf_df.to_csv(REPORTS_DIR / "val_classification_results.csv", index=False)

    # Select best classifier strictly by validation PR-AUC
    best_clf_name = str(clf_df.iloc[0]["model"])
    best_clf_va_prob = val_clf_probs[best_clf_name]
    print(f"\nSelected Best Classifier on Val: {best_clf_name} (PR-AUC={clf_df.iloc[0]['pr_auc']:.4f})")

    # --- Imbalance & Calibration Ablation on LightGBM ---
    print("\n=== Running Imbalance & Calibration Ablation (LightGBM) ===")
    neg_pos_ratio = float((y_tr_clf == 0).sum() / (y_tr_clf == 1).sum())
    lgb_bal = lgb.LGBMClassifier(**best_lgb_params, scale_pos_weight=neg_pos_ratio)
    lgb_bal.fit(X_tr_native, y_tr_clf)
    p_lgb_bal_va = lgb_bal.predict_proba(X_va_native)[:, 1]
    joblib.dump(lgb_bal, MODELS_DIR / "clf_LightGBM_Balanced.joblib")

    p_lgb_unw_oof = cross_fit_platt_oof(p_lgb_va, y_va_clf)
    p_lgb_bal_oof = cross_fit_platt_oof(p_lgb_bal_va, y_va_clf)

    ablation_rows = []
    for label, probs in [
        ("LightGBM_Unweighted", p_lgb_va),
        ("LightGBM_Balanced (scale_pos_weight)", p_lgb_bal_va),
        ("LightGBM_Unweighted + Platt", p_lgb_unw_oof),
        ("LightGBM_Balanced + Platt", p_lgb_bal_oof),
    ]:
        thr, _ = find_optimal_f1_threshold(y_va_clf, probs)
        m = evaluate_classifier(y_va_clf, probs, threshold=thr, budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC)
        m["variant"] = label
        ablation_rows.append(m)
        print(f"  [ABL] {label:38s} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f} | P@5%={m['precision_at_5pct']:.4f}")
    pd.DataFrame(ablation_rows).to_csv(REPORTS_DIR / "val_imbalance_ablation.csv", index=False)

    # Fit final Platt calibrators on validation predictions for best classifier (and LightGBM_Balanced)
    best_platt = PlattCalibrator.fit(best_clf_va_prob, y_va_clf)
    bal_platt = PlattCalibrator.fit(p_lgb_bal_va, y_va_clf)
    joblib.dump(best_platt, MODELS_DIR / "best_clf_platt_calibrator.joblib")
    joblib.dump(bal_platt, MODELS_DIR / "lgb_bal_platt_calibrator.joblib")

    # =========================================================================
    # PART 2: REGRESSION MODELS (actual_delivery_days)
    # =========================================================================
    print("\n=== Training Regression Models ===")
    reg_results = []
    val_reg_preds: Dict[str, np.ndarray] = {}

    def record_reg(name: str, model: Any, va_pred: np.ndarray) -> None:
        va_pred = np.clip(np.asarray(va_pred, dtype=float), 0.5, None)
        m = evaluate_regressor(y_va_reg, va_pred)
        m["model"] = name
        reg_results.append(m)
        val_reg_preds[name] = va_pred
        if model is not None:
            joblib.dump(model, MODELS_DIR / f"reg_{name}.joblib")
        print(f"  [REG] {name:24s} | MAE={m['mae']:.3f}d | RMSE={m['rmse']:.3f}d | MdAE={m['mdae']:.3f}d | R2={m['r2']:.3f} | <=3d={m['within_3d']:.1%}")

    # 1. Median Baseline
    dummy_reg = DummyRegressor(strategy="median")
    dummy_reg.fit(X_tr_lin, y_tr_reg)
    record_reg("Baseline_Median", dummy_reg, dummy_reg.predict(X_va_lin))

    # 2. Promised Window Baseline (promised_days)
    record_reg("Baseline_PromisedDays", None, val_df["promised_days"].to_numpy(dtype=float))

    # 3. Causal Route Hist Baseline (route_hist_mean_days)
    record_reg("Baseline_CausalRouteHist", None, val_df["route_hist_mean_days"].to_numpy(dtype=float))

    # 4. Ridge on log1p(target)
    best_ridge, best_ridge_mae, best_ridge_pred, best_ridge_alpha = None, 1e9, None, None
    y_tr_log = np.log1p(y_tr_reg)
    for alpha in [1.0, 10.0, 50.0, 200.0]:
        ridge = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        ridge.fit(X_tr_lin, y_tr_log)
        pred = np.expm1(ridge.predict(X_va_lin))
        mae = evaluate_regressor(y_va_reg, np.clip(pred, 0.5, None))["mae"]
        if mae < best_ridge_mae:
            best_ridge, best_ridge_mae, best_ridge_pred, best_ridge_alpha = ridge, mae, pred, alpha
    print("  Best Ridge_LogTarget alpha:", best_ridge_alpha)
    record_reg("Ridge_LogTarget", best_ridge, best_ridge_pred)

    # 5. Random Forest Regressor
    best_rfr, best_rfr_mae, best_rfr_pred, best_rfr_cfg = None, 1e9, None, {}
    for md in [14, 20]:
        for msl in [5, 15]:
            rfr = RandomForestRegressor(
                n_estimators=180,
                max_depth=md,
                min_samples_leaf=msl,
                max_features=0.5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            rfr.fit(X_tr_tree, y_tr_reg)
            pred = rfr.predict(X_va_tree)
            mae = evaluate_regressor(y_va_reg, pred)["mae"]
            if mae < best_rfr_mae:
                best_rfr, best_rfr_mae, best_rfr_pred = rfr, mae, pred
                best_rfr_cfg = {"max_depth": md, "min_samples_leaf": msl}
    print("  Best RandomForest_Reg params:", best_rfr_cfg)
    record_reg("RandomForest_Reg", best_rfr, best_rfr_pred)

    # 6. HistGradientBoosting Regressor (Optuna)
    def obj_hgb_reg(trial: optuna.Trial) -> float:
        model = HistGradientBoostingRegressor(
            loss=trial.suggest_categorical("loss", ["absolute_error", "squared_error"]),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 24, 96),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 100),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-2, 10.0, log=True),
            max_iter=trial.suggest_int("max_iter", 200, 450),
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
        model.fit(X_tr_tree, y_tr_reg)
        pred = model.predict(X_va_tree)
        return evaluate_regressor(y_va_reg, np.clip(pred, 0.5, None))["mae"]

    st_hgb_r = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_hgb_r.optimize(obj_hgb_reg, n_trials=12)
    hgb_reg = HistGradientBoostingRegressor(**st_hgb_r.best_params, early_stopping=False, random_state=RANDOM_STATE)
    hgb_reg.fit(X_tr_tree, y_tr_reg)
    print("  Best HistGradientBoosting_Reg params:", st_hgb_r.best_params)
    record_reg("HistGradientBoosting_Reg", hgb_reg, hgb_reg.predict(X_va_tree))

    # 7. LightGBM Regressor (Optuna)
    def obj_lgb_reg(trial: optuna.Trial) -> float:
        params = {
            "objective": trial.suggest_categorical("objective", ["regression", "regression_l1", "huber"]),
            "n_estimators": trial.suggest_int("n_estimators", 250, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 24, 96),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 50.0),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr_native, y_tr_reg)
        pred = model.predict(X_va_native)
        return evaluate_regressor(y_va_reg, np.clip(pred, 0.5, None))["mae"]

    st_lgb_r = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_lgb_r.optimize(obj_lgb_reg, n_trials=20)
    best_lgb_r_params = {**st_lgb_r.best_params, "subsample_freq": 1, "random_state": RANDOM_STATE, "n_jobs": -1, "verbose": -1}
    lgb_reg = lgb.LGBMRegressor(**best_lgb_r_params)
    lgb_reg.fit(X_tr_native, y_tr_reg)
    print("  Best LightGBM_Reg params:", st_lgb_r.best_params)
    record_reg("LightGBM_Reg", lgb_reg, lgb_reg.predict(X_va_native))

    # Quantile Regressors (P10 & P90) for uncertainty bands & tail delay risk
    q_base_params = {k: v for k, v in best_lgb_r_params.items() if k != "objective"}
    lgb_p10 = lgb.LGBMRegressor(**q_base_params, objective="quantile", alpha=0.10)
    lgb_p10.fit(X_tr_native, y_tr_reg)
    joblib.dump(lgb_p10, MODELS_DIR / "reg_LightGBM_P10.joblib")

    lgb_p90 = lgb.LGBMRegressor(**q_base_params, objective="quantile", alpha=0.90)
    lgb_p90.fit(X_tr_native, y_tr_reg)
    joblib.dump(lgb_p90, MODELS_DIR / "reg_LightGBM_P90.joblib")
    p90_va = np.clip(lgb_p90.predict(X_va_native), 0.5, None)
    print(f"  Quantile P10/P90 models trained (val P90 coverage={(y_va_reg <= p90_va).mean():.1%})")

    # 8. XGBoost Regressor (Optuna)
    def obj_xgb_reg(trial: optuna.Trial) -> float:
        params = {
            "objective": trial.suggest_categorical("objective", ["reg:squarederror", "reg:absoluteerror"]),
            "n_estimators": trial.suggest_int("n_estimators", 250, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            "max_cat_to_onehot": 4,
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr_native, y_tr_reg)
        pred = model.predict(X_va_native)
        return evaluate_regressor(y_va_reg, np.clip(pred, 0.5, None))["mae"]

    st_xgb_r = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_xgb_r.optimize(obj_xgb_reg, n_trials=15)
    best_xgb_r_params = {
        **st_xgb_r.best_params,
        "max_cat_to_onehot": 4,
        "tree_method": "hist",
        "enable_categorical": True,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    xgb_reg = xgb.XGBRegressor(**best_xgb_r_params)
    xgb_reg.fit(X_tr_native, y_tr_reg)
    print("  Best XGBoost_Reg params:", st_xgb_r.best_params)
    record_reg("XGBoost_Reg", xgb_reg, xgb_reg.predict(X_va_native))

    # 9. CatBoost Regressor (Optuna)
    def obj_cb_reg(trial: optuna.Trial) -> float:
        params = {
            "loss_function": trial.suggest_categorical("loss_function", ["RMSE", "MAE"]),
            "iterations": trial.suggest_int("iterations", 400, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1,
        }
        model = CatBoostRegressor(**params, cat_features=CATEGORICAL_FEATURES)
        model.fit(X_tr_cb, y_tr_reg)
        pred = model.predict(X_va_cb)
        return evaluate_regressor(y_va_reg, np.clip(pred, 0.5, None))["mae"]

    st_cb_r = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st_cb_r.optimize(obj_cb_reg, n_trials=10)
    cb_reg = CatBoostRegressor(
        **st_cb_r.best_params,
        cat_features=CATEGORICAL_FEATURES,
        random_seed=RANDOM_STATE,
        verbose=0,
        thread_count=-1,
    )
    cb_reg.fit(X_tr_cb, y_tr_reg)
    print("  Best CatBoost_Reg params:", st_cb_r.best_params)
    record_reg("CatBoost_Reg", cb_reg, cb_reg.predict(X_va_cb))

    reg_df = pd.DataFrame(reg_results).sort_values("mae", ascending=True)
    reg_df.to_csv(REPORTS_DIR / "val_regression_results.csv", index=False)

    best_reg_name = str(reg_df.iloc[0]["model"])
    best_reg_va_pred = val_reg_preds[best_reg_name]
    print(f"\nSelected Best Regressor on Val: {best_reg_name} (MAE={reg_df.iloc[0]['mae']:.3f}d)")

    # =========================================================================
    # PART 3: HYBRID RISK SCORE TUNING (VAL ONLY)
    # =========================================================================
    promised_va = val_df["promised_days"].to_numpy(dtype=float)
    best_cal_va = best_platt.predict(best_clf_va_prob)

    best_w, best_p5 = 0.0, -1.0
    print("\n=== Tuning Hybrid Risk Score Weight on Validation Precision@5% ===")
    for w in [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        s = compute_hybrid_risk_score(best_cal_va, best_reg_va_pred, promised_va, weight_reg=w)
        tk = top_k_metrics(y_va_clf, s, budget_frac=DEFAULT_INVESTIGATION_BUDGET_FRAC)
        print(f"  w_reg={w:.2f} -> Val P@5%={tk['precision_at_k']:.4f} | Recall@5%={tk['recall_at_k']:.4f}")
        if tk["precision_at_k"] > best_p5:
            best_p5 = tk["precision_at_k"]
            best_w = w

    selection_meta = {
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "clf_thresholds": clf_thresholds,
        "best_hybrid_weight_reg": float(best_w),
        "best_params": {
            "LogisticRegression": best_lr_cfg,
            "RandomForest": best_rf_cfg,
            "HistGradientBoosting": st_hgb.best_params,
            "LightGBM": st_lgb.best_params,
            "XGBoost": st_xgb.best_params,
            "CatBoost": st_cb.best_params,
            "Ridge_LogTarget": {"alpha": best_ridge_alpha},
            "RandomForest_Reg": best_rfr_cfg,
            "HistGradientBoosting_Reg": st_hgb_r.best_params,
            "LightGBM_Reg": st_lgb_r.best_params,
            "XGBoost_Reg": st_xgb_r.best_params,
            "CatBoost_Reg": st_cb_r.best_params,
        },
    }
    with open(MODELS_DIR / "model_selection.json", "w") as f:
        json.dump(selection_meta, f, indent=2)
    print("\nSaved all trained models & validation metadata to models/ and reports/.")


if __name__ == "__main__":
    main()
