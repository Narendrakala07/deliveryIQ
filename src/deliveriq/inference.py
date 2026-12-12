"""Real-time single-order & batch inference wrapper for DeliverIQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from deliveriq.config import MODELS_DIR
from deliveriq.data import STATE_TO_REGION, GeoLookup, haversine_km
from deliveriq.features import (
    ALL_MODEL_FEATURES,
    CausalHistoryState,
    add_static_placement_features,
)
from deliveriq.modeling import (
    compute_hybrid_risk_score,
    compute_linear_shap_grouped,
    prepare_catboost_df,
    prepare_native_cat_df,
)


class DeliverIQPredictor:
    """Unified predictor loading trained classification, regression, quantile, and causal artifacts."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        with open(models_dir / "model_selection.json") as f:
            self.selection = json.load(f)

        self.best_clf_name: str = self.selection["best_classifier"]
        self.best_reg_name: str = self.selection["best_regressor"]
        self.hybrid_weight: float = float(self.selection["best_hybrid_weight_reg"])

        self.vocab = joblib.load(models_dir / "category_vocab.joblib")
        self.lin_prep = joblib.load(models_dir / "linear_preprocessor.joblib")
        self.tree_prep = joblib.load(models_dir / "tree_preprocessor.joblib")
        self.platt = joblib.load(models_dir / "best_clf_platt_calibrator.joblib")
        self.geo_lookup: GeoLookup = joblib.load(models_dir / "geo_lookup.joblib")
        self.causal_state: CausalHistoryState = joblib.load(models_dir / "causal_state_full.joblib")

        self.clf_model = joblib.load(models_dir / f"clf_{self.best_clf_name}.joblib")
        self.reg_model = joblib.load(models_dir / f"reg_{self.best_reg_name}.joblib")
        self.reg_p10 = joblib.load(models_dir / "reg_LightGBM_P10.joblib")
        self.reg_p90 = joblib.load(models_dir / "reg_LightGBM_P90.joblib")

        self._clf_explainer = shap.TreeExplainer(self.clf_model) if "Logistic" not in self.best_clf_name else None

    def _model_inputs(self, feat_df: pd.DataFrame) -> Dict[str, Any]:
        return {
            "lin": self.lin_prep.transform(feat_df[ALL_MODEL_FEATURES]),
            "tree": self.tree_prep.transform(feat_df[ALL_MODEL_FEATURES]),
            "native": prepare_native_cat_df(feat_df, self.vocab),
            "cb": prepare_catboost_df(feat_df),
        }

    def predict_from_features(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated late risk, duration, P10/P90 bounds, and composite score."""
        inputs = self._model_inputs(feat_df)

        if self.best_clf_name in ("LightGBM", "XGBoost"):
            raw_p = self.clf_model.predict_proba(inputs["native"])[:, 1]
        elif self.best_clf_name == "CatBoost":
            raw_p = self.clf_model.predict_proba(inputs["cb"])[:, 1]
        elif self.best_clf_name in ("RandomForest", "HistGradientBoosting"):
            raw_p = self.clf_model.predict_proba(inputs["tree"])[:, 1]
        else:
            raw_p = self.clf_model.predict_proba(inputs["lin"])[:, 1]

        p_cal = self.platt.predict(raw_p)

        if self.best_reg_name in ("LightGBM_Reg", "XGBoost_Reg"):
            pred_days = self.reg_model.predict(inputs["native"])
        elif self.best_reg_name == "CatBoost_Reg":
            pred_days = self.reg_model.predict(inputs["cb"])
        elif self.best_reg_name in ("RandomForest_Reg", "HistGradientBoosting_Reg"):
            pred_days = self.reg_model.predict(inputs["tree"])
        elif self.best_reg_name == "Ridge_LogTarget":
            pred_days = np.expm1(self.reg_model.predict(inputs["lin"]))
        else:
            pred_days = self.reg_model.predict(inputs["lin"])

        pred_days = np.clip(np.asarray(pred_days, dtype=float), 0.5, None)
        p10 = np.clip(self.reg_p10.predict(inputs["native"]), 0.5, None)
        p90 = np.clip(self.reg_p90.predict(inputs["native"]), 0.5, None)
        p10 = np.minimum(p10, pred_days)
        p90 = np.maximum(p90, pred_days)

        promised = feat_df["promised_days"].to_numpy(dtype=float)
        risk_score = compute_hybrid_risk_score(p_cal, pred_days, promised, weight_reg=self.hybrid_weight)

        return pd.DataFrame(
            {
                "p_late": p_cal,
                "pred_days": pred_days,
                "pred_p10": p10,
                "pred_p90": p90,
                "risk_score": risk_score,
            },
            index=feat_df.index,
        )

    def _lookup_state_coords(self, state: str) -> Tuple[float, float]:
        sc = self.geo_lookup.state_coords
        row = sc[sc["geolocation_state"] == state]
        if len(row) > 0:
            return float(row.iloc[0]["state_lat"]), float(row.iloc[0]["state_lng"])
        return self.geo_lookup.country_lat, self.geo_lookup.country_lng

    def build_single_order_features(
        self,
        purchase_ts: pd.Timestamp,
        promised_days: float,
        customer_state: str,
        seller_state: str,
        primary_category: str,
        primary_payment_type: str,
        total_price: float,
        total_freight: float,
        total_weight_g: float,
        max_dim_cm: float,
        n_items: int = 1,
        n_distinct_sellers: int = 1,
        max_installments: int = 1,
        seller_id: str = "NEW_UNSEEN_SELLER",
        distance_km_override: float | None = None,
    ) -> pd.DataFrame:
        """Construct an aligned single-row feature DataFrame from interactive UI inputs."""
        s_lat, s_lng = self._lookup_state_coords(seller_state)
        c_lat, c_lng = self._lookup_state_coords(customer_state)
        dist_km = (
            float(distance_km_override)
            if distance_km_override is not None
            else float(haversine_km(s_lat, s_lng, c_lat, c_lng))
        )
        # Approximate lat shift if distance was manually adjusted by user
        if distance_km_override is not None and customer_state == seller_state:
            c_lat = s_lat + (dist_km / 111.0)

        est_ts = (purchase_ts + pd.Timedelta(days=float(promised_days))).normalize()
        route = f"{seller_state}->{customer_state}"
        s_reg = STATE_TO_REGION.get(seller_state, "UNK")
        c_reg = STATE_TO_REGION.get(customer_state, "UNK")

        # Default zip prefixes by region
        cep_by_state = {"SP": 11000, "RJ": 20000, "MG": 30000, "BA": 40000, "PE": 50000, "CE": 60000, "DF": 70000, "PR": 80000, "RS": 90000}
        c_zip = cep_by_state.get(customer_state, 50000)
        s_zip = cep_by_state.get(seller_state, 11000)

        vol_cm3 = (max_dim_cm ** 3) * 0.5
        bill_w = max(total_weight_g, vol_cm3 / 6.0)

        row = pd.DataFrame(
            [
                {
                    "order_purchase_timestamp": purchase_ts,
                    "order_estimated_delivery_date": est_ts,
                    "promised_days": float(promised_days),
                    "customer_zip_code_prefix": c_zip,
                    "primary_seller_zip_prefix": s_zip,
                    "customer_lat": c_lat,
                    "customer_lng": c_lng,
                    "primary_seller_lat": s_lat,
                    "primary_seller_lng": s_lng,
                    "haversine_km": dist_km,
                    "max_seller_customer_km": dist_km,
                    "min_seller_customer_km": dist_km,
                    "same_state": int(customer_state == seller_state),
                    "same_city": 0,
                    "any_cross_state": int(customer_state != seller_state),
                    "n_items": int(n_items),
                    "n_distinct_products": int(n_items),
                    "n_distinct_sellers": int(n_distinct_sellers),
                    "n_distinct_categories": 1,
                    "is_multi_seller": int(n_distinct_sellers > 1),
                    "total_price": float(total_price),
                    "total_freight": float(total_freight),
                    "max_item_price": float(total_price) / max(n_items, 1),
                    "mean_item_price": float(total_price) / max(n_items, 1),
                    "max_item_freight": float(total_freight) / max(n_items, 1),
                    "freight_ratio": float(total_freight) / max(total_price, 1.0),
                    "total_weight_g": float(total_weight_g),
                    "max_weight_g": float(total_weight_g) / max(n_items, 1),
                    "total_volume_cm3": vol_cm3,
                    "max_volume_cm3": vol_cm3,
                    "total_billable_weight_g": bill_w,
                    "max_dim_cm": float(max_dim_cm),
                    "max_sum_dims_cm": float(max_dim_cm) * 2.2,
                    "mean_photos_qty": 2.0,
                    "mean_desc_length": 600.0,
                    "mean_name_length": 48.0,
                    "has_missing_product_meta": 0,
                    "n_payments": 1,
                    "total_payment_value": float(total_price + total_freight),
                    "max_installments": int(max_installments),
                    "uses_boleto": int(primary_payment_type == "boleto"),
                    "uses_voucher": int(primary_payment_type == "voucher"),
                    "uses_credit_card": int(primary_payment_type == "credit_card"),
                    "uses_debit_card": int(primary_payment_type == "debit_card"),
                    "customer_state": customer_state,
                    "primary_seller_state": seller_state,
                    "seller_region": s_reg,
                    "customer_region": c_reg,
                    "route_region_pair": f"{s_reg}->{c_reg}",
                    "route_state_pair": route,
                    "primary_category": primary_category,
                    "primary_payment_type": primary_payment_type,
                }
            ]
        )

        row = add_static_placement_features(row)
        now_sec = int((pd.Timestamp(purchase_ts) - pd.Timestamp("1970-01-01")).total_seconds())
        causal_vals = self.causal_state.query_order(
            now_ts=now_sec,
            seller_id=seller_id,
            customer_unique_id="INTERACTIVE_CUSTOMER",
            route_state_pair=route,
            customer_state=customer_state,
            seller_state=seller_state,
            primary_category=primary_category,
            promised_days=float(promised_days),
        )
        for k, v in causal_vals.items():
            row[k] = v
        return row

    def explain_single_order(self, feat_row: pd.DataFrame, top_n: int = 8) -> List[Dict[str, Any]]:
        """Return top SHAP risk drivers for a single order row."""
        if self._clf_explainer is None:
            X_lin = self.lin_prep.transform(feat_row[ALL_MODEL_FEATURES])
            sv, cols = compute_linear_shap_grouped(self.clf_model, self.lin_prep, X_lin)
            vals = sv[0]
        else:
            if self.best_clf_name in ("LightGBM", "XGBoost"):
                X = prepare_native_cat_df(feat_row, self.vocab)
                cols = list(X.columns)
            elif self.best_clf_name == "CatBoost":
                X = prepare_catboost_df(feat_row)
                cols = list(X.columns)
            else:
                X = self.tree_prep.transform(feat_row[ALL_MODEL_FEATURES])
                cols = list(self.tree_prep.get_feature_names_out())

            sv = self._clf_explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            vals = sv[0]
        order = np.argsort(-np.abs(vals))[:top_n]
        drivers = []
        for idx in order:
            col = cols[idx]
            raw_v = feat_row.iloc[0].get(col, "")
            drivers.append(
                {
                    "feature": col,
                    "value": raw_v if isinstance(raw_v, str) else round(float(raw_v), 3) if pd.notna(raw_v) else "NaN",
                    "shap_impact": float(vals[idx]),
                }
            )
        return drivers
