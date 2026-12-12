"""Integration smoke test for DeliverIQ single-order and batch inference."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import MODELS_DIR
from deliveriq.inference import DeliverIQPredictor


@pytest.mark.skipif(
    not (MODELS_DIR / "model_selection.json").exists(),
    reason="Trained model artifacts not generated yet",
)
def test_single_order_prediction_and_shap() -> None:
    predictor = DeliverIQPredictor(MODELS_DIR)
    feat_row = predictor.build_single_order_features(
        purchase_ts=pd.Timestamp("2018-08-15 14:00:00"),
        promised_days=10.0,
        customer_state="RJ",
        seller_state="SP",
        primary_category="health_beauty",
        primary_payment_type="boleto",
        total_price=150.0,
        total_freight=25.0,
        total_weight_g=1500.0,
        max_dim_cm=30.0,
        seller_id="NEW_UNSEEN_SELLER",
    )
    preds = predictor.predict_from_features(feat_row)
    assert len(preds) == 1
    row = preds.iloc[0]
    assert 0.0 < row["p_late"] < 1.0
    assert 0.5 <= row["pred_p10"] <= row["pred_days"] <= row["pred_p90"]
    assert 0.0 <= row["risk_score"] <= 1.0

    drivers = predictor.explain_single_order(feat_row, top_n=5)
    assert len(drivers) == 5
