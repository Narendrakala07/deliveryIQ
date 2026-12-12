"""Unit tests for operational prioritization, calibration, and regression metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.evaluation import (
    evaluate_budget_sweep,
    evaluate_classifier,
    evaluate_daily_batch_simulation,
    evaluate_regressor,
    expected_calibration_error,
    top_k_metrics,
)


def test_top_k_metrics_oracle_and_random() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 10)  # 100 orders, 20 late (20%)
    perfect_scores = y.astype(float)
    res = top_k_metrics(y, perfect_scores, budget_frac=0.05)  # k=5
    assert res["n_investigated"] == 5
    assert res["hits"] == 5
    assert res["precision_at_k"] == 1.0
    assert res["recall_at_k"] == 0.25
    assert res["normalized_recall_at_k"] == 1.0
    assert res["lift_at_k"] == 5.0
    assert res["expected_hits_per_10k"] == 500.0


def test_daily_batch_simulation_respects_daily_cap() -> None:
    dates = pd.Series(pd.date_range("2018-06-01", periods=20, freq="D").repeat(20))
    rng = np.random.default_rng(42)
    y = (rng.random(len(dates)) < 0.1).astype(int)
    scores = y.astype(float) + rng.normal(0, 0.01, len(dates))
    df = evaluate_daily_batch_simulation(dates, y, {"model": scores}, budget_frac=0.05)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["n_days"] == 20
    # 5% of 20 orders/day = 1 slot/day -> 20 slots total
    assert row["investigated_total"] == 20
    assert row["daily_precision_at_5pct"] >= 0.5


def test_calibration_and_regression_metrics() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    p = np.array([0.1, 0.1, 0.2, 0.8, 0.9, 0.1, 0.7, 0.2, 0.1, 0.8])
    ece = expected_calibration_error(y, p, n_bins=5)
    assert 0.0 <= ece < 0.25

    clf_m = evaluate_classifier(y, p, threshold=0.5, budget_frac=0.2)
    assert clf_m["roc_auc"] == 1.0
    assert clf_m["pr_auc"] == 1.0

    reg_m = evaluate_regressor(np.array([10.0, 20.0, 30.0]), np.array([11.0, 18.0, 34.0]))
    assert abs(reg_m["mae"] - 7.0 / 3.0) < 1e-9
    assert reg_m["within_3d"] == 2.0 / 3.0
    assert reg_m["within_5d"] == 1.0
