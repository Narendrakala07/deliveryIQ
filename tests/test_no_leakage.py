"""Unit tests verifying zero future/post-placement leakage in DeliverIQ features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import FORBIDDEN_POST_PLACEMENT_COLS
from deliveriq.data import build_order_base_table, load_raw_tables
from deliveriq.features import ALL_MODEL_FEATURES, build_causal_features


def test_forbidden_columns_excluded() -> None:
    feature_set = set(ALL_MODEL_FEATURES)
    overlap = feature_set.intersection(FORBIDDEN_POST_PLACEMENT_COLS)
    assert not overlap, f"Forbidden post-placement columns leaked into features: {overlap}"


def test_causal_invariance_to_future_outcomes() -> None:
    """Mutating future deliveries and unresolved outcomes must NOT alter earlier feature rows."""
    tables = load_raw_tables()
    base, _ = build_order_base_table(tables)
    # Take chronological slice of 1200 orders in early 2018 for fast exact verification
    slice_df = (
        base[base["order_purchase_timestamp"].between("2018-01-01", "2018-01-12")]
        .sort_values(["order_purchase_timestamp", "order_id"])
        .head(1200)
        .copy()
    )
    assert len(slice_df) == 1200

    feat_orig, _ = build_causal_features(slice_df)

    # Pick cutoff timestamp at row 600
    t_cut = slice_df.iloc[600]["order_purchase_timestamp"]

    # Adversarially mutate outcomes on ALL rows not strictly resolved before t_cut,
    # AND alter placement values on rows strictly after t_cut
    mutated = slice_df.copy()
    unresolved_by_cut = (
        mutated["order_delivered_customer_date"].isna()
        | (mutated["order_delivered_customer_date"] >= t_cut)
    )
    mutated.loc[unresolved_by_cut, "is_late"] = 1.0 - mutated.loc[unresolved_by_cut, "is_late"].fillna(0.0)
    mutated.loc[unresolved_by_cut, "actual_delivery_days"] = 999.0
    mutated.loc[unresolved_by_cut, "delay_days"] = 900.0

    strictly_future_placed = mutated["order_purchase_timestamp"] > t_cut
    mutated.loc[strictly_future_placed, "total_price"] = 99999.0
    mutated.loc[strictly_future_placed, "primary_seller_id"] = "fake_future_seller"

    feat_mut, _ = build_causal_features(mutated)

    early_mask = feat_orig["order_purchase_timestamp"] < t_cut
    pd.testing.assert_frame_equal(
        feat_orig.loc[early_mask, ALL_MODEL_FEATURES].reset_index(drop=True),
        feat_mut.loc[early_mask, ALL_MODEL_FEATURES].reset_index(drop=True),
    )


def test_simultaneous_timestamps_do_not_leak() -> None:
    """Two orders at identical timestamp must produce identical causal priors regardless of order."""
    tables = load_raw_tables()
    base, _ = build_order_base_table(tables)
    sample = base[base["has_valid_target"]].head(20).copy().reset_index(drop=True)
    # Force two rows for same seller to share exact timestamp
    ts_shared = pd.Timestamp("2017-05-01 12:00:00")
    sample.loc[18, "order_purchase_timestamp"] = ts_shared
    sample.loc[19, "order_purchase_timestamp"] = ts_shared
    sample.loc[18, "primary_seller_id"] = "same_seller_test"
    sample.loc[19, "primary_seller_id"] = "same_seller_test"

    f1, _ = build_causal_features(sample)
    f2, _ = build_causal_features(sample.iloc[::-1].copy())

    r1 = f1.set_index("order_id").loc[sample.loc[[18, 19], "order_id"], ["seller_prior_orders", "seller_is_cold_start"]]
    r2 = f2.set_index("order_id").loc[sample.loc[[18, 19], "order_id"], ["seller_prior_orders", "seller_is_cold_start"]]
    pd.testing.assert_frame_equal(r1, r2)
    assert (r1["seller_prior_orders"] == 0.0).all()
    assert (r1["seller_is_cold_start"] == 1.0).all()
