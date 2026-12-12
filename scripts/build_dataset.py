"""Build and persist the leak-free causal feature dataset and snapshots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deliveriq.config import DATA_PROCESSED_DIR, MODELS_DIR, TEST_START_DATE, VAL_START_DATE
from deliveriq.data import assign_chronological_splits, build_order_base_table, load_raw_tables
from deliveriq.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_causal_features,
)


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw Olist tables...")
    tables = load_raw_tables()
    print("Integrating order-level placement base table...")
    base, geo_lookup = build_order_base_table(tables)

    print("Running strictly causal sweep-line feature generation...")
    # Also capture causal state just before test_start for val-time inference & full-history state for app
    full_features, state_at_end = build_causal_features(base)
    _, state_pre_test = build_causal_features(base, return_state_at_ts=pd.Timestamp(TEST_START_DATE))

    # Filter to valid delivered orders for supervised modeling and assign splits
    deliv = full_features[full_features["has_valid_target"]].copy()
    deliv = assign_chronological_splits(deliv, val_start=VAL_START_DATE, test_start=TEST_START_DATE)

    # Save parquet dataset & lookup/state artifacts
    out_path = DATA_PROCESSED_DIR / "deliveriq_features.parquet"
    deliv.to_parquet(out_path, index=False)

    joblib.dump(geo_lookup, MODELS_DIR / "geo_lookup.joblib")
    joblib.dump(state_at_end, MODELS_DIR / "causal_state_full.joblib")
    joblib.dump(state_pre_test, MODELS_DIR / "causal_state_pre_test.joblib")

    # Save metadata summary
    meta = {
        "n_total_orders": int(len(base)),
        "n_delivered_orders": int(len(deliv)),
        "n_numeric_features": len(NUMERIC_FEATURES),
        "n_categorical_features": len(CATEGORICAL_FEATURES),
        "n_total_features": len(ALL_MODEL_FEATURES),
        "splits": deliv["split"].value_counts().to_dict(),
        "unseen_seller_orders": {
            sp: int(deliv.loc[deliv["split"] == sp, "is_unseen_seller_split"].sum())
            for sp in ["train", "val", "test"]
        },
    }
    with open(DATA_PROCESSED_DIR / "dataset_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved:", out_path)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
