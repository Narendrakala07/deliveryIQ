"""Central configuration and constants for DeliverIQ."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Chronological split boundaries (inclusive start, exclusive end)
# Train:   < 2018-04-01
# Val:     [2018-04-01, 2018-06-01)
# Test:    >= 2018-06-01  (strictly held out until final evaluation)
VAL_START_DATE = "2018-04-01"
TEST_START_DATE = "2018-06-01"

# Operational constraint from project specification
DAILY_ORDERS_ASSUMED = 10_000
DAILY_INVESTIGATION_SLOTS = 500
DEFAULT_INVESTIGATION_BUDGET_FRAC = DAILY_INVESTIGATION_SLOTS / DAILY_ORDERS_ASSUMED  # 0.05
BUDGET_SWEEP_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

RANDOM_STATE = 42

# Strictly excluded post-placement / outcome leakage columns
FORBIDDEN_POST_PLACEMENT_COLS = [
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "shipping_limit_date",
    "review_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
    "order_status",
]
