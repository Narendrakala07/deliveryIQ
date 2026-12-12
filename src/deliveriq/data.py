"""Data loading, cleaning, table integration, and chronological split logic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from deliveriq.config import (
    DATA_RAW_DIR,
    TEST_START_DATE,
    VAL_START_DATE,
)

# Brazilian macro-regions by state UF
STATE_TO_REGION: Dict[str, str] = {
    "AC": "N", "AP": "N", "AM": "N", "PA": "N", "RO": "N", "RR": "N", "TO": "N",
    "AL": "NE", "BA": "NE", "CE": "NE", "MA": "NE", "PB": "NE", "PE": "NE", "PI": "NE", "RN": "NE", "SE": "NE",
    "DF": "CO", "GO": "CO", "MT": "CO", "MS": "CO",
    "ES": "SE", "MG": "SE", "RJ": "SE", "SP": "SE",
    "PR": "S", "RS": "S", "SC": "S",
}

# Brazil bounding box for removing corrupted geolocation coordinates
BRAZIL_LAT_MIN, BRAZIL_LAT_MAX = -34.0, 6.0
BRAZIL_LNG_MIN, BRAZIL_LNG_MAX = -75.0, -34.0


@dataclass(frozen=True)
class GeoLookup:
    """Hierarchical geolocation lookup tables (zip -> state -> country)."""

    zip_coords: pd.DataFrame
    state_coords: pd.DataFrame
    country_lat: float
    country_lng: float


def load_raw_tables(raw_dir: Path = DATA_RAW_DIR) -> Dict[str, pd.DataFrame]:
    """Load all 9 Olist CSV tables with parsed timestamps."""
    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    for col in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col])

    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"])

    payments = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv")
    customers = pd.read_csv(raw_dir / "olist_customers_dataset.csv")
    sellers = pd.read_csv(raw_dir / "olist_sellers_dataset.csv")
    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    geolocation = pd.read_csv(raw_dir / "olist_geolocation_dataset.csv")
    cat_trans = pd.read_csv(raw_dir / "product_category_name_translation.csv")

    return {
        "orders": orders,
        "order_items": items,
        "order_payments": payments,
        "order_reviews": reviews,
        "customers": customers,
        "sellers": sellers,
        "products": products,
        "geolocation": geolocation,
        "category_translation": cat_trans,
    }


def build_geo_lookup(geo_df: pd.DataFrame) -> GeoLookup:
    """Filter Brazil bounding box outliers and aggregate median coordinates."""
    valid = geo_df[
        geo_df["geolocation_lat"].between(BRAZIL_LAT_MIN, BRAZIL_LAT_MAX)
        & geo_df["geolocation_lng"].between(BRAZIL_LNG_MIN, BRAZIL_LNG_MAX)
    ].copy()

    zip_coords = (
        valid.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
    )
    state_coords = (
        valid.groupby("geolocation_state", as_index=False)
        .agg(state_lat=("geolocation_lat", "median"), state_lng=("geolocation_lng", "median"))
    )
    return GeoLookup(
        zip_coords=zip_coords,
        state_coords=state_coords,
        country_lat=float(valid["geolocation_lat"].median()),
        country_lng=float(valid["geolocation_lng"].median()),
    )


def attach_coordinates(
    df: pd.DataFrame,
    zip_col: str,
    state_col: str,
    prefix: str,
    geo: GeoLookup,
) -> pd.DataFrame:
    """Attach lat/lng and fallback indicator using zip -> state -> country hierarchy."""
    out = df.merge(
        geo.zip_coords.rename(columns={"geolocation_zip_code_prefix": zip_col}),
        on=zip_col,
        how="left",
    ).merge(
        geo.state_coords.rename(columns={"geolocation_state": state_col}),
        on=state_col,
        how="left",
    )
    fallback = np.where(
        out["lat"].notna(),
        0,
        np.where(out["state_lat"].notna(), 1, 2),
    )
    out[f"{prefix}_lat"] = out["lat"].fillna(out["state_lat"]).fillna(geo.country_lat)
    out[f"{prefix}_lng"] = out["lng"].fillna(out["state_lng"]).fillna(geo.country_lng)
    out[f"{prefix}_geo_fallback"] = fallback
    return out.drop(columns=["lat", "lng", "state_lat", "state_lng"])


def haversine_km(
    lat1: np.ndarray | pd.Series,
    lng1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lng2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    phi1, lam1, phi2, lam2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_order_base_table(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, GeoLookup]:
    """
    Integrate Olist tables to the order_id unit of analysis using strictly
    order-placement information (plus ground-truth delivery targets for delivered rows).
    """
    orders = tables["orders"].copy()
    items = tables["order_items"].copy()
    payments = tables["order_payments"].copy()
    customers = tables["customers"].copy()
    sellers = tables["sellers"].copy()
    products = tables["products"].copy()
    cat_trans = tables["category_translation"].copy()
    geo_lookup = build_geo_lookup(tables["geolocation"])

    # Attach clean coordinates to customers and sellers
    customers_geo = attach_coordinates(
        customers, "customer_zip_code_prefix", "customer_state", "customer", geo_lookup
    )
    sellers_geo = attach_coordinates(
        sellers, "seller_zip_code_prefix", "seller_state", "seller", geo_lookup
    )

    # Enrich products with English categories and physical dimensions
    products_enriched = products.merge(cat_trans, on="product_category_name", how="left")
    products_enriched["product_category"] = (
        products_enriched["product_category_name_english"]
        .fillna(products_enriched["product_category_name"])
        .fillna("missing")
    )
    # Fix typo in raw Olist column names ('lenght' -> 'length')
    products_enriched["product_volume_cm3"] = (
        products_enriched["product_length_cm"]
        * products_enriched["product_height_cm"]
        * products_enriched["product_width_cm"]
    )
    # Correios volumetric weight (cm3 / 6000 * 1000 g)
    products_enriched["product_vol_weight_g"] = products_enriched["product_volume_cm3"] / 6.0
    products_enriched["product_billable_weight_g"] = np.maximum(
        products_enriched["product_weight_g"].fillna(0.0),
        products_enriched["product_vol_weight_g"].fillna(0.0),
    )
    products_enriched["product_max_dim_cm"] = products_enriched[
        ["product_length_cm", "product_height_cm", "product_width_cm"]
    ].max(axis=1)
    products_enriched["product_sum_dims_cm"] = products_enriched[
        ["product_length_cm", "product_height_cm", "product_width_cm"]
    ].sum(axis=1, min_count=1)
    products_enriched["has_missing_product_meta"] = (
        products_enriched["product_category_name"].isna().astype(int)
    )

    # Enrich items with products & sellers (strictly drop shipping_limit_date!)
    items_enriched = (
        items.drop(columns=["shipping_limit_date"])
        .merge(
            products_enriched[
                [
                    "product_id",
                    "product_category",
                    "product_name_lenght",
                    "product_description_lenght",
                    "product_photos_qty",
                    "product_weight_g",
                    "product_volume_cm3",
                    "product_vol_weight_g",
                    "product_billable_weight_g",
                    "product_max_dim_cm",
                    "product_sum_dims_cm",
                    "has_missing_product_meta",
                ]
            ],
            on="product_id",
            how="left",
        )
        .merge(
            sellers_geo[
                [
                    "seller_id",
                    "seller_zip_code_prefix",
                    "seller_city",
                    "seller_state",
                    "seller_lat",
                    "seller_lng",
                    "seller_geo_fallback",
                ]
            ],
            on="seller_id",
            how="left",
        )
    )

    # Aggregate order items to order_id level
    items_agg = items_enriched.groupby("order_id", as_index=False).agg(
        n_items=("order_item_id", "count"),
        n_distinct_products=("product_id", "nunique"),
        n_distinct_sellers=("seller_id", "nunique"),
        n_distinct_categories=("product_category", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        max_item_price=("price", "max"),
        mean_item_price=("price", "mean"),
        max_item_freight=("freight_value", "max"),
        total_weight_g=("product_weight_g", "sum"),
        max_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("product_volume_cm3", "sum"),
        max_volume_cm3=("product_volume_cm3", "max"),
        total_billable_weight_g=("product_billable_weight_g", "sum"),
        max_dim_cm=("product_max_dim_cm", "max"),
        max_sum_dims_cm=("product_sum_dims_cm", "max"),
        mean_photos_qty=("product_photos_qty", "mean"),
        mean_desc_length=("product_description_lenght", "mean"),
        mean_name_length=("product_name_lenght", "mean"),
        has_missing_product_meta=("has_missing_product_meta", "max"),
    )

    # Primary item/seller/product by highest item value (tie-broken by freight, item_id)
    primary_item = (
        items_enriched.sort_values(
            ["order_id", "price", "freight_value", "order_item_id"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates("order_id", keep="first")
        .rename(
            columns={
                "product_id": "primary_product_id",
                "product_category": "primary_category",
                "seller_id": "primary_seller_id",
                "seller_zip_code_prefix": "primary_seller_zip_prefix",
                "seller_city": "primary_seller_city",
                "seller_state": "primary_seller_state",
                "seller_lat": "primary_seller_lat",
                "seller_lng": "primary_seller_lng",
                "seller_geo_fallback": "primary_seller_geo_fallback",
            }
        )
    )

    # Multi-seller distance stats across all sellers in the order
    items_with_cust = items_enriched[["order_id", "seller_id", "seller_lat", "seller_lng", "seller_state"]].merge(
        orders[["order_id", "customer_id"]], on="order_id", how="left"
    ).merge(
        customers_geo[["customer_id", "customer_lat", "customer_lng", "customer_state"]],
        on="customer_id",
        how="left",
    )
    items_with_cust["item_dist_km"] = haversine_km(
        items_with_cust["seller_lat"],
        items_with_cust["seller_lng"],
        items_with_cust["customer_lat"],
        items_with_cust["customer_lng"],
    )
    items_with_cust["item_cross_state"] = (
        items_with_cust["seller_state"] != items_with_cust["customer_state"]
    ).astype(int)
    dist_agg = items_with_cust.groupby("order_id", as_index=False).agg(
        max_seller_customer_km=("item_dist_km", "max"),
        min_seller_customer_km=("item_dist_km", "min"),
        any_cross_state=("item_cross_state", "max"),
    )

    # Aggregate payments to order_id level
    pay_agg = payments.groupby("order_id", as_index=False).agg(
        n_payments=("payment_sequential", "count"),
        total_payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        uses_boleto=("payment_type", lambda s: int((s == "boleto").any())),
        uses_voucher=("payment_type", lambda s: int((s == "voucher").any())),
        uses_credit_card=("payment_type", lambda s: int((s == "credit_card").any())),
        uses_debit_card=("payment_type", lambda s: int((s == "debit_card").any())),
    )
    primary_pay = (
        payments.sort_values(["order_id", "payment_value", "payment_sequential"], ascending=[True, False, True])
        .drop_duplicates("order_id", keep="first")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )

    # Assemble base order table (strictly placement cols + ground truth targets)
    base = (
        orders[
            [
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_estimated_delivery_date",
                "order_delivered_customer_date",
            ]
        ]
        .merge(
            customers_geo[
                [
                    "customer_id",
                    "customer_unique_id",
                    "customer_zip_code_prefix",
                    "customer_city",
                    "customer_state",
                    "customer_lat",
                    "customer_lng",
                    "customer_geo_fallback",
                ]
            ],
            on="customer_id",
            how="left",
        )
        .merge(items_agg, on="order_id", how="left")
        .merge(
            primary_item[
                [
                    "order_id",
                    "primary_product_id",
                    "primary_category",
                    "primary_seller_id",
                    "primary_seller_zip_prefix",
                    "primary_seller_city",
                    "primary_seller_state",
                    "primary_seller_lat",
                    "primary_seller_lng",
                    "primary_seller_geo_fallback",
                ]
            ],
            on="order_id",
            how="left",
        )
        .merge(dist_agg, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(primary_pay, on="order_id", how="left")
    )

    # Derived deterministic at-placement fields
    base["promised_days"] = (
        base["order_estimated_delivery_date"] - base["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    base["promised_calendar_days"] = (
        base["order_estimated_delivery_date"].dt.normalize()
        - base["order_purchase_timestamp"].dt.normalize()
    ).dt.days
    base["is_multi_seller"] = (base["n_distinct_sellers"].fillna(0) > 1).astype(int)
    base["freight_ratio"] = base["total_freight"] / np.maximum(base["total_price"], 1.0)
    base["haversine_km"] = haversine_km(
        base["primary_seller_lat"],
        base["primary_seller_lng"],
        base["customer_lat"],
        base["customer_lng"],
    )
    base["same_state"] = (base["primary_seller_state"] == base["customer_state"]).astype(int)
    base["same_city"] = (
        base["primary_seller_city"].fillna("") == base["customer_city"].fillna("")
    ).astype(int)
    base["route_state_pair"] = (
        base["primary_seller_state"].fillna("UNK") + "->" + base["customer_state"].fillna("UNK")
    )
    base["seller_region"] = base["primary_seller_state"].map(STATE_TO_REGION).fillna("UNK")
    base["customer_region"] = base["customer_state"].map(STATE_TO_REGION).fillna("UNK")
    base["route_region_pair"] = base["seller_region"] + "->" + base["customer_region"]

    # Targets (valid only for delivered orders with observed delivery timestamp)
    base["has_valid_target"] = (
        (base["order_status"] == "delivered") & base["order_delivered_customer_date"].notna()
    )
    base["actual_delivery_days"] = np.where(
        base["has_valid_target"],
        (base["order_delivered_customer_date"] - base["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0,
        np.nan,
    )
    base["delay_days"] = base["actual_delivery_days"] - base["promised_days"]
    base["days_past_promised_date"] = np.where(
        base["has_valid_target"],
        (
            base["order_delivered_customer_date"].dt.normalize()
            - base["order_estimated_delivery_date"].dt.normalize()
        ).dt.days,
        np.nan,
    )
    # Primary classification target: delivered strictly after promised calendar date
    base["is_late"] = np.where(
        base["has_valid_target"],
        (
            base["order_delivered_customer_date"].dt.normalize()
            > base["order_estimated_delivery_date"].dt.normalize()
        ).astype(float),
        np.nan,
    )
    # Sensitivity target: timestamp strictly after estimated_delivery_date (00:00:00)
    base["is_late_ts"] = np.where(
        base["has_valid_target"],
        (base["order_delivered_customer_date"] > base["order_estimated_delivery_date"]).astype(float),
        np.nan,
    )

    return base.sort_values("order_purchase_timestamp").reset_index(drop=True), geo_lookup


def assign_chronological_splits(
    df: pd.DataFrame,
    val_start: str = VAL_START_DATE,
    test_start: str = TEST_START_DATE,
) -> pd.DataFrame:
    """Assign strict chronological train / val / test splits and unseen-seller flags."""
    out = df.copy()
    ts = out["order_purchase_timestamp"]
    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)

    out["split"] = np.where(
        ts < val_ts,
        "train",
        np.where(ts < test_ts, "val", "test"),
    )

    # Identify sellers known before val_start and before test_start
    train_sellers = set(out.loc[ts < val_ts, "primary_seller_id"].dropna())
    pre_test_sellers = set(out.loc[ts < test_ts, "primary_seller_id"].dropna())

    # Split-level unseen seller relative to prior split history
    out["is_unseen_seller_split"] = np.where(
        out["split"] == "train",
        False,
        np.where(
            out["split"] == "val",
            ~out["primary_seller_id"].isin(train_sellers),
            ~out["primary_seller_id"].isin(pre_test_sellers),
        ),
    )
    return out
