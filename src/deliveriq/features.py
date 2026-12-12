"""Strictly causal, zero-leakage feature engineering pipeline for DeliverIQ."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Brazilian national holidays (2016-2019) known ahead of order placement
BR_HOLIDAYS = np.array(
    [
        # 2016
        "2016-01-01", "2016-02-08", "2016-02-09", "2016-03-25", "2016-04-21",
        "2016-05-01", "2016-05-26", "2016-09-07", "2016-10-12", "2016-11-02",
        "2016-11-15", "2016-12-25",
        # 2017
        "2017-01-01", "2017-02-27", "2017-02-28", "2017-04-14", "2017-04-21",
        "2017-05-01", "2017-06-15", "2017-09-07", "2017-10-12", "2017-11-02",
        "2017-11-15", "2017-12-25",
        # 2018
        "2018-01-01", "2018-02-12", "2018-02-13", "2018-03-30", "2018-04-21",
        "2018-05-01", "2018-05-31", "2018-09-07", "2018-10-12", "2018-11-02",
        "2018-11-15", "2018-12-25",
        # 2019
        "2019-01-01", "2019-03-04", "2019-03-05", "2019-04-19", "2019-04-21",
        "2019-05-01", "2019-06-20", "2019-09-07", "2019-10-12", "2019-11-02",
        "2019-11-15", "2019-12-25",
    ],
    dtype="datetime64[D]",
)

# Neutral cold-start priors before first resolved orders accumulate
PRIOR_LATE_RATE = 0.06
PRIOR_DELIVERY_DAYS = 12.0
PRIOR_DELAY_DAYS = -10.0

DAY_SEC = 86400
SEC_7D = 7 * DAY_SEC
SEC_14D = 14 * DAY_SEC
SEC_30D = 30 * DAY_SEC

NUMERIC_FEATURES: List[str] = [
    # Promised SLA & calendar features
    "promised_days",
    "promised_calendar_days",
    "promised_business_days",
    "promised_weekend_holiday_days",
    "promised_log_days",
    "promised_is_tight",
    "promised_dayofweek",
    "purchase_hour",
    "purchase_dayofweek",
    "purchase_is_weekend",
    "purchase_day_of_month",
    "purchase_month",
    "is_black_friday_window",
    "is_christmas_rush",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    # Geography & logistics route
    "haversine_km",
    "log_haversine_km",
    "max_seller_customer_km",
    "min_seller_customer_km",
    "lat_diff_abs",
    "lng_diff_abs",
    "manhattan_deg",
    "primary_seller_lat",
    "primary_seller_lng",
    "customer_lat",
    "customer_lng",
    "same_state",
    "same_city",
    "any_cross_state",
    "same_cep_prefix1",
    "same_cep_prefix2",
    "customer_cep_prefix1",
    "seller_cep_prefix1",
    "promised_days_per_100km",
    # Order basket, value, weight & physical size
    "n_items",
    "n_distinct_products",
    "n_distinct_sellers",
    "n_distinct_categories",
    "is_multi_seller",
    "total_price",
    "total_freight",
    "log_total_price",
    "log_total_freight",
    "max_item_price",
    "mean_item_price",
    "max_item_freight",
    "freight_ratio",
    "freight_per_kg",
    "freight_per_km",
    "total_weight_g",
    "max_weight_g",
    "log_total_weight_g",
    "total_volume_cm3",
    "max_volume_cm3",
    "log_total_volume_cm3",
    "total_billable_weight_g",
    "max_dim_cm",
    "max_sum_dims_cm",
    "is_oversize_correios",
    "is_heavy_package",
    "mean_photos_qty",
    "mean_desc_length",
    "mean_name_length",
    "has_missing_product_meta",
    # Payment structure at placement
    "n_payments",
    "total_payment_value",
    "max_installments",
    "uses_boleto",
    "uses_voucher",
    "uses_credit_card",
    "uses_debit_card",
    "boleto_x_tight_promise",
    # Strictly causal placement-time workload & cold-start status
    "seller_prior_orders",
    "seller_orders_7d",
    "seller_orders_30d",
    "seller_days_since_first_order",
    "seller_is_cold_start",
    "customer_prior_orders",
    "platform_orders_7d",
    # Strictly causal resolved-outcome historical signals
    "global_recent14d_late_rate",
    "global_recent14d_mean_days",
    "global_recent30d_late_rate",
    "global_recent30d_mean_days",
    "seller_resolved_count",
    "seller_hist_late_rate",
    "seller_hist_mean_days",
    "seller_hist_mean_delay",
    "seller_recent30d_late_rate",
    "route_resolved_count",
    "route_hist_late_rate",
    "route_hist_mean_days",
    "route_recent30d_late_rate",
    "route_recent30d_mean_days",
    "dest_state_recent30d_late_rate",
    "dest_state_recent30d_mean_days",
    "origin_state_recent30d_late_rate",
    "category_hist_late_rate",
    "category_hist_mean_days",
    # Causal expectation gap features
    "promised_vs_route_hist_gap",
    "promised_vs_seller_hist_gap",
    "promised_vs_route_recent30d_gap",
]

CATEGORICAL_FEATURES: List[str] = [
    "customer_state",
    "primary_seller_state",
    "seller_region",
    "customer_region",
    "route_region_pair",
    "route_state_pair",
    "primary_category",
    "primary_payment_type",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _to_epoch_sec(series: pd.Series) -> np.ndarray:
    """Convert datetime64 series (any resolution) to integer epoch seconds."""
    return (series - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.int64)


def _zip_first_digit(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(-1).astype(int)
    # Brazilian 5-digit zip prefixes are integers 1000..99999 -> zero-pad to 5 chars
    return np.where(vals >= 0, (vals // 10000).clip(0, 9), -1)


def _zip_two_digits(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(-1).astype(int)
    return np.where(vals >= 0, (vals // 1000).clip(0, 99), -1)


def add_static_placement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic at-order-placement features with zero post-placement leakage."""
    out = df.copy()
    ts = pd.to_datetime(out["order_purchase_timestamp"])
    est = pd.to_datetime(out["order_estimated_delivery_date"])

    # Business days between purchase date and estimated date using Brazilian holidays
    start_d = ts.to_numpy(dtype="datetime64[D]")
    end_d = est.to_numpy(dtype="datetime64[D]")
    # Ensure end_d >= start_d for busday_count
    safe_end = np.maximum(start_d, end_d)
    bus_days = np.busday_count(start_d, safe_end, holidays=BR_HOLIDAYS)
    cal_days = np.maximum(0, (safe_end - start_d).astype(np.int64))

    out["promised_calendar_days"] = cal_days.astype(float)
    out["promised_business_days"] = bus_days.astype(float)
    out["promised_weekend_holiday_days"] = (cal_days - bus_days).astype(float)
    out["promised_log_days"] = np.log1p(np.maximum(out["promised_days"], 0.0))
    out["promised_is_tight"] = (out["promised_days"] < 14.0).astype(float)
    out["promised_dayofweek"] = est.dt.day_of_week.astype(float)

    out["purchase_hour"] = ts.dt.hour.astype(float)
    out["purchase_dayofweek"] = ts.dt.day_of_week.astype(float)
    out["purchase_is_weekend"] = (ts.dt.day_of_week >= 5).astype(float)
    out["purchase_day_of_month"] = ts.dt.day.astype(float)
    out["purchase_month"] = ts.dt.month.astype(float)

    # Known seasonal e-commerce peaks in Brazil
    mmdd = ts.dt.month * 100 + ts.dt.day
    out["is_black_friday_window"] = ((mmdd >= 1120) & (mmdd <= 1130)).astype(float)
    out["is_christmas_rush"] = ((mmdd >= 1210) & (mmdd <= 1224)).astype(float)

    doy = ts.dt.day_of_year.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * out["purchase_hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["purchase_hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["purchase_dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["purchase_dayofweek"] / 7.0)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Geography & CEP features
    out["log_haversine_km"] = np.log1p(np.maximum(out["haversine_km"].fillna(0.0), 0.0))
    out["lat_diff_abs"] = (out["customer_lat"] - out["primary_seller_lat"]).abs()
    out["lng_diff_abs"] = (out["customer_lng"] - out["primary_seller_lng"]).abs()
    out["manhattan_deg"] = out["lat_diff_abs"] + out["lng_diff_abs"]

    c_cep1 = _zip_first_digit(out["customer_zip_code_prefix"])
    s_cep1 = _zip_first_digit(out["primary_seller_zip_prefix"])
    c_cep2 = _zip_two_digits(out["customer_zip_code_prefix"])
    s_cep2 = _zip_two_digits(out["primary_seller_zip_prefix"])
    out["customer_cep_prefix1"] = c_cep1.astype(float)
    out["seller_cep_prefix1"] = s_cep1.astype(float)
    out["same_cep_prefix1"] = ((c_cep1 >= 0) & (c_cep1 == s_cep1)).astype(float)
    out["same_cep_prefix2"] = ((c_cep2 >= 0) & (c_cep2 == s_cep2)).astype(float)
    out["promised_days_per_100km"] = out["promised_days"] / np.maximum(
        out["haversine_km"].fillna(50.0) / 100.0, 0.5
    )

    # Basket, weight & size features
    out["log_total_price"] = np.log1p(np.maximum(out["total_price"].fillna(0.0), 0.0))
    out["log_total_freight"] = np.log1p(np.maximum(out["total_freight"].fillna(0.0), 0.0))
    out["log_total_weight_g"] = np.log1p(np.maximum(out["total_weight_g"].fillna(0.0), 0.0))
    out["log_total_volume_cm3"] = np.log1p(np.maximum(out["total_volume_cm3"].fillna(0.0), 0.0))
    out["freight_per_kg"] = out["total_freight"] / np.maximum(
        out["total_weight_g"].fillna(500.0) / 1000.0, 0.1
    )
    out["freight_per_km"] = out["total_freight"] / np.maximum(
        out["haversine_km"].fillna(50.0), 10.0
    )
    out["is_oversize_correios"] = (
        (out["max_dim_cm"].fillna(0.0) > 70.0) | (out["max_sum_dims_cm"].fillna(0.0) > 200.0)
    ).astype(float)
    out["is_heavy_package"] = (
        (out["max_weight_g"].fillna(0.0) >= 10000.0)
        | (out["total_weight_g"].fillna(0.0) >= 30000.0)
    ).astype(float)
    out["boleto_x_tight_promise"] = (
        out["uses_boleto"].fillna(0.0) * out["promised_is_tight"]
    )

    # Fill missing categorical strings cleanly
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("missing").astype(str)

    return out


@dataclass
class _EntityStats:
    count: int = 0
    sum_late: float = 0.0
    sum_days: float = 0.0
    sum_delay: float = 0.0


@dataclass
class _SlidingStats:
    window_sec: int
    events: Deque[Tuple[int, float, float, float]] = field(default_factory=deque)
    sum_late: float = 0.0
    sum_days: float = 0.0
    sum_delay: float = 0.0

    def add(self, ts: int, late: float, days: float, delay: float) -> None:
        self.events.append((ts, late, days, delay))
        self.sum_late += late
        self.sum_days += days
        self.sum_delay += delay

    def prune(self, now_ts: int) -> None:
        cutoff = now_ts - self.window_sec
        while self.events and self.events[0][0] < cutoff:
            _, l, d, dl = self.events.popleft()
            self.sum_late -= l
            self.sum_days -= d
            self.sum_delay -= dl

    @property
    def count(self) -> int:
        return len(self.events)


def _make_sliding_14d() -> _SlidingStats:
    return _SlidingStats(SEC_14D)


def _make_sliding_30d() -> _SlidingStats:
    return _SlidingStats(SEC_30D)


def _make_entity_stats_dd() -> Dict[str, _EntityStats]:
    return defaultdict(_EntityStats)


def _make_sliding_30d_dd() -> Dict[str, _SlidingStats]:
    return defaultdict(_make_sliding_30d)


def _make_deque_dd() -> Dict[str, Deque[int]]:
    return defaultdict(deque)


def _make_int_dd() -> Dict[str, int]:
    return defaultdict(int)


@dataclass
class CausalHistoryState:
    """Point-in-time snapshot of causal placement and resolved-outcome histories."""

    last_ts: int = 0
    global_cum: _EntityStats = field(default_factory=_EntityStats)
    global_14d: _SlidingStats = field(default_factory=_make_sliding_14d)
    global_30d: _SlidingStats = field(default_factory=_make_sliding_30d)

    seller_cum: Dict[str, _EntityStats] = field(default_factory=_make_entity_stats_dd)
    seller_30d: Dict[str, _SlidingStats] = field(default_factory=_make_sliding_30d_dd)
    route_cum: Dict[str, _EntityStats] = field(default_factory=_make_entity_stats_dd)
    route_30d: Dict[str, _SlidingStats] = field(default_factory=_make_sliding_30d_dd)
    dest_state_30d: Dict[str, _SlidingStats] = field(default_factory=_make_sliding_30d_dd)
    origin_state_30d: Dict[str, _SlidingStats] = field(default_factory=_make_sliding_30d_dd)
    category_cum: Dict[str, _EntityStats] = field(default_factory=_make_entity_stats_dd)

    # Placement-only workload queues
    seller_place_times_30d: Dict[str, Deque[int]] = field(default_factory=_make_deque_dd)
    seller_total_placed: Dict[str, int] = field(default_factory=_make_int_dd)
    seller_first_placed_ts: Dict[str, int] = field(default_factory=dict)
    customer_total_placed: Dict[str, int] = field(default_factory=_make_int_dd)
    platform_place_times_7d: Deque[int] = field(default_factory=deque)

    def _global_priors(self, now_ts: int) -> Tuple[float, float, float]:
        # Smooth toward domain prior only when very few global orders have resolved
        m_g = 20.0
        n = self.global_cum.count
        g_late = (self.global_cum.sum_late + m_g * PRIOR_LATE_RATE) / (n + m_g)
        g_days = (self.global_cum.sum_days + m_g * PRIOR_DELIVERY_DAYS) / (n + m_g)
        g_delay = (self.global_cum.sum_delay + m_g * PRIOR_DELAY_DAYS) / (n + m_g)
        return g_late, g_days, g_delay

    def query_order(
        self,
        now_ts: int,
        seller_id: str,
        customer_unique_id: str,
        route_state_pair: str,
        customer_state: str,
        seller_state: str,
        primary_category: str,
        promised_days: float,
    ) -> Dict[str, float]:
        """Read causal state for an order placed at `now_ts` without mutating history."""
        g_late, g_days, g_delay = self._global_priors(now_ts)

        # Global sliding windows
        self.global_14d.prune(now_ts)
        self.global_30d.prune(now_ts)
        g14_n = self.global_14d.count
        g30_n = self.global_30d.count
        g14_late = (self.global_14d.sum_late + 20.0 * g_late) / (g14_n + 20.0)
        g14_days = (self.global_14d.sum_days + 20.0 * g_days) / (g14_n + 20.0)
        g30_late = (self.global_30d.sum_late + 20.0 * g_late) / (g30_n + 20.0)
        g30_days = (self.global_30d.sum_days + 20.0 * g_days) / (g30_n + 20.0)

        # Placement-only workload features
        s_q = self.seller_place_times_30d.get(seller_id)
        if s_q is not None:
            cutoff_30 = now_ts - SEC_30D
            while s_q and s_q[0] < cutoff_30:
                s_q.popleft()
            cutoff_7 = now_ts - SEC_7D
            s_7d = 0
            for t in reversed(s_q):
                if t >= cutoff_7:
                    s_7d += 1
                else:
                    break
            s_30d = len(s_q)
        else:
            s_7d = 0
            s_30d = 0

        s_prior = self.seller_total_placed.get(seller_id, 0)
        first_ts = self.seller_first_placed_ts.get(seller_id)
        s_tenure = max(0.0, (now_ts - first_ts) / DAY_SEC) if first_ts is not None else 0.0
        c_prior = self.customer_total_placed.get(customer_unique_id, 0)

        cutoff_p7 = now_ts - SEC_7D
        while self.platform_place_times_7d and self.platform_place_times_7d[0] < cutoff_p7:
            self.platform_place_times_7d.popleft()
        plat_7d = len(self.platform_place_times_7d)

        # Seller resolved stats (m-estimate Empirical Bayes smoothing)
        sc = self.seller_cum.get(seller_id)
        s_res_n = sc.count if sc else 0
        s_hist_late = ((sc.sum_late if sc else 0.0) + 10.0 * g30_late) / (s_res_n + 10.0)
        s_hist_days = ((sc.sum_days if sc else 0.0) + 10.0 * g30_days) / (s_res_n + 10.0)
        s_hist_delay = ((sc.sum_delay if sc else 0.0) + 10.0 * g_delay) / (s_res_n + 10.0)

        s30 = self.seller_30d.get(seller_id)
        if s30 is not None:
            s30.prune(now_ts)
            s30_n = s30.count
            s30_late = (s30.sum_late + 5.0 * s_hist_late) / (s30_n + 5.0)
        else:
            s30_late = s_hist_late

        # Route resolved stats
        rc = self.route_cum.get(route_state_pair)
        r_res_n = rc.count if rc else 0
        r_hist_late = ((rc.sum_late if rc else 0.0) + 20.0 * g30_late) / (r_res_n + 20.0)
        r_hist_days = ((rc.sum_days if rc else 0.0) + 20.0 * g30_days) / (r_res_n + 20.0)

        r30 = self.route_30d.get(route_state_pair)
        if r30 is not None:
            r30.prune(now_ts)
            r30_n = r30.count
            r30_late = (r30.sum_late + 10.0 * r_hist_late) / (r30_n + 10.0)
            r30_days = (r30.sum_days + 10.0 * r_hist_days) / (r30_n + 10.0)
        else:
            r30_late = r_hist_late
            r30_days = r_hist_days

        # State 30d recent stats
        ds = self.dest_state_30d.get(customer_state)
        if ds is not None:
            ds.prune(now_ts)
            ds_late = (ds.sum_late + 20.0 * g30_late) / (ds.count + 20.0)
            ds_days = (ds.sum_days + 20.0 * g30_days) / (ds.count + 20.0)
        else:
            ds_late = g30_late
            ds_days = g30_days

        os_ = self.origin_state_30d.get(seller_state)
        if os_ is not None:
            os_.prune(now_ts)
            os_late = (os_.sum_late + 20.0 * g30_late) / (os_.count + 20.0)
        else:
            os_late = g30_late

        # Category resolved stats
        cc = self.category_cum.get(primary_category)
        c_res_n = cc.count if cc else 0
        c_hist_late = ((cc.sum_late if cc else 0.0) + 20.0 * g_late) / (c_res_n + 20.0)
        c_hist_days = ((cc.sum_days if cc else 0.0) + 20.0 * g_days) / (c_res_n + 20.0)

        return {
            "seller_prior_orders": float(s_prior),
            "seller_orders_7d": float(s_7d),
            "seller_orders_30d": float(s_30d),
            "seller_days_since_first_order": float(s_tenure),
            "seller_is_cold_start": float(s_prior == 0),
            "customer_prior_orders": float(c_prior),
            "platform_orders_7d": float(plat_7d),
            "global_recent14d_late_rate": float(g14_late),
            "global_recent14d_mean_days": float(g14_days),
            "global_recent30d_late_rate": float(g30_late),
            "global_recent30d_mean_days": float(g30_days),
            "seller_resolved_count": float(s_res_n),
            "seller_hist_late_rate": float(s_hist_late),
            "seller_hist_mean_days": float(s_hist_days),
            "seller_hist_mean_delay": float(s_hist_delay),
            "seller_recent30d_late_rate": float(s30_late),
            "route_resolved_count": float(r_res_n),
            "route_hist_late_rate": float(r_hist_late),
            "route_hist_mean_days": float(r_hist_days),
            "route_recent30d_late_rate": float(r30_late),
            "route_recent30d_mean_days": float(r30_days),
            "dest_state_recent30d_late_rate": float(ds_late),
            "dest_state_recent30d_mean_days": float(ds_days),
            "origin_state_recent30d_late_rate": float(os_late),
            "category_hist_late_rate": float(c_hist_late),
            "category_hist_mean_days": float(c_hist_days),
            "promised_vs_route_hist_gap": float(promised_days - r_hist_days),
            "promised_vs_seller_hist_gap": float(promised_days - s_hist_days),
            "promised_vs_route_recent30d_gap": float(promised_days - r30_days),
        }

    def record_placement(self, ts: int, seller_id: str, customer_unique_id: str) -> None:
        self.last_ts = max(self.last_ts, ts)
        if seller_id != "missing":
            self.seller_total_placed[seller_id] += 1
            if seller_id not in self.seller_first_placed_ts:
                self.seller_first_placed_ts[seller_id] = ts
            self.seller_place_times_30d[seller_id].append(ts)
        if customer_unique_id != "missing":
            self.customer_total_placed[customer_unique_id] += 1
        self.platform_place_times_7d.append(ts)

    def record_resolution(
        self,
        res_ts: int,
        seller_id: str,
        route_state_pair: str,
        customer_state: str,
        seller_state: str,
        primary_category: str,
        late: float,
        days: float,
        delay: float,
    ) -> None:
        self.global_cum.count += 1
        self.global_cum.sum_late += late
        self.global_cum.sum_days += days
        self.global_cum.sum_delay += delay
        self.global_14d.add(res_ts, late, days, delay)
        self.global_30d.add(res_ts, late, days, delay)

        if seller_id != "missing":
            sc = self.seller_cum[seller_id]
            sc.count += 1
            sc.sum_late += late
            sc.sum_days += days
            sc.sum_delay += delay
            self.seller_30d[seller_id].add(res_ts, late, days, delay)

        rc = self.route_cum[route_state_pair]
        rc.count += 1
        rc.sum_late += late
        rc.sum_days += days
        rc.sum_delay += delay
        self.route_30d[route_state_pair].add(res_ts, late, days, delay)

        self.dest_state_30d[customer_state].add(res_ts, late, days, delay)
        self.origin_state_30d[seller_state].add(res_ts, late, days, delay)

        cc = self.category_cum[primary_category]
        cc.count += 1
        cc.sum_late += late
        cc.sum_days += days
        cc.sum_delay += delay


def build_causal_features(
    all_orders_base: pd.DataFrame,
    return_state_at_ts: pd.Timestamp | None = None,
) -> Tuple[pd.DataFrame, CausalHistoryState]:
    """
    Build strictly causal features across all placed orders without future leakage.

    - Placement workload counters ingest all placed orders ordered by `order_purchase_timestamp`.
    - Historical delivery outcomes only enter history once `order_delivered_customer_date < t_current`.
    - Simultaneous purchase timestamps are batched before updating placement counters.
    """
    df = add_static_placement_features(all_orders_base)
    df = df.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    # Prepare resolved deliveries sorted strictly by order_delivered_customer_date
    res_df = df[df["has_valid_target"]].copy()
    res_df = res_df.sort_values(["order_delivered_customer_date", "order_id"]).reset_index(drop=True)
    res_ts_arr = _to_epoch_sec(res_df["order_delivered_customer_date"])
    res_seller = res_df["primary_seller_id"].fillna("missing").astype(str).to_numpy()
    res_route = res_df["route_state_pair"].fillna("missing").astype(str).to_numpy()
    res_cstate = res_df["customer_state"].fillna("missing").astype(str).to_numpy()
    res_sstate = res_df["primary_seller_state"].fillna("missing").astype(str).to_numpy()
    res_cat = res_df["primary_category"].fillna("missing").astype(str).to_numpy()
    res_late = res_df["is_late"].to_numpy(dtype=float)
    res_days = res_df["actual_delivery_days"].to_numpy(dtype=float)
    res_delay = res_df["delay_days"].to_numpy(dtype=float)

    # Placement arrays
    n = len(df)
    p_ts_arr = _to_epoch_sec(df["order_purchase_timestamp"])
    p_seller = df["primary_seller_id"].fillna("missing").astype(str).to_numpy()
    p_cust = df["customer_unique_id"].fillna("missing").astype(str).to_numpy()
    p_route = df["route_state_pair"].fillna("missing").astype(str).to_numpy()
    p_cstate = df["customer_state"].fillna("missing").astype(str).to_numpy()
    p_sstate = df["primary_seller_state"].fillna("missing").astype(str).to_numpy()
    p_cat = df["primary_category"].fillna("missing").astype(str).to_numpy()
    p_prom = df["promised_days"].to_numpy(dtype=float)

    state = CausalHistoryState()
    snapshot_state: CausalHistoryState | None = None
    snapshot_sec = (
        int((pd.Timestamp(return_state_at_ts) - pd.Timestamp("1970-01-01")).total_seconds())
        if return_state_at_ts is not None
        else None
    )

    records: List[Dict[str, float]] = [None] * n  # type: ignore[list-item]
    res_ptr = 0
    n_res = len(res_df)
    i = 0

    while i < n:
        cur_ts = int(p_ts_arr[i])
        if snapshot_sec is not None and snapshot_state is None and cur_ts >= snapshot_sec:
            import copy
            # Advance resolutions strictly before snapshot_sec before cloning
            while res_ptr < n_res and int(res_ts_arr[res_ptr]) < snapshot_sec:
                state.record_resolution(
                    int(res_ts_arr[res_ptr]),
                    res_seller[res_ptr],
                    res_route[res_ptr],
                    res_cstate[res_ptr],
                    res_sstate[res_ptr],
                    res_cat[res_ptr],
                    float(res_late[res_ptr]),
                    float(res_days[res_ptr]),
                    float(res_delay[res_ptr]),
                )
                res_ptr += 1
            snapshot_state = copy.deepcopy(state)

        # Advance resolved outcomes strictly before cur_ts
        while res_ptr < n_res and int(res_ts_arr[res_ptr]) < cur_ts:
            state.record_resolution(
                int(res_ts_arr[res_ptr]),
                res_seller[res_ptr],
                res_route[res_ptr],
                res_cstate[res_ptr],
                res_sstate[res_ptr],
                res_cat[res_ptr],
                float(res_late[res_ptr]),
                float(res_days[res_ptr]),
                float(res_delay[res_ptr]),
            )
            res_ptr += 1

        # Group simultaneous purchase timestamps so they cannot leak into each other
        j = i
        while j < n and int(p_ts_arr[j]) == cur_ts:
            records[j] = state.query_order(
                cur_ts,
                p_seller[j],
                p_cust[j],
                p_route[j],
                p_cstate[j],
                p_sstate[j],
                p_cat[j],
                float(p_prom[j]),
            )
            j += 1

        for k in range(i, j):
            state.record_placement(cur_ts, p_seller[k], p_cust[k])

        i = j

    # Flush remaining resolutions if no early snapshot was taken
    if snapshot_state is None:
        while res_ptr < n_res:
            state.record_resolution(
                int(res_ts_arr[res_ptr]),
                res_seller[res_ptr],
                res_route[res_ptr],
                res_cstate[res_ptr],
                res_sstate[res_ptr],
                res_cat[res_ptr],
                float(res_late[res_ptr]),
                float(res_days[res_ptr]),
                float(res_delay[res_ptr]),
            )
            res_ptr += 1
        snapshot_state = state

    causal_df = pd.DataFrame.from_records(records)
    out = pd.concat([df.reset_index(drop=True), causal_df], axis=1)
    return out, snapshot_state


def make_linear_preprocessor() -> ColumnTransformer:
    """Preprocessor for linear classical models (median impute + scale + OHE)."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=25,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_tree_preprocessor() -> ColumnTransformer:
    """Preprocessor for tree models (median/preserve + OrdinalEncoder with unknown=-1)."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
