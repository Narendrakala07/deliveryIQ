"""Evaluation metrics, calibration, operational prioritization, and unseen-seller slices."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from deliveriq.config import BUDGET_SWEEP_FRACTIONS, DAILY_ORDERS_ASSUMED


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find probability threshold maximizing F1 on validation predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    thresholds = np.linspace(0.05, 0.80, 76)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


def top_k_metrics(y_true: np.ndarray, scores: np.ndarray, budget_frac: float) -> Dict[str, float]:
    """Evaluate ranking prioritization metrics for investigating top `budget_frac` of orders."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    if n == 0:
        return {}
    k = max(1, int(np.round(budget_frac * n)))
    # Break exact score ties uniformly at random with fixed seed to prevent chronological bias
    tie_rng = np.random.default_rng(42)
    order = np.lexsort((tie_rng.random(n), -scores))
    selected = order[:k]
    hits = int(y_true[selected].sum())
    total_positives = int(y_true.sum())
    base_rate = total_positives / n if n > 0 else 0.0

    prec = hits / k
    rec = hits / total_positives if total_positives > 0 else 0.0
    lift = prec / base_rate if base_rate > 0 else 0.0
    oracle_hits = min(k, total_positives)
    oracle_rec = oracle_hits / total_positives if total_positives > 0 else 0.0
    norm_rec = rec / oracle_rec if oracle_rec > 0 else 0.0
    slots_10k = budget_frac * DAILY_ORDERS_ASSUMED
    expected_hits_10k = prec * slots_10k

    return {
        "budget_frac": float(budget_frac),
        "n_orders": int(n),
        "n_investigated": int(k),
        "n_total_late": int(total_positives),
        "hits": hits,
        "base_late_rate": float(base_rate),
        "precision_at_k": float(prec),
        "recall_at_k": float(rec),
        "lift_at_k": float(lift),
        "oracle_precision_at_k": float(oracle_hits / k),
        "oracle_recall_at_k": float(oracle_rec),
        "normalized_recall_at_k": float(norm_rec),
        "expected_hits_per_10k": float(expected_hits_10k),
    }


def evaluate_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    budget_frac: float = 0.05,
) -> Dict[str, float]:
    """Compute comprehensive probabilistic, thresholded, and operational ranking metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")

    topk = top_k_metrics(y_true, y_prob, budget_frac=budget_frac)
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision_thr": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_thr": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision_at_5pct": topk["precision_at_k"],
        "recall_at_5pct": topk["recall_at_k"],
        "lift_at_5pct": topk["lift_at_k"],
        "norm_recall_at_5pct": topk["normalized_recall_at_k"],
        "expected_hits_per_10k": topk["expected_hits_per_10k"],
    }


def evaluate_regressor(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics on continuous delivery duration (days)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mdae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "within_3d": float((abs_err <= 3.0).mean()),
        "within_5d": float((abs_err <= 5.0).mean()),
        "p90_abs_err": float(np.quantile(abs_err, 0.90)),
    }


def evaluate_budget_sweep(
    y_true: np.ndarray,
    scores_by_strategy: Dict[str, np.ndarray],
    budgets: Iterable[float] = BUDGET_SWEEP_FRACTIONS,
) -> pd.DataFrame:
    """Sweep investigation capacity fractions across competing scoring strategies."""
    rows: List[Dict[str, float | str]] = []
    for strategy, scores in scores_by_strategy.items():
        for b in budgets:
            m = top_k_metrics(y_true, scores, budget_frac=b)
            m["strategy"] = strategy
            rows.append(m)
    return pd.DataFrame(rows)


def evaluate_daily_batch_simulation(
    dates: pd.Series,
    y_true: np.ndarray,
    scores_by_strategy: Dict[str, np.ndarray],
    budget_frac: float = 0.05,
) -> pd.DataFrame:
    """
    Simulate realistic day-by-day order triage where each day's investigation capacity
    is capped at `budget_frac` of that day's incoming orders (default 5% = 500/10,000).
    """
    day_series = pd.to_datetime(dates).dt.normalize()
    y_arr = np.asarray(y_true, dtype=int)
    total_pos = int(y_arr.sum())
    n_total = len(y_arr)
    base_rate = total_pos / n_total

    # Precompute row indices per day
    day_groups = pd.Series(np.arange(n_total)).groupby(day_series.values).groups
    tie_rng = np.random.default_rng(42)
    global_tie = tie_rng.random(n_total)

    rows = []
    for strategy, scores in scores_by_strategy.items():
        s_arr = np.asarray(scores, dtype=float)
        investigated_total = 0
        hits_total = 0
        for _, idx in day_groups.items():
            idx_arr = np.asarray(list(idx), dtype=int)
            k_day = max(1, int(np.round(budget_frac * len(idx_arr))))
            k_day = min(k_day, len(idx_arr))
            day_scores = s_arr[idx_arr]
            top_local = np.lexsort((global_tie[idx_arr], -day_scores))[:k_day]
            chosen = idx_arr[top_local]
            investigated_total += k_day
            hits_total += int(y_arr[chosen].sum())

        prec = hits_total / investigated_total if investigated_total > 0 else 0.0
        rec = hits_total / total_pos if total_pos > 0 else 0.0
        lift = prec / base_rate if base_rate > 0 else 0.0
        rows.append(
            {
                "strategy": strategy,
                "n_days": len(day_groups),
                "total_orders": n_total,
                "investigated_total": investigated_total,
                "effective_budget_frac": investigated_total / n_total,
                "hits_total": hits_total,
                "total_late": total_pos,
                "daily_precision_at_5pct": prec,
                "daily_recall_at_5pct": rec,
                "daily_lift_at_5pct": lift,
                "expected_hits_per_10k": prec * budget_frac * DAILY_ORDERS_ASSUMED,
            }
        )
    return pd.DataFrame(rows).sort_values("daily_precision_at_5pct", ascending=False)
