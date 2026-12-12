"""Model helpers, categorical alignment, calibration, and hybrid risk scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from deliveriq.features import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def fit_category_vocab(train_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Extract sorted known categories from training split only."""
    vocab: Dict[str, List[str]] = {}
    for col in CATEGORICAL_FEATURES:
        cats = sorted(train_df[col].fillna("missing").astype(str).unique().tolist())
        vocab[col] = cats
    return vocab


def prepare_native_cat_df(df: pd.DataFrame, vocab: Dict[str, List[str]]) -> pd.DataFrame:
    """Prepare DataFrame with aligned pandas Categorical dtypes for LightGBM/XGBoost."""
    out = df[ALL_MODEL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    for col in CATEGORICAL_FEATURES:
        s = out[col].fillna("missing").astype(str)
        out[col] = pd.Categorical(s, categories=vocab[col])
    return out


def prepare_catboost_df(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare DataFrame with string categoricals and float32 numerics for CatBoost."""
    out = df[ALL_MODEL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("missing").astype(str)
    return out


@dataclass
class PlattCalibrator:
    """1D logistic calibration on logit-transformed predicted probabilities."""

    calibrator: LogisticRegression

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    @classmethod
    def fit(cls, raw_prob: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(cls._to_logit(raw_prob), np.asarray(y_true, dtype=int))
        return cls(calibrator=lr)

    def predict(self, raw_prob: np.ndarray) -> np.ndarray:
        return self.calibrator.predict_proba(self._to_logit(raw_prob))[:, 1]


def cross_fit_platt_oof(raw_prob: np.ndarray, y_true: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold Platt probabilities on validation set for unbiased calibration check."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros_like(raw_prob, dtype=float)
    y_arr = np.asarray(y_true, dtype=int)
    for tr_idx, va_idx in skf.split(raw_prob, y_arr):
        cal = PlattCalibrator.fit(raw_prob[tr_idx], y_arr[tr_idx])
        oof[va_idx] = cal.predict(raw_prob[va_idx])
    return oof


def compute_hybrid_risk_score(
    p_late: np.ndarray,
    pred_days: np.ndarray,
    promised_days: np.ndarray,
    weight_reg: float = 0.0,
    scale_days: float = 4.0,
) -> np.ndarray:
    """
    Combine calibrated late probability with predicted excess delay margin:
        score = (1 - w) * P(late) + w * sigmoid((pred_days - promised_days) / scale_days)
    """
    excess = np.asarray(pred_days, dtype=float) - np.asarray(promised_days, dtype=float)
    z = np.clip(excess / scale_days, -20.0, 20.0)
    margin_prob = 1.0 / (1.0 + np.exp(-z))
    return (1.0 - weight_reg) * np.asarray(p_late, dtype=float) + weight_reg * margin_prob


def compute_linear_shap_grouped(
    model: LogisticRegression,
    lin_prep: Any,
    X_lin: Any,
    bg_mean: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute exact interventional LinearSHAP values grouped back to original feature names
    (summing one-hot categorical dummy contributions per parent categorical column).
    """
    X_dense = X_lin.toarray() if hasattr(X_lin, "toarray") else np.asarray(X_lin, dtype=float)
    coefs = model.coef_[0] if model.coef_.ndim == 2 else model.coef_
    ref = np.zeros(len(coefs), dtype=float) if bg_mean is None else np.asarray(bg_mean, dtype=float).ravel()
    raw_shap = (X_dense - ref) * coefs

    out_names = list(lin_prep.get_feature_names_out())
    grouped = np.zeros((X_dense.shape[0], len(ALL_MODEL_FEATURES)), dtype=float)
    feat_to_idx = {f: i for i, f in enumerate(ALL_MODEL_FEATURES)}

    for col_idx, full_name in enumerate(out_names):
        if full_name.startswith("num__"):
            parent = full_name[len("num__") :]
        elif full_name.startswith("cat__"):
            parent = next(
                (c for c in CATEGORICAL_FEATURES if full_name.startswith(f"cat__{c}_")),
                None,
            )
        else:
            parent = None
        if parent is not None and parent in feat_to_idx:
            grouped[:, feat_to_idx[parent]] += raw_shap[:, col_idx]

    return grouped, list(ALL_MODEL_FEATURES)
