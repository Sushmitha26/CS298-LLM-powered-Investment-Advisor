from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Output schema contract for fraud plotting in UI:
# - DatetimeIndex named "Date"
# - columns: Close, is_anomaly, anomaly_score, is_rule_pump, return, vol_zscore_20d
# Existing UI renders Altair from `result.anomalies_df.reset_index()` and expects `Date`.

DEFAULT_AR_LAGS = 10
DEFAULT_TRAIN_WINDOW = 120
DEFAULT_RESIDUAL_STD_WINDOW = 30
DEFAULT_Z_THRESHOLD = 3.0
DEFAULT_MODERATE_RESIDUAL_Z = 2.0
DEFAULT_VOLUME_SHOCK_Z = 2.0


@dataclass
class AutoregressiveSummary:
    method: str
    total_points: int
    total_anomalies: int
    anomaly_ratio: float
    anomaly_risk_label: str
    anomaly_confidence: str
    in_pump_window_count: Optional[int]
    precision_window: Optional[float]
    recall_window: Optional[float]
    predicted_case_type: str
    status: str
    status_reason: str
    explanation_text: str


def build_autoregressive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build autoregressive features from Close prices.
    """
    if df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    close = pd.to_numeric(out["Close"], errors="coerce")
    out["log_return"] = np.log(close / close.shift(1))
    out = out.dropna(subset=["log_return"])
    return out


def make_sliding_windows(
    df: pd.DataFrame,
    lookback: int = DEFAULT_AR_LAGS,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """
    Build lagged log-return windows for one-step-ahead prediction.
    X_t = [r_{t-1}, r_{t-2}, ..., r_{t-lookback}]
    y_t = r_t
    """
    if df.empty or "log_return" not in df.columns or len(df) <= lookback:
        return np.empty((0, lookback)), np.empty((0,)), []

    returns = df["log_return"].to_numpy(dtype=float)
    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    idx_list: List[pd.Timestamp] = []
    for i in range(lookback, len(df)):
        lag_block = returns[i - lookback : i]
        # Reverse so newest lag is first feature.
        X_list.append(lag_block[::-1].copy())
        y_list.append(float(returns[i]))
        idx_list.append(df.index[i])
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=float), idx_list


def fit_predict_autoregressive(
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
) -> np.ndarray:
    """
    Fit a simple linear autoregressive model and predict next-day return.
    """
    if train_X.size == 0 or train_y.size == 0 or test_X.size == 0:
        return np.array([])
    model = LinearRegression()
    model.fit(train_X, train_y)
    return model.predict(test_X)


def score_autoregressive_anomalies(
    pred_df: pd.DataFrame,
    std_window: int = DEFAULT_RESIDUAL_STD_WINDOW,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    moderate_residual_z: float = DEFAULT_MODERATE_RESIDUAL_Z,
    volume_shock_z: float = DEFAULT_VOLUME_SHOCK_Z,
) -> pd.DataFrame:
    """
    Score residual anomalies by rolling standardized residual z-score.
    """
    if pred_df.empty:
        return pred_df
    out = pred_df.copy()
    out["residual"] = out["actual_return"] - out["predicted_return"]
    out["residual_abs"] = out["residual"].abs()
    rolling_std = out["residual"].rolling(std_window).std().replace(0, np.nan)
    out["residual_std"] = rolling_std
    out["residual_z"] = out["residual_abs"] / rolling_std
    out["volume_shock"] = out["vol_zscore_20d"].abs()
    out["residual_only_flag"] = (out["residual_z"] >= z_threshold).fillna(False).astype(int)
    out["residual_plus_volume_flag"] = (
        (out["residual_z"] >= moderate_residual_z) & (out["volume_shock"] >= volume_shock_z)
    ).fillna(False).astype(int)
    out["combined_anomaly_score"] = out["residual_z"] + 0.35 * out["volume_shock"]
    out["residual_threshold"] = z_threshold
    out["is_anomaly"] = ((out["residual_only_flag"] == 1) | (out["residual_plus_volume_flag"] == 1)).astype(int)
    out["anomaly_score"] = out["residual_abs"]
    out["anomaly_trigger"] = np.where(
        out["residual_only_flag"] == 1,
        "residual_z_high",
        np.where(out["residual_plus_volume_flag"] == 1, "residual_z_plus_volume", "none"),
    )
    return out


def summarize_autoregressive_case(
    *,
    scored_df: pd.DataFrame,
    pump_start: Optional[str] = None,
    pump_end: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a compact summary object compatible with current fraud pipeline style.
    """
    if scored_df.empty:
        return AutoregressiveSummary(
            method="autoregressive",
            total_points=0,
            total_anomalies=0,
            anomaly_ratio=0.0,
            anomaly_risk_label="low",
            anomaly_confidence="low",
            in_pump_window_count=None,
            precision_window=None,
            recall_window=None,
            predicted_case_type="normal",
            status="no_data",
            status_reason="features_empty",
            explanation_text="Insufficient data for autoregressive residual analysis.",
        ).__dict__

    total_points = int(len(scored_df))
    total_anomalies = int(scored_df["is_anomaly"].sum())
    anomaly_ratio = float(total_anomalies / total_points) if total_points > 0 else 0.0
    if anomaly_ratio >= 0.10:
        risk = "high"
    elif anomaly_ratio >= 0.05:
        risk = "medium"
    else:
        risk = "low"
    if total_points >= 120:
        confidence = "high"
    elif total_points >= 60:
        confidence = "medium"
    else:
        confidence = "low"

    in_window = None
    precision = None
    recall = None
    if pump_start and pump_end:
        mask = (scored_df.index >= pump_start) & (scored_df.index <= pump_end)
        pump_days = int(mask.sum())
        anomalies_in_window = int(scored_df.loc[mask, "is_anomaly"].sum())
        in_window = anomalies_in_window
        if total_anomalies > 0:
            precision = float(anomalies_in_window / total_anomalies)
        if pump_days > 0:
            recall = float(anomalies_in_window / pump_days)

    predicted_case_type = "suspicious" if risk in {"medium", "high"} else "normal"
    residual_only_count = int((scored_df.get("residual_only_flag", 0) == 1).sum())
    residual_plus_volume_count = int((scored_df.get("residual_plus_volume_flag", 0) == 1).sum())
    explanation = (
        "Autoregressive baseline flags anomalies from one-step return residuals, with volume-shock confirmation "
        "for moderate residual spikes. "
        f"Residual-only flags: {residual_only_count}; residual+volume confirmed flags: {residual_plus_volume_count}."
    )
    return AutoregressiveSummary(
        method="autoregressive",
        total_points=total_points,
        total_anomalies=total_anomalies,
        anomaly_ratio=anomaly_ratio,
        anomaly_risk_label=risk,
        anomaly_confidence=confidence,
        in_pump_window_count=in_window,
        precision_window=precision,
        recall_window=recall,
        predicted_case_type=predicted_case_type,
        status="success",
        status_reason="success",
        explanation_text=explanation,
    ).__dict__


def run_autoregressive_detector(
    df: pd.DataFrame,
    *,
    lookback: int = DEFAULT_AR_LAGS,
    train_window: int = DEFAULT_TRAIN_WINDOW,
    residual_std_window: int = DEFAULT_RESIDUAL_STD_WINDOW,
    anomaly_z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    End-to-end rolling autoregressive anomaly pipeline.
    Returns scored frame and summary.
    """
    feats = build_autoregressive_features(df)
    X, y, idx = make_sliding_windows(feats, lookback=lookback)
    if X.size == 0 or y.size == 0 or len(X) <= train_window:
        return pd.DataFrame(), summarize_autoregressive_case(scored_df=pd.DataFrame())

    preds: List[float] = []
    actuals: List[float] = []
    out_idx: List[pd.Timestamp] = []
    for i in range(train_window, len(X)):
        train_X = X[i - train_window : i]
        train_y = y[i - train_window : i]
        test_X = X[i : i + 1]
        pred = fit_predict_autoregressive(train_X, train_y, test_X)
        if pred.size == 0:
            continue
        preds.append(float(pred[0]))
        actuals.append(float(y[i]))
        out_idx.append(idx[i])

    if not preds:
        return pd.DataFrame(), summarize_autoregressive_case(scored_df=pd.DataFrame())

    scored = pd.DataFrame(
        {
            "actual_return": np.asarray(actuals, dtype=float),
            "predicted_return": np.asarray(preds, dtype=float),
        },
        index=pd.to_datetime(out_idx),
    )
    scored.index.name = "Date"

    # Reattach columns needed by existing downstream rule-based pump flag logic.
    aligned = feats.reindex(scored.index)
    for col in ["log_return", "Open", "High", "Low", "Close", "Volume"]:
        if col in aligned.columns:
            scored[col] = aligned[col]
    # Existing service pump-flag rule expects `return` + `vol_zscore_20d`.
    scored["return"] = scored["actual_return"]
    if "Volume" in aligned.columns:
        vol_mean_20 = aligned["Volume"].rolling(20).mean()
        vol_std_20 = aligned["Volume"].rolling(20).std().replace(0, np.nan)
        scored["vol_zscore_20d"] = (aligned["Volume"] - vol_mean_20) / vol_std_20
    else:
        scored["vol_zscore_20d"] = np.nan

    scored = score_autoregressive_anomalies(
        scored,
        std_window=residual_std_window,
        z_threshold=anomaly_z_threshold,
    )
    # Drop early rows where residual z-score isn't defined yet.
    scored = scored.dropna(subset=["residual_z"])
    scored.index = pd.to_datetime(scored.index)
    scored.index.name = "Date"
    summary = summarize_autoregressive_case(scored_df=scored)
    return scored, summary


if __name__ == "__main__":
    from src.fraud.data_loader import download_ticker_data

    ticker = "AAPL"
    start = "2023-01-01"
    end = "2025-10-31"
    raw = download_ticker_data(ticker, start, end)
    scored_df, summary = run_autoregressive_detector(raw)
    print("Autoregressive detector self-check")
    print(f"ticker={ticker} rows={len(raw)} scored_rows={len(scored_df)}")
    print(
        f"total_points={summary.get('total_points')} total_anomalies={summary.get('total_anomalies')} "
        f"anomaly_ratio={summary.get('anomaly_ratio'):.4f}"
    )
