from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fraud.autoregressive_detector import build_autoregressive_features
from src.fraud.data_loader import download_ticker_data

# Output schema contract (match autoregressive_detector / fraud UI):
# - DatetimeIndex named "Date"
# - columns: Close, is_anomaly, anomaly_score, is_rule_pump, return, vol_zscore_20d

DEFAULT_WINDOW = 20
DEFAULT_D_MODEL = 32
DEFAULT_NHEAD = 4
DEFAULT_N_ENCODER_LAYERS = 2
DEFAULT_DIM_FEEDFORWARD = 128
DEFAULT_STD_WINDOW = 30
DEFAULT_Z_THRESHOLD = 2.5
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "models"
PRETRAINED_MODEL_PATH = MODEL_DIR / "transformer_pretrained.pt"
PRETRAINED_NORM_PATH = MODEL_DIR / "transformer_norm_stats.npz"


@dataclass
class TransformerSummary:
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


def build_transformer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same signal inputs as autoregressive path: log_return from Close + 20d volume z-score.
    """
    if df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    out = build_autoregressive_features(df)
    if out.empty or "Volume" not in out.columns:
        return pd.DataFrame()
    vol_mean_20 = out["Volume"].rolling(20).mean()
    vol_std_20 = out["Volume"].rolling(20).std().replace(0, np.nan)
    out["vol_zscore_20d"] = (out["Volume"] - vol_mean_20) / vol_std_20
    out = out.dropna(subset=["log_return", "vol_zscore_20d"])
    return out


def _make_sequence_windows(
    feats: pd.DataFrame,
    window: int,
) -> Tuple[np.ndarray, List[pd.Timestamp]]:
    """
    Sliding windows of shape (N, window, 2): [log_return, vol_zscore_20d] per day.
    Each window ends on index date feats.index[i] (inclusive).
    """
    if feats.empty or len(feats) < window:
        return np.empty((0, window, 2), dtype=np.float64), []
    lr = feats["log_return"].to_numpy(dtype=np.float64)
    vz = feats["vol_zscore_20d"].to_numpy(dtype=np.float64)
    X_list: List[np.ndarray] = []
    idx_list: List[pd.Timestamp] = []
    for i in range(window - 1, len(feats)):
        block_lr = lr[i - window + 1 : i + 1]
        block_vz = vz[i - window + 1 : i + 1]
        w = np.stack([block_lr, block_vz], axis=-1)  # (window, 2)
        X_list.append(w.astype(np.float64))
        idx_list.append(feats.index[i])
    if not X_list:
        return np.empty((0, window, 2), dtype=np.float64), []
    return np.stack(X_list, axis=0), idx_list


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        seq = x.size(1)
        return x + self.pe[:, :seq, :]


class _TransformerAutoencoder(nn.Module):
    """Small transformer encoder + linear reconstruction of the input sequence."""

    def __init__(
        self,
        in_features: int = 2,
        d_model: int = DEFAULT_D_MODEL,
        nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_N_ENCODER_LAYERS,
        dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_model = d_model
        self.embed = nn.Linear(in_features, d_model)
        self.pos = _PositionalEncoding(d_model, max_len=max_len)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, in_features)
        h = self.embed(x) * math.sqrt(self.d_model)
        h = self.pos(h)
        h = self.encoder(h)
        return self.head(h)


def _standardize_windows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel mean/std over all timesteps in all windows."""
    if X.size == 0:
        return X, np.zeros(2, dtype=np.float64), np.ones(2, dtype=np.float64)
    flat = X.reshape(-1, X.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xn = (X - mean) / std
    return Xn.astype(np.float64), mean.astype(np.float64), std.astype(np.float64)


def _load_pretrained_model(
    d_model: int = DEFAULT_D_MODEL,
    nhead: int = DEFAULT_NHEAD,
    num_layers: int = DEFAULT_N_ENCODER_LAYERS,
    dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
    window: int = DEFAULT_WINDOW,
) -> Tuple[Optional[nn.Module], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load pretrained transformer weights and normalization stats if available.
    Returns (model, mean, std) or (None, None, None) if not found.
    """
    if not PRETRAINED_MODEL_PATH.exists() or not PRETRAINED_NORM_PATH.exists():
        return None, None, None
    try:
        device = torch.device("cpu")
        model = _TransformerAutoencoder(
            in_features=2,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            max_len=max(window + 4, 64),
        ).to(device)
        model.load_state_dict(
            torch.load(PRETRAINED_MODEL_PATH, map_location=device)
        )
        model.eval()
        norm = np.load(PRETRAINED_NORM_PATH)
        mean = norm["mean"].astype(np.float64)
        std = norm["std"].astype(np.float64)
        print("  Loaded pretrained transformer weights.")
        return model, mean, std
    except Exception as e:
        print(f"  Warning: could not load pretrained model — {e}")
        return None, None, None


def _train_autoencoder(
    model: nn.Module,
    X_train: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    verbose: bool = False,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = X_train.shape[0]
    if n == 0:
        return
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    device = next(model.parameters()).device
    bs = max(1, min(batch_size, n))
    for epoch in range(epochs):
        perm = np.random.permutation(n)
        epoch_loss_sum = 0.0
        epoch_batches = 0
        for start in range(0, n, bs):
            batch_idx = perm[start : start + bs]
            xb = torch.tensor(X_train[batch_idx], dtype=torch.float32, device=device)
            pred = model(xb)
            loss = loss_fn(pred, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss_sum += float(loss.detach().item())
            epoch_batches += 1
        if verbose and epoch_batches > 0:
            avg_loss = epoch_loss_sum / epoch_batches
            if (epoch + 1) % 10 == 0:
                print(f"  epoch {epoch + 1}/{epochs}  train_loss={avg_loss:.6f}")


@torch.no_grad()
def _reconstruction_mse(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    x = torch.tensor(X, dtype=torch.float32, device=device)
    recon = model(x)
    mse = ((recon - x) ** 2).mean(dim=(1, 2))
    return mse.detach().cpu().numpy().astype(np.float64)


def score_transformer_anomalies(
    err_df: pd.DataFrame,
    std_window: int = DEFAULT_STD_WINDOW,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> pd.DataFrame:
    if err_df.empty:
        return err_df
    out = err_df.copy()
    err = out["reconstruction_error"].astype(float)

    # Use median and MAD (median absolute deviation) for robust
    # z-scoring — this is resistant to outliers unlike mean/std.
    # Points that are genuinely extreme relative to the typical
    # reconstruction error get flagged.
    median_err = float(err.median())
    mad = float((err - median_err).abs().median())
    if mad < 1e-8:
        mad = float(err.std()) + 1e-8
    # Scale MAD to approximate std (factor 1.4826)
    robust_std = 1.4826 * mad

    out["reconstruction_error_z"] = (err - median_err) / robust_std
    out["reconstruction_error_std"] = robust_std
    # Flag only points more than z_threshold robust-std above median
    out["is_anomaly"] = (
        out["reconstruction_error_z"] >= z_threshold
    ).fillna(False).astype(int)
    out["anomaly_score"] = err
    return out


def summarize_transformer_case(
    *,
    scored_df: pd.DataFrame,
    pump_start: Optional[str] = None,
    pump_end: Optional[str] = None,
) -> Dict[str, Any]:
    if scored_df.empty:
        return TransformerSummary(
            method="transformer_autoencoder",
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
            explanation_text="Insufficient data for transformer autoencoder reconstruction analysis.",
        ).__dict__

    total_points = int(len(scored_df))
    total_anomalies = int(scored_df["is_anomaly"].sum())
    anomaly_ratio = float(total_anomalies / total_points) if total_points > 0 else 0.0
    # Transformer anomaly ratios are naturally higher than other methods.
    # Use relative thresholds calibrated to observed normal baseline
    # behavior (~7-9% on stable stocks with pretrained model).
    # Normal baseline avg = ~0.08, so:
    # low  = below 0.10 (within normal range)
    # medium = 0.10 to 0.20 (elevated above normal)
    # high = above 0.20 (clearly suspicious)
    if anomaly_ratio >= 0.20:
        risk = "high"
    elif anomaly_ratio >= 0.10:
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
    explanation = (
        "Transformer autoencoder baseline flags anomalies from per-window reconstruction MSE, "
        "with rolling z-score thresholding on reconstruction error. "
        f"Windows flagged: {total_anomalies} of {total_points}."
    )
    return TransformerSummary(
        method="transformer_autoencoder",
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


def run_transformer_detector(
    df: pd.DataFrame,
    *,
    window: int = DEFAULT_WINDOW,
    d_model: int = DEFAULT_D_MODEL,
    nhead: int = DEFAULT_NHEAD,
    n_encoder_layers: int = DEFAULT_N_ENCODER_LAYERS,
    dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD,
    std_window: int = DEFAULT_STD_WINDOW,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = 42,
    pump_start: Optional[str] = None,
    pump_end: Optional[str] = None,
    pretrain_tickers: Optional[List[str]] = None,
    pretrain_start: Optional[str] = None,
    pretrain_end: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Per-ticker transformer autoencoder on sliding windows of log returns + vol z-score.
    Returns (scored_df, summary_dict) matching run_autoregressive_detector contract.
    """
    feats = build_transformer_features(df)
    X_raw, idx_list = _make_sequence_windows(feats, window)
    need = window + std_window + 5
    if X_raw.size == 0 or len(idx_list) < need:
        return pd.DataFrame(), summarize_transformer_case(scored_df=pd.DataFrame())

    # Try to load pretrained weights first
    pretrained_model, pretrained_mean, pretrained_std = _load_pretrained_model(
        d_model=d_model,
        nhead=nhead,
        num_layers=n_encoder_layers,
        dim_feedforward=dim_feedforward,
        window=window,
    )

    if pretrained_model is not None:
        # Use pretrained normalization stats and model weights
        # Normalize target ticker data using pretrained stats
        std_safe = np.where(pretrained_std < 1e-8, 1.0, pretrained_std)
        X_norm = (X_raw - pretrained_mean) / std_safe
        X_norm = X_norm.astype(np.float64)
        mean = pretrained_mean
        std = pretrained_std
        model = pretrained_model
    else:
        # Fall back to original per-ticker training
        print("  No pretrained model found, training from scratch...")
        X_norm, mean, std = _standardize_windows(X_raw)
        X_train = X_norm
        if pretrain_tickers:
            _pt_start = pretrain_start or "2018-01-01"
            _pt_end = pretrain_end or "2023-12-31"
            pretrain_windows_list = [X_norm]
            for pt_ticker in pretrain_tickers:
                try:
                    pt_raw = download_ticker_data(pt_ticker, _pt_start, _pt_end)
                    if pt_raw.empty:
                        continue
                    pt_feats = build_transformer_features(pt_raw)
                    if pt_feats.empty or len(pt_feats) < window:
                        continue
                    pt_X_raw, _ = _make_sequence_windows(pt_feats, window)
                    if pt_X_raw.size == 0:
                        continue
                    pt_X_norm = (pt_X_raw - mean) / std
                    pretrain_windows_list.append(pt_X_norm.astype(np.float64))
                except Exception as e:
                    print(f"  Pre-train: skipping {pt_ticker} — {e}")
                    continue
            X_train = np.concatenate(pretrain_windows_list, axis=0)
        model = _TransformerAutoencoder(
            in_features=2,
            d_model=d_model,
            nhead=nhead,
            num_layers=n_encoder_layers,
            dim_feedforward=dim_feedforward,
            max_len=max(window + 4, 64),
        ).to(torch.device("cpu"))
        _train_autoencoder(
            model,
            X_train,
            epochs=epochs,
            batch_size=min(batch_size, len(X_train)),
            lr=lr,
            seed=seed,
            verbose=False,
        )

    errors = _reconstruction_mse(model, X_norm)
    err_series = pd.Series(errors, index=pd.to_datetime(idx_list), name="reconstruction_error")
    err_series.index.name = "Date"

    scored = pd.DataFrame({"reconstruction_error": err_series})
    scored = score_transformer_anomalies(scored, std_window=std_window, z_threshold=z_threshold)
    scored = scored.dropna(subset=["reconstruction_error_z"])

    aligned = feats.reindex(scored.index)
    for col in ("Close", "Open", "High", "Low", "Volume"):
        if col in aligned.columns:
            scored[col] = aligned[col]

    close = pd.to_numeric(aligned["Close"], errors="coerce")
    scored["return"] = close.pct_change()
    if "Volume" in aligned.columns:
        vol_mean_20 = aligned["Volume"].rolling(20).mean()
        vol_std_20 = aligned["Volume"].rolling(20).std().replace(0, np.nan)
        scored["vol_zscore_20d"] = (aligned["Volume"] - vol_mean_20) / vol_std_20
    else:
        scored["vol_zscore_20d"] = np.nan

    PUMP_RETURN_THRESHOLD = 0.4
    PUMP_VOL_Z_THRESHOLD = 3.0
    if "return" in scored.columns and "vol_zscore_20d" in scored.columns:
        scored["is_rule_pump"] = (
            (scored["return"].fillna(-1.0) > PUMP_RETURN_THRESHOLD)
            & (scored["vol_zscore_20d"].fillna(-1.0) > PUMP_VOL_Z_THRESHOLD)
        ).astype(int)
    else:
        scored["is_rule_pump"] = 0

    out = scored[
        ["Close", "is_anomaly", "anomaly_score", "is_rule_pump", "return", "vol_zscore_20d"]
    ].copy()
    out.index = pd.to_datetime(out.index)
    out.index.name = "Date"

    summary = summarize_transformer_case(scored_df=out, pump_start=pump_start, pump_end=pump_end)
    return out, summary


if __name__ == "__main__":
    from src.fraud.data_loader import download_ticker_data

    t = "AAPL"
    raw = download_ticker_data(t, "2023-01-01", "2025-10-31")
    scored_df, summary = run_transformer_detector(raw)
    print("Transformer AE detector self-check")
    print(f"ticker={t} rows={len(raw)} scored_rows={len(scored_df)}")
    print(
        f"total_points={summary.get('total_points')} total_anomalies={summary.get('total_anomalies')} "
        f"anomaly_ratio={summary.get('anomaly_ratio'):.4f}"
    )
