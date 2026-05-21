#!/usr/bin/env python3
"""
Download a pooled price history corpus and train a shared transformer autoencoder.

Saves weights and per-channel normalization stats for optional use by the
fraud detection pipeline (see data/models/).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.fraud.transformer_detector import (  # noqa: E402
    DEFAULT_WINDOW,
    DEFAULT_D_MODEL,
    DEFAULT_NHEAD,
    DEFAULT_N_ENCODER_LAYERS,
    DEFAULT_DIM_FEEDFORWARD,
    _TransformerAutoencoder,
    _make_sequence_windows,
    _standardize_windows,
    _train_autoencoder,
    build_transformer_features,
)
from src.fraud.data_loader import download_ticker_data  # noqa: E402

# Broad market ETFs (very stable, good normal examples)
# Large cap tech (stable growth patterns)
# Financial (stable)
# Consumer defensive (very stable, low volatility)
# Energy/Industrials (moderate volatility)
# Healthcare (stable)
# Utilities (very stable)
# REITs (moderate, income-focused)
PRETRAIN_TICKERS = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "GLD", "TLT", "LQD",
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSMC",
    "JPM", "BAC", "WFC", "GS", "MS", "BLK", "V", "MA",
    "KO", "PEP", "WMT", "PG", "JNJ", "MCD", "MMM", "CL",
    "XOM", "CVX", "CAT", "DE", "HON", "UPS", "FDX",
    "UNH", "ABT", "TMO", "DHR", "MDT",
    "NEE", "DUK", "SO", "D", "AEP",
    "AMT", "PLD", "CCI", "EQIX",
]

START_DATE = "2010-01-01"
END_DATE = "2023-12-31"
EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3
SEED = 42

MODEL_DIR = PROJECT_ROOT / "data" / "models"
MODEL_PATH = MODEL_DIR / "transformer_pretrained.pt"
NORM_PATH = MODEL_DIR / "transformer_norm_stats.npz"
SUMMARY_PATH = MODEL_DIR / "transformer_pretrain_summary.json"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    window = DEFAULT_WINDOW

    raw_blocks: list[np.ndarray] = []
    tickers_ok: list[str] = []
    tickers_failed: list[str] = []

    print(f"Downloading {len(PRETRAIN_TICKERS)} tickers from {START_DATE} to {END_DATE}...")
    for i, sym in enumerate(PRETRAIN_TICKERS, start=1):
        try:
            df = download_ticker_data(sym, START_DATE, END_DATE)
            if df is None or df.empty:
                tickers_failed.append(sym)
                print(f"  [{i}/{len(PRETRAIN_TICKERS)}] {sym}: empty / no data")
                continue
            feats = build_transformer_features(df)
            if feats.empty or len(feats) < window:
                tickers_failed.append(sym)
                print(f"  [{i}/{len(PRETRAIN_TICKERS)}] {sym}: insufficient features")
                continue
            X_raw, _ = _make_sequence_windows(feats, window)
            if X_raw.size == 0:
                tickers_failed.append(sym)
                print(f"  [{i}/{len(PRETRAIN_TICKERS)}] {sym}: no windows")
                continue
            raw_blocks.append(X_raw)
            tickers_ok.append(sym)
            print(f"  [{i}/{len(PRETRAIN_TICKERS)}] {sym}: ok, {len(X_raw)} windows")
        except Exception as e:
            tickers_failed.append(sym)
            print(f"  [{i}/{len(PRETRAIN_TICKERS)}] {sym}: failed — {e}")

    if not raw_blocks:
        raise SystemExit("No ticker produced windows; aborting.")

    X_all = np.concatenate(raw_blocks, axis=0)
    total_windows = int(X_all.shape[0])
    print(f"\nCombined raw windows: {total_windows} (from {len(tickers_ok)} tickers)")

    X_norm, mean, std = _standardize_windows(X_all)
    print(
        f"Standardization: mean={mean.tolist()} std={std.tolist()}"
    )

    device = torch.device("cpu")
    model = _TransformerAutoencoder(
        in_features=2,
        d_model=DEFAULT_D_MODEL,
        nhead=DEFAULT_NHEAD,
        num_layers=DEFAULT_N_ENCODER_LAYERS,
        dim_feedforward=DEFAULT_DIM_FEEDFORWARD,
        max_len=max(window + 4, 64),
    ).to(device)

    print(
        f"\nTraining _TransformerAutoencoder: epochs={EPOCHS}, "
        f"batch_size={BATCH_SIZE}, lr={LR}, n_windows={len(X_norm)}"
    )
    _train_autoencoder(
        model,
        X_norm,
        epochs=EPOCHS,
        batch_size=min(BATCH_SIZE, len(X_norm)),
        lr=LR,
        seed=SEED,
        verbose=True,
    )

    torch.save(model.state_dict(), MODEL_PATH)
    np.savez(NORM_PATH, mean=mean, std=std, window=np.array([window], dtype=np.int64))

    ts = datetime.now(timezone.utc).isoformat()
    summary = {
        "total_tickers": len(PRETRAIN_TICKERS),
        "total_windows": total_windows,
        "training_epochs": EPOCHS,
        "tickers_used": tickers_ok,
        "tickers_failed": tickers_failed,
        "timestamp": ts,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved model weights: {MODEL_PATH}")
    print(f"Saved norm stats:   {NORM_PATH}")
    print(f"Saved summary:      {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
