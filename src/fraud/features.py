import pandas as pd
import numpy as np

def compute_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features for pump-and-dump detection.

    Features:
    - Daily Return
    - Rolling Volume Z-Score (5d, 20d)
    - Rolling Return Z-Score (5d, 20d)
    - Normalized High-Low Range

    Args:
        df: DataFrame with OHLCV data.

    Returns:
        DataFrame with original columns + new features, NaNs dropped.
    """
    df = df.copy()

    # 1. Daily Return
    # Using 'Close' or 'Adj Close' if available, but for simplicity we use 'Close' here
    # assuming the data cleaning step standardized columns.
    df['return'] = df['Close'].pct_change()

    # 2. Rolling Volume Z-Scores
    for window in [5, 20]:
        roll_mean = df['Volume'].rolling(window=window).mean()
        roll_std = df['Volume'].rolling(window=window).std()
        # Avoid division by zero
        roll_std = roll_std.replace(0, np.nan) 
        
        df[f'vol_zscore_{window}d'] = (df['Volume'] - roll_mean) / roll_std

    # 3. Rolling Return Z-Scores
    for window in [5, 20]:
        roll_mean = df['return'].rolling(window=window).mean()
        roll_std = df['return'].rolling(window=window).std()
        roll_std = roll_std.replace(0, np.nan)
        
        df[f'ret_zscore_{window}d'] = (df['return'] - roll_mean) / roll_std

    # 4. Normalized High-Low Range (volatility proxy)
    # (High - Low) / Close
    df['hl_range_norm'] = (df['High'] - df['Low']) / df['Close']

    # Drop NaNs created by rolling windows
    df_clean = df.dropna()

    return df_clean

