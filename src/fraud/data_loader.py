import yfinance as yf
import pandas as pd
from pathlib import Path
import os


REQUIRED_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize yfinance output columns to stable OHLCV names.
    Handles MultiIndex and alternate adjusted-close naming.
    """
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    rename_map = {
        "Adj Close": "Close",
        "adjclose": "Close",
    }
    out = out.rename(columns=rename_map)
    return out


def download_ticker_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download daily OHLCV data for a ticker from yfinance.

    Args:
        ticker: Ticker symbol (e.g. 'JAMN').
        start: Start date 'YYYY-MM-DD'.
        end: End date 'YYYY-MM-DD'.

    Returns:
        DataFrame with Open, High, Low, Close, Volume.
    """
    print(f"Downloading {ticker} from {start} to {end}...")
    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        df = _normalize_ohlcv_columns(df)
    except Exception as e:
        print(f"Download exception for {ticker}: {e}")
        out = pd.DataFrame()
        out.attrs["status_reason"] = "download_failed"
        return out

    if df.empty:
        print(f"Warning: No data found for {ticker}")
        out = pd.DataFrame()
        out.attrs["status_reason"] = "empty_download"
        return out

    # Basic cleaning
    df = clean_data(df)
    if df.empty:
        print(f"Warning: Data became empty after cleaning for {ticker}")
        df.attrs["status_reason"] = "preprocessing_empty"
        return df

    missing_required = [c for c in REQUIRED_OHLCV_COLUMNS if c not in df.columns]
    if missing_required:
        print(f"Warning: Missing required columns for {ticker}: {missing_required}")
        out = pd.DataFrame()
        out.attrs["status_reason"] = "preprocessing_empty"
        return out

    df.attrs["status_reason"] = "success"
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the DataFrame: drop NaNs, ensure numeric types, sort by index.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    out = df.copy()

    # Deduplicate columns first (yfinance can return duplicate labels in some cases).
    if out.columns.duplicated().any():
        dup_names = list(pd.Index(out.columns[out.columns.duplicated()]).unique())
        print(f"Detected duplicate columns during cleaning; keeping first occurrence: {dup_names}")
        out = out.loc[:, ~out.columns.duplicated()].copy()

    # Ensure numeric columns
    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in cols:
        if col not in out.columns:
            continue
        series_or_frame = out[col]
        # Guard against accidental 2-D selection if duplicate labels slipped through.
        if isinstance(series_or_frame, pd.DataFrame):
            if series_or_frame.shape[1] == 0:
                continue
            series = series_or_frame.iloc[:, 0]
            out[col] = pd.to_numeric(series, errors='coerce')
        elif isinstance(series_or_frame, pd.Series):
            out[col] = pd.to_numeric(series_or_frame, errors='coerce')

    out = out.dropna()
    out = out.sort_index()
    return out

def save_raw_data(df: pd.DataFrame, ticker: str, output_dir: str = "data/processed/fraud") -> None:
    """
    Save the cleaned DataFrame to CSV.

    Args:
        df: Cleaned DataFrame.
        ticker: Ticker symbol.
        output_dir: Directory to save the CSV.
    """
    if df.empty:
        return
        
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    
    file_path = path / f"{ticker}.csv"
    df.to_csv(file_path)
    print(f"Saved cleaned data to {file_path}")

