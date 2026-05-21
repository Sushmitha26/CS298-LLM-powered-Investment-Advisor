import yfinance as yf
import pandas as pd
from typing import Optional, List

def load_price_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch OHLCV data for a specific ticker and date range using yfinance.

    Args:
        ticker: The stock symbol (e.g., 'AAPL').
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).

    Returns:
        DataFrame with columns: Open, High, Low, Close, Adj Close, Volume, daily_return.
    """
    try:
        # yfinance download
        df = yf.download(ticker, start=start, end=end, progress=False)
        
        if df.empty:
            print(f"Warning: No price data found for {ticker}")
            return pd.DataFrame()

        # Ensure flat index if multi-index is returned (sometimes yf does this)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        # Compute Daily Return
        # We use 'Adj Close' for returns to account for splits/dividends if available, else 'Close'
        price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
        df['daily_return'] = df[price_col].pct_change()
        
        # Fill NaN in daily_return (first row) with 0 or drop
        df['daily_return'] = df['daily_return'].fillna(0.0)
        
        return df
        
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()

def load_prices_for_tickers(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Batch fetch price history for multiple tickers.
    
    Args:
        tickers: List of ticker symbols.
        start: Start date.
        end: End date.
        
    Returns:
        DataFrame with MultiIndex (Ticker, Date) or similar structure, 
        or a concatenated DataFrame.
        For Phase 1, we might simply loop or use yf.download's batch feature.
    """
    # TODO: Implement batch downloading if needed for performance.
    # For now, simplistic loop is safer for clarity.
    all_data = []
    for t in tickers:
        df = load_price_history(t, start, end)
        if not df.empty:
            df['ticker'] = t
            all_data.append(df)
            
    if all_data:
        return pd.concat(all_data)
    return pd.DataFrame()
