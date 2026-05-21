import pandas as pd
from typing import List, Tuple

def get_pump_windows(ticker: str) -> List[Tuple[str, str]]:
    """
    Return a list of (start_date, end_date) strings for known pump windows.
    Dates are approximate based on SEC/DOJ complaints.

    Args:
        ticker: Ticker symbol.

    Returns:
        List of (start, end) tuples.
    """
    windows = {
        "JAMN": [
            ("2011-02-01", "2011-05-31") # Approximate main pump phase
        ],
        "MINE": [
            ("2020-05-01", "2021-02-28") # High activity period mentioned in allegations
        ],
        "CLEU": [
            ("2024-11-15", "2025-01-31") # DOJ ramp-and-dump approximate window
        ]
    }
    return windows.get(ticker.upper(), [])

def add_pump_labels(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Add a binary 'is_pump_window' column to the DataFrame.

    Args:
        df: DataFrame with a DatetimeIndex.
        ticker: Ticker symbol.

    Returns:
        DataFrame with 'is_pump_window' column (1 if date is inside a pump window, 0 otherwise).
    """
    df = df.copy()
    df['is_pump_window'] = 0
    
    windows = get_pump_windows(ticker)
    
    for start, end in windows:
        # Create a boolean mask for the date range
        mask = (df.index >= start) & (df.index <= end)
        df.loc[mask, 'is_pump_window'] = 1
        
    return df

