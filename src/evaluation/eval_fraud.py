import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict
from pathlib import Path

def evaluate_ticker_anomalies(df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute simple evaluation metrics comparing anomalies to the pump window.

    Args:
        df: DataFrame with 'is_anomaly' and 'is_pump_window'.

    Returns:
        Dictionary of metrics.
    """
    if 'is_anomaly' not in df.columns or 'is_pump_window' not in df.columns:
        return {}

    total_anomalies = df['is_anomaly'].sum()
    total_pump_days = df['is_pump_window'].sum()
    
    # Intersection: Anomaly AND inside Pump Window
    true_positives = df[(df['is_anomaly'] == 1) & (df['is_pump_window'] == 1)].shape[0]

    # Metric 1: Precision-like -> What % of our flags are inside the known window?
    precision_proxy = (true_positives / total_anomalies) if total_anomalies > 0 else 0.0

    # Metric 2: Recall-like -> What % of the pump window did we flag?
    recall_proxy = (true_positives / total_pump_days) if total_pump_days > 0 else 0.0

    return {
        "total_anomalies": int(total_anomalies),
        "anomalies_in_window": int(true_positives),
        "precision_proxy": round(precision_proxy, 4),
        "recall_proxy": round(recall_proxy, 4)
    }

def plot_fraud_case(df: pd.DataFrame, ticker: str, save_path: str = None) -> None:
    """
    Plot Close price, mark anomalies, and shade the pump window.

    Args:
        df: DataFrame with 'Close', 'is_anomaly', 'is_pump_window'.
        ticker: Ticker symbol.
        save_path: Optional path to save the PNG.
    """
    plt.figure(figsize=(14, 7))
    
    # Plot Price
    plt.plot(df.index, df['Close'], label='Close Price', color='blue', alpha=0.6, linewidth=1)

    # Highlight Anomalies
    anomalies = df[df['is_anomaly'] == 1]
    plt.scatter(anomalies.index, anomalies['Close'], color='red', s=20, label='Anomaly Flag', zorder=5)

    # Shade Pump Windows
    # We find contiguous regions where is_pump_window == 1
    # Simple approach: just use fill_between
    if 'is_pump_window' in df.columns:
        # Create a boolean series for fill_between
        # We need to handle the y-limits to shade the whole background
        y_min, y_max = plt.ylim()
        # Re-set ylim after getting current limits so shading works properly
        # But usually fill_between works with x-axis values
        
        # A trick to shade only specific x-regions is using axvspan, 
        # but since we have a time series mask, fill_between is easier if we map 1 to y_max
        # Better visual: just shade the background for those dates
        pump_dates = df[df['is_pump_window'] == 1].index
        if not pump_dates.empty:
            # Find contiguous groups
            # This is a bit complex to do perfectly in one line, so we iterate
            pass # Skipping complex logic, using a simpler scatter or span
            
            # Alternative: Plot a faint colored line or use fill_between with transform
            plt.fill_between(df.index, df['Close'].min(), df['Close'].max(), 
                             where=df['is_pump_window']==1, 
                             color='yellow', alpha=0.2, label='Labeled Pump Window')

    plt.title(f"Fraud Detection: {ticker}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        # Ensure directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
        plt.close()
    else:
        plt.show()

