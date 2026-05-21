import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from typing import Dict, Optional

def evaluate_fraud_detection(
    y_true: pd.Series, 
    y_pred_binary: pd.Series, 
    y_scores: Optional[pd.Series] = None
) -> Dict[str, float]:
    """
    Evaluate anomaly detection performance against labeled data.
    
    Args:
        y_true: Ground truth labels (1 = anomaly, 0 = normal).
                Note: Standard sklearn usually uses -1 for outlier, 1 for inlier.
                We should normalize inputs to 1=anomaly for this function.
        y_pred_binary: Predicted labels (1 = anomaly, 0 = normal).
        y_scores: Continuous anomaly scores (optional, for AUC).
        
    Returns:
        Dictionary of metrics: Precision, Recall, F1, AUC.
    """
    # Compute precision, recall, f1
    # average='binary' assumes '1' is the positive class (anomaly)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred_binary, average='binary', zero_division=0
    )
    
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
    
    if y_scores is not None:
        try:
            metrics["auc"] = roc_auc_score(y_true, y_scores)
        except ValueError:
            metrics["auc"] = 0.0
            
    return metrics

def plot_anomalies(
    price_data: pd.DataFrame, 
    anomalies: pd.Series, 
    ticker: str = "Unknown"
):
    """
    Generate a simple plot of price history with anomalies marked.
    
    Args:
        price_data: DataFrame with index (Date) and 'Close' column.
        anomalies: Boolean Series or Binary Series where 1/True = anomaly.
        ticker: Ticker symbol for title.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not installed.")
        return

    plt.figure(figsize=(12, 6))
    plt.plot(price_data.index, price_data['Close'], label='Close Price', alpha=0.6)
    
    # Filter anomalies
    anomaly_dates = price_data.index[anomalies == 1]
    anomaly_prices = price_data.loc[anomaly_dates]['Close']
    
    plt.scatter(anomaly_dates, anomaly_prices, color='red', label='Anomaly', s=20, zorder=5)
    
    plt.title(f"Price History & Anomalies: {ticker}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save or show? For a library function, usually show or return fig.
    # We'll just show for now, but in a non-interactive env this might do nothing.
    # plt.show()
    print(f"Plot generated for {ticker} with {len(anomaly_dates)} anomalies.")
