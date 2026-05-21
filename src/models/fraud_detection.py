import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Optional

class FraudDetector:
    """
    Detects anomalies in price/volume data using Isolation Forest and statistical baselines.
    """

    def __init__(self, contamination: float = 0.01):
        """
        Args:
            contamination: Expected proportion of outliers in the dataset.
        """
        self.contamination = contamination
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_fitted = False

    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the Isolation Forest model.
        
        Args:
            X: DataFrame with features (e.g., 'daily_return', 'volume_zscore').
               Note: Should handle missing values before passing here.
        """

        X_clean = X.select_dtypes(include=[np.number]).dropna()
        if X_clean.empty:
            print("Warning: Empty or invalid training data for FraudDetector.")
            return

        self.model.fit(X_clean)
        self.is_fitted = True

    def score(self, X: pd.DataFrame) -> pd.Series:
        """
        Calculate anomaly scores. Lower scores mean more anomalous (standard IF behavior),
        but we return 'decision_function' where negative = outlier.
        
        Returns:
            Series of anomaly scores.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring.")
            
        X_clean = X.select_dtypes(include=[np.number]).fillna(0) # Simple imputation for inference
        
        scores = self.model.decision_function(X_clean)
        return pd.Series(scores, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predict anomalies (1 = normal, -1 = anomaly).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
            
        X_clean = X.select_dtypes(include=[np.number]).fillna(0)
        preds = self.model.predict(X_clean)
        return pd.Series(preds, index=X.index)

def zscore_anomaly_flags(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Baseline method: Flag data points where Z-score > threshold.
    
    Args:
        series: Time series data (e.g., daily returns).
        threshold: Z-score threshold (default 3.0).
        
    Returns:
        Boolean Series (True = Anomaly).
    """
    if series.empty:
        return pd.Series(dtype=bool)
        
    mean = series.mean()
    std = series.std()
    
    if std == 0:
        return pd.Series([False] * len(series), index=series.index)
        
    z_scores = (series - mean) / std
    return z_scores.abs() > threshold

# TODO: Add function to compute volume shocks (e.g., volume / rolling_avg_volume).
