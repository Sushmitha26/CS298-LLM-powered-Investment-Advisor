import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def train_detect_anomalies(
    features: pd.DataFrame, 
    model_type: str = "isolation_forest", 
    contamination: float = 0.05
) -> pd.DataFrame:
    """
    Train an unsupervised anomaly detection model and flag anomalies.

    For IsolationForest, we now compute binary flags using a Z-score threshold 
    on the raw anomaly scores, rather than relying on the contamination parameter.

    Args:
        features: DataFrame containing feature columns.
        model_type: "isolation_forest", "dbscan", or "one_class_svm".
        contamination: Used for OneClassSVM. Ignored for IsolationForest binary labeling.

    Returns:
        DataFrame with original features plus 'anomaly_score' and 'is_anomaly'.
    """
    # Select numeric feature columns only (exclude OHLCV if we only want engineered features)
    feature_cols = [c for c in features.columns if 'zscore' in c or 'hl_range' in c or 'return' == c]
    
    if not feature_cols:
        X = features.select_dtypes(include=[np.number])
    else:
        X = features[feature_cols]

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if model_type == "isolation_forest":
        # We use a small contamination to init the model, but we won't use its binary output.
        model = IsolationForest(contamination=0.02, random_state=42)
        model.fit(X_scaled)
        
        # decision_function: average anomaly score of X of the base classifiers.
        # The anomaly score of an input sample is computed as the mean anomaly score of the trees in the forest.
        # The measure of normality of an observation given a tree is the depth of the leaf containing this observation.
        # Decision function: Higher = More Normal (closer to 0 or positive).
        # We invert this so Higher = More Anomalous.
        raw_scores = model.decision_function(X_scaled)
        anomaly_scores = -raw_scores
        
        # Z-score thresholding
        score_mean = anomaly_scores.mean()
        score_std = anomaly_scores.std()
        
        if score_std > 0:
            z_scores = (anomaly_scores - score_mean) / score_std
            # Define anomaly where Z > 2.5 (tunable)
            is_anomaly = np.where(z_scores > 2.5, 1, 0)
        else:
            is_anomaly = np.zeros(len(anomaly_scores), dtype=int)
            
        preds = is_anomaly # Use our calculated flags
        scores = anomaly_scores # Use our inverted scores

    elif model_type == "one_class_svm":
        # Keep original logic for OCSVM for now
        model = OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")
        preds = model.fit_predict(X_scaled)
        # Convert {-1, 1} -> {1, 0}
        is_anomaly = np.where(preds == -1, 1, 0)
        # Decision function: distance to separating hyperplane.
        scores = model.decision_function(X_scaled)
        # OCSVM scores: negative = outlier. Invert for consistency if needed, but keeping raw for now.
        
    elif model_type == "dbscan":
        # DBSCAN on standardized features; points labeled -1 are treated as anomalies.
        # Parameters are intentionally conservative for a baseline comparison setting.
        model = DBSCAN(eps=1.2, min_samples=8)
        cluster_labels = model.fit_predict(X_scaled)
        # DBSCAN anomaly convention: -1 = noise (outlier).
        is_anomaly = np.where(cluster_labels == -1, 1, 0)
        preds = cluster_labels
        # Lightweight score proxy for UI/tooltips; 1=anomaly, 0=non-anomaly.
        scores = is_anomaly.astype(float)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    results = features.copy()
    results['anomaly_score'] = scores
    
    if model_type == "isolation_forest":
        results['is_anomaly'] = is_anomaly
    elif model_type == "dbscan":
        results['is_anomaly'] = is_anomaly
        results['cluster_label'] = preds
    else:
        results['is_anomaly'] = np.where(preds == -1, 1, 0)

    return results
