from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
from pathlib import Path
import os

from src.fraud.data_loader import download_ticker_data, save_raw_data
from src.fraud.features import compute_fraud_features
from src.fraud.models import train_detect_anomalies
from src.fraud.labels import add_pump_labels
from src.fraud.autoregressive_detector import run_autoregressive_detector
from src.fraud.transformer_detector import run_transformer_detector

AUTOREGRESSIVE_CACHE_SCHEMA_VERSION = 2
TRANSFORMER_CACHE_SCHEMA_VERSION = 1

@dataclass
class FraudResult:
    ticker: str
    start: str
    end: str
    detection_method: str
    total_points: int
    total_anomalies: int
    anomaly_ratio: float
    anomalies_df: pd.DataFrame
    pump_start: Optional[str] = None
    pump_end: Optional[str] = None
    in_pump_window_count: Optional[int] = None
    precision_window: Optional[float] = None
    recall_window: Optional[float] = None
    summary: Optional["FraudAnomalySummary"] = None
    status_reason: str = "success"


@dataclass(frozen=True)
class FraudAnomalySummary:
    """
    Reusable anomaly-risk summary object for UI and future assistant integration.
    """

    ticker: str
    start_date: str
    end_date: str
    detection_method: str
    total_points: int
    total_anomalies: int
    anomaly_ratio: float
    rule_based_flag_count: int
    in_pump_window_count: Optional[int]
    precision_window: Optional[float]
    recall_window: Optional[float]
    anomaly_risk_label: str
    anomaly_confidence: str
    top_warning_reasons: List[str]
    interpretation_text: str


def _attach_summary(result: FraudResult, summary: Optional[FraudAnomalySummary]) -> FraudResult:
    """
    Compatibility helper: always attach ``summary`` even if an older FraudResult
    class shape is somehow loaded in-process.
    """
    try:
        result.summary = summary  # type: ignore[attr-defined]
    except Exception:
        pass
    return result


def _anomaly_severity(anomaly_ratio: float, total_anomalies: int) -> str:
    """How strong anomaly activity is, independent of pump-like evidence."""
    # Calibrated to avoid over-weighting long sample lengths where total anomalies
    # can be non-trivial despite a modest anomaly ratio.
    if anomaly_ratio >= 0.14 or (anomaly_ratio >= 0.08 and total_anomalies >= 24):
        return "very_high"
    if anomaly_ratio >= 0.08 or (anomaly_ratio >= 0.05 and total_anomalies >= 18):
        return "high"
    if anomaly_ratio >= 0.045 or (anomaly_ratio >= 0.03 and total_anomalies >= 12):
        return "medium"
    return "low"


def _pump_like_evidence(
    rule_flag_count: int,
    in_pump_window_count: Optional[int],
    precision_window: Optional[float],
    recall_window: Optional[float],
) -> str:
    """Strength of direct pump-like evidence from rule flags and window concentration."""
    if (
        rule_flag_count >= 2
        and (
            (precision_window is not None and precision_window >= 0.30)
            or (recall_window is not None and recall_window >= 0.35)
            or (in_pump_window_count is not None and in_pump_window_count >= 4)
        )
    ):
        return "strong"
    if rule_flag_count >= 1:
        return "moderate"
    if (
        (precision_window is not None and precision_window >= 0.40)
        or (recall_window is not None and recall_window >= 0.45)
        or (in_pump_window_count is not None and in_pump_window_count >= 5)
    ):
        return "moderate"
    return "weak"


def _derive_risk_label(
    anomaly_ratio: float,
    total_anomalies: int,
    rule_flag_count: int,
    in_pump_window_count: Optional[int],
    precision_window: Optional[float],
    recall_window: Optional[float],
) -> tuple[str, str]:
    """
    Heuristic risk label: low / medium / high.

    We deliberately separate generic anomaly intensity (volatility/noise) from
    direct pump-like evidence so noisy small-caps do not get over-labeled as high.

    Returns:
        (risk_label, risk_debug_reason)
    """
    severity = _anomaly_severity(anomaly_ratio, total_anomalies)
    pump_signal = _pump_like_evidence(rule_flag_count, in_pump_window_count, precision_window, recall_window)
    has_window = (
        precision_window is not None
        or recall_window is not None
        or in_pump_window_count is not None
    )

    # High risk requires direct pump-like evidence, not just high volatility.
    if pump_signal == "strong":
        return "high", f"pump_like_evidence={pump_signal}, anomaly_severity={severity}"

    # Strong rule/window overlap can elevate medium -> high when anomaly pressure is not trivial.
    if (
        rule_flag_count >= 2
        and (
            (precision_window is not None and precision_window >= 0.45)
            or (recall_window is not None and recall_window >= 0.40)
            or (in_pump_window_count is not None and in_pump_window_count >= 6)
        )
        and severity in {"medium", "high", "very_high"}
    ):
        return "high", "strong rule/window overlap with elevated anomaly activity"

    # If no direct pump-like signal, cap at medium even when anomalies are elevated.
    if pump_signal == "weak" and not has_window and rule_flag_count == 0:
        if severity in {"very_high", "high"}:
            return "medium", "elevated anomaly/noise but limited direct pump-like evidence"
        return "low", "low anomaly activity and weak pump-like evidence"

    # Remaining mixed cases.
    if severity in {"very_high", "high"} or pump_signal == "moderate":
        return "medium", f"mixed signals: pump_like_evidence={pump_signal}, anomaly_severity={severity}"
    if severity == "medium":
        return "medium", "moderate anomaly activity with limited pump-like evidence"
    return "low", "few anomalies and weak pump-like evidence"


def _derive_confidence_label(
    total_points: int,
    anomaly_ratio: float,
    rule_flag_count: int,
    has_eval_window: bool,
    risk_label: str,
    in_pump_window_count: Optional[int],
    precision_window: Optional[float],
    recall_window: Optional[float],
) -> str:
    """Heuristic confidence label: low / medium / high."""
    if total_points < 40:
        return "low"

    pump_evidence = (
        rule_flag_count >= 1
        or (precision_window is not None and precision_window >= 0.25)
        or (recall_window is not None and recall_window >= 0.25)
        or (in_pump_window_count is not None and in_pump_window_count >= 3)
    )
    if risk_label == "high" and total_points >= 120 and pump_evidence:
        return "high"
    if risk_label == "medium":
        if total_points >= 100 and pump_evidence:
            return "medium"
        if total_points >= 160 and anomaly_ratio >= 0.05:
            return "medium"
        return "low"
    if risk_label == "low":
        if total_points >= 140 and rule_flag_count == 0 and anomaly_ratio < 0.05:
            return "high"
        if total_points >= 80 and (rule_flag_count == 0 or not has_eval_window):
            return "medium"
        return "low"
    if total_points >= 80 and (pump_evidence or has_eval_window):
        return "medium"
    return "low"


def _warning_reasons(
    anomaly_ratio: float,
    total_anomalies: int,
    rule_flag_count: int,
    in_pump_window_count: Optional[int],
    precision_window: Optional[float],
    recall_window: Optional[float],
) -> List[str]:
    reasons: List[str] = []
    severity = _anomaly_severity(anomaly_ratio, total_anomalies)
    pump_signal = _pump_like_evidence(rule_flag_count, in_pump_window_count, precision_window, recall_window)

    if severity in {"very_high", "high"} and pump_signal == "weak":
        reasons.append("Elevated anomaly/noise pattern detected, but direct pump-like evidence is limited.")

    if anomaly_ratio >= 0.10:
        reasons.append(f"High anomaly ratio ({anomaly_ratio:.1%}) with {total_anomalies} anomalous points.")
    elif anomaly_ratio >= 0.05:
        reasons.append(f"Moderate anomaly ratio ({anomaly_ratio:.1%}) detected.")

    if rule_flag_count >= 1:
        reasons.append(f"Rule-based pump flags triggered on {rule_flag_count} day(s).")

    if in_pump_window_count is not None:
        reasons.append(f"Anomalies inside known pump window: {int(in_pump_window_count)} day(s).")

    if precision_window is not None:
        reasons.append(f"Window precision: {precision_window:.1%} of anomalies fall in the known pump window.")
    if recall_window is not None:
        reasons.append(f"Window recall: {recall_window:.1%} of pump-window days are flagged anomalous.")

    if not reasons:
        reasons.append("Few anomaly signals and no rule-based pump flags were detected.")
    return reasons[:3]


def _interpretation_text(risk: str, reasons: List[str], risk_debug_reason: str) -> str:
    if risk == "high":
        lead = "High pump-like suspicion: direct pump-pattern signals are present."
    elif risk == "medium":
        lead = "Medium anomaly risk: anomaly activity is elevated, but pump-like evidence is not definitive."
    else:
        lead = "Low anomaly risk: limited anomaly activity and weak pump-like evidence."

    if reasons:
        return f"{lead} Key evidence: {reasons[0]} (driver: {risk_debug_reason})."
    return f"{lead} Driver: {risk_debug_reason}."


def build_fraud_summary(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    detection_method: str,
    total_points: int,
    total_anomalies: int,
    anomaly_ratio: float,
    rule_based_flag_count: int,
    in_pump_window_count: Optional[int],
    precision_window: Optional[float],
    recall_window: Optional[float],
) -> FraudAnomalySummary:
    """Create a reusable anomaly-risk summary from computed fraud metrics."""
    has_eval_window = precision_window is not None or recall_window is not None or in_pump_window_count is not None
    risk, risk_debug_reason = _derive_risk_label(
        anomaly_ratio=anomaly_ratio,
        total_anomalies=total_anomalies,
        rule_flag_count=rule_based_flag_count,
        in_pump_window_count=in_pump_window_count,
        precision_window=precision_window,
        recall_window=recall_window,
    )
    confidence = _derive_confidence_label(
        total_points,
        anomaly_ratio,
        rule_based_flag_count,
        has_eval_window,
        risk,
        in_pump_window_count,
        precision_window,
        recall_window,
    )
    reasons = _warning_reasons(
        anomaly_ratio=anomaly_ratio,
        total_anomalies=total_anomalies,
        rule_flag_count=rule_based_flag_count,
        in_pump_window_count=in_pump_window_count,
        precision_window=precision_window,
        recall_window=recall_window,
    )
    interpretation = _interpretation_text(risk, reasons, risk_debug_reason)
    return FraudAnomalySummary(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        detection_method=detection_method,
        total_points=total_points,
        total_anomalies=total_anomalies,
        anomaly_ratio=anomaly_ratio,
        rule_based_flag_count=rule_based_flag_count,
        in_pump_window_count=in_pump_window_count,
        precision_window=precision_window,
        recall_window=recall_window,
        anomaly_risk_label=risk,
        anomaly_confidence=confidence,
        top_warning_reasons=reasons,
        interpretation_text=interpretation,
    )

def run_fraud_analysis_for_ticker(
    ticker: str,
    start: str,
    end: str,
    method: str = "isolation_forest",
    pump_start: Optional[str] = None,
    pump_end: Optional[str] = None,
    use_cache: bool = True,
    project_root_override: Optional[Path] = None
) -> FraudResult:
    """
    Run the complete fraud analysis pipeline for a single ticker.

    Args:
        ticker: Ticker symbol (e.g., 'JAMN').
        start: Start date string.
        end: End date string.
        method: Detection method ("isolation_forest", "dbscan", or "autoregressive").
        pump_start: Optional start date of known pump window.
        pump_end: Optional end date of known pump window.
        use_cache: If True, load existing anomalies CSV if available.
        project_root_override: Optional override for project root path (useful for scripts vs imports).

    Returns:
        FraudResult dataclass containing metrics and result DataFrame.
    """
    if project_root_override:
        root = project_root_override
    else:
        # Infer project root from this file location: src/fraud/service.py -> ../.. -> root
        root = Path(__file__).resolve().parent.parent.parent
        
    output_dir = root / "data" / "outputs" / "fraud"
    method_norm = str(method or "isolation_forest").strip().lower()
    if method_norm not in {"isolation_forest", "dbscan", "autoregressive", "transformer_autoencoder"}:
        method_norm = "isolation_forest"

    output_path = output_dir / f"{ticker}_anomalies_{method_norm}.csv"
    
    # 1. Check Cache
    use_existing_cache = bool(use_cache and output_path.exists())
    if use_existing_cache:
        print(f"Loading cached analysis for {ticker} from {output_path}")
        results = pd.read_csv(output_path, index_col=0, parse_dates=True)
        if "is_rule_pump" not in results.columns:
            results["is_rule_pump"] = 0
        # Autoregressive cache guard: refresh stale files if schema/version changed.
        if method_norm == "autoregressive":
            required_cols = {
                "Close",
                "is_anomaly",
                "anomaly_score",
                "return",
                "vol_zscore_20d",
                "residual_z",
            }
            cached_version = results.get("ar_schema_version")
            cached_version_value = None
            if cached_version is not None and len(cached_version) > 0:
                try:
                    cached_version_value = int(float(cached_version.iloc[0]))
                except Exception:
                    cached_version_value = None
            has_required_cols = required_cols.issubset(set(results.columns))
            version_ok = cached_version_value == AUTOREGRESSIVE_CACHE_SCHEMA_VERSION
            if not has_required_cols or not version_ok:
                print(
                    "Autoregressive cache is stale/incompatible; recomputing with current schema."
                )
                use_existing_cache = False
    if not use_existing_cache:
        print(f"Running analysis for {ticker}...")
        
        # 2. Ingest
        df = download_ticker_data(ticker, start, end)
        if df.empty:
            reason = str(df.attrs.get("status_reason", "empty_download") or "empty_download")
            # Return empty result if download fails
            empty_result = FraudResult(
                ticker=ticker,
                start=start,
                end=end,
                detection_method=method_norm,
                total_points=0,
                total_anomalies=0,
                anomaly_ratio=0.0,
                anomalies_df=pd.DataFrame(),
                pump_start=pump_start,
                pump_end=pump_end,
                in_pump_window_count=None,
                precision_window=None,
                recall_window=None,
                status_reason=reason,
            )
            empty_summary = build_fraud_summary(
                ticker=ticker,
                start_date=start,
                end_date=end,
                detection_method=method_norm,
                total_points=0,
                total_anomalies=0,
                anomaly_ratio=0.0,
                rule_based_flag_count=0,
                in_pump_window_count=None,
                precision_window=None,
                recall_window=None,
            )
            return _attach_summary(empty_result, empty_summary)
            
        # Optional: Save raw data
        # save_raw_data(df, ticker)

        if method_norm == "autoregressive":
            results, ar_summary = run_autoregressive_detector(
                df,
            )
            if results.empty:
                empty_result = FraudResult(
                    ticker=ticker,
                    start=start,
                    end=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    anomalies_df=pd.DataFrame(),
                    pump_start=pump_start,
                    pump_end=pump_end,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                    status_reason=str(ar_summary.get("status_reason", "features_empty")),
                )
                empty_summary = build_fraud_summary(
                    ticker=ticker,
                    start_date=start,
                    end_date=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    rule_based_flag_count=0,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                )
                return _attach_summary(empty_result, empty_summary)
            results["ar_schema_version"] = AUTOREGRESSIVE_CACHE_SCHEMA_VERSION
        elif method_norm == "transformer_autoencoder":
            TRANSFORMER_PRETRAIN_POOL = [
                "SPY", "QQQ", "IWM",
                "KO", "WMT", "MCD",
                "JPM", "BAC",
                "VZ", "NEE",
            ]
            results, tr_summary = run_transformer_detector(
                df,
                pretrain_tickers=TRANSFORMER_PRETRAIN_POOL,
                pretrain_start="2018-01-01",
                pretrain_end="2023-12-31",
            )
            if results.empty:
                empty_result = FraudResult(
                    ticker=ticker,
                    start=start,
                    end=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    anomalies_df=pd.DataFrame(),
                    pump_start=pump_start,
                    pump_end=pump_end,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                    status_reason=str(tr_summary.get("status_reason", "features_empty")),
                )
                empty_summary = build_fraud_summary(
                    ticker=ticker,
                    start_date=start,
                    end_date=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    rule_based_flag_count=0,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                )
                return _attach_summary(empty_result, empty_summary)
            results["tr_schema_version"] = TRANSFORMER_CACHE_SCHEMA_VERSION
        else:
            # 3. Features
            df_feats = compute_fraud_features(df)
            if df_feats.empty:
                empty_result = FraudResult(
                    ticker=ticker,
                    start=start,
                    end=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    anomalies_df=pd.DataFrame(),
                    pump_start=pump_start,
                    pump_end=pump_end,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                    status_reason="features_empty",
                )
                empty_summary = build_fraud_summary(
                    ticker=ticker,
                    start_date=start,
                    end_date=end,
                    detection_method=method_norm,
                    total_points=0,
                    total_anomalies=0,
                    anomaly_ratio=0.0,
                    rule_based_flag_count=0,
                    in_pump_window_count=None,
                    precision_window=None,
                    recall_window=None,
                )
                return _attach_summary(empty_result, empty_summary)
            
            # 4. Model
            # Using existing anomaly logic for baseline methods.
            results = train_detect_anomalies(df_feats, model_type=method_norm, contamination=0.05)
        
        # 5. Rule-Based Pump Flag
        # Rule: Daily Return > 40% AND Volume Z-Score (20d) > 3.0
        PUMP_RETURN_THRESHOLD = 0.4
        PUMP_VOL_Z_THRESHOLD = 3.0
        
        if 'return' in results.columns and 'vol_zscore_20d' in results.columns:
            results['is_rule_pump'] = (
                (results['return'] > PUMP_RETURN_THRESHOLD) &
                (results['vol_zscore_20d'] > PUMP_VOL_Z_THRESHOLD)
            ).astype(int)
        else:
            results['is_rule_pump'] = 0
        
        # 6. Save Cache
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path)
        print(f"Saved analysis to {output_path}")

    # Ensure plotting-compatible index naming contract.
    results.index = pd.to_datetime(results.index, errors="coerce")
    results = results[~results.index.isna()]
    results.index.name = "Date"

    # Compute Metrics
    total_points = len(results)
    total_anomalies = int(results['is_anomaly'].sum()) if total_points > 0 else 0
    anomaly_ratio = (total_anomalies / total_points) if total_points > 0 else 0.0
    
    in_pump_window_count = None
    precision_window = None
    recall_window = None
    
    if pump_start and pump_end and not results.empty:
        # Filter rows within pump window
        mask = (results.index >= pump_start) & (results.index <= pump_end)
        pump_days = mask.sum()
        anomalies_in_window = results.loc[mask, 'is_anomaly'].sum()
        in_pump_window_count = int(anomalies_in_window)
        
        if total_anomalies > 0:
            precision_window = anomalies_in_window / total_anomalies
            
        if pump_days > 0:
            recall_window = anomalies_in_window / pump_days

    rule_based_flag_count = int(results["is_rule_pump"].sum()) if "is_rule_pump" in results.columns else 0
    if method_norm == "transformer_autoencoder" and isinstance(
        locals().get("tr_summary"), dict
    ):
        # Use transformer's own risk label and confidence since its
        # anomaly ratios are naturally higher than other methods and
        # require different thresholds calibrated during pretrain.
        tr_risk = str(tr_summary.get("anomaly_risk_label", "low"))
        tr_conf = str(tr_summary.get("anomaly_confidence", "medium"))
        summary = build_fraud_summary(
            ticker=ticker,
            start_date=start,
            end_date=end,
            detection_method=method_norm,
            total_points=total_points,
            total_anomalies=total_anomalies,
            anomaly_ratio=anomaly_ratio,
            rule_based_flag_count=rule_based_flag_count,
            in_pump_window_count=in_pump_window_count,
            precision_window=precision_window,
            recall_window=recall_window,
        )
        # Override the risk label and confidence with transformer's
        # own calibrated values
        summary = FraudAnomalySummary(
            ticker=summary.ticker,
            start_date=summary.start_date,
            end_date=summary.end_date,
            detection_method=summary.detection_method,
            total_points=summary.total_points,
            total_anomalies=summary.total_anomalies,
            anomaly_ratio=summary.anomaly_ratio,
            rule_based_flag_count=summary.rule_based_flag_count,
            in_pump_window_count=summary.in_pump_window_count,
            precision_window=summary.precision_window,
            recall_window=summary.recall_window,
            anomaly_risk_label=tr_risk,
            anomaly_confidence=tr_conf,
            top_warning_reasons=summary.top_warning_reasons,
            interpretation_text=summary.interpretation_text,
        )
    else:
        summary = build_fraud_summary(
            ticker=ticker,
            start_date=start,
            end_date=end,
            detection_method=method_norm,
            total_points=total_points,
            total_anomalies=total_anomalies,
            anomaly_ratio=anomaly_ratio,
            rule_based_flag_count=rule_based_flag_count,
            in_pump_window_count=in_pump_window_count,
            precision_window=precision_window,
            recall_window=recall_window,
        )
    if method_norm == "autoregressive" and isinstance(locals().get("ar_summary"), dict):
        ar_note = str(locals()["ar_summary"].get("explanation_text", "") or "").strip()
        if ar_note:
            summary = FraudAnomalySummary(
                ticker=summary.ticker,
                start_date=summary.start_date,
                end_date=summary.end_date,
                detection_method=summary.detection_method,
                total_points=summary.total_points,
                total_anomalies=summary.total_anomalies,
                anomaly_ratio=summary.anomaly_ratio,
                rule_based_flag_count=summary.rule_based_flag_count,
                in_pump_window_count=summary.in_pump_window_count,
                precision_window=summary.precision_window,
                recall_window=summary.recall_window,
                anomaly_risk_label=summary.anomaly_risk_label,
                anomaly_confidence=summary.anomaly_confidence,
                top_warning_reasons=[ar_note] + list(summary.top_warning_reasons[:2]),
                interpretation_text=(summary.interpretation_text.rstrip(".") + ". " + ar_note),
            )

    if method_norm == "transformer_autoencoder" and isinstance(locals().get("tr_summary"), dict):
        tr_note = str(locals()["tr_summary"].get("explanation_text", "") or "").strip()
        if tr_note:
            summary = FraudAnomalySummary(
                ticker=summary.ticker,
                start_date=summary.start_date,
                end_date=summary.end_date,
                detection_method=summary.detection_method,
                total_points=summary.total_points,
                total_anomalies=summary.total_anomalies,
                anomaly_ratio=summary.anomaly_ratio,
                rule_based_flag_count=summary.rule_based_flag_count,
                in_pump_window_count=summary.in_pump_window_count,
                precision_window=summary.precision_window,
                recall_window=summary.recall_window,
                anomaly_risk_label=summary.anomaly_risk_label,
                anomaly_confidence=summary.anomaly_confidence,
                top_warning_reasons=[tr_note] + list(summary.top_warning_reasons[:2]),
                interpretation_text=(summary.interpretation_text.rstrip(".") + ". " + tr_note),
            )

    result = FraudResult(
        ticker=ticker,
        start=start,
        end=end,
        detection_method=method_norm,
        total_points=total_points,
        total_anomalies=total_anomalies,
        anomaly_ratio=anomaly_ratio,
        anomalies_df=results,
        pump_start=pump_start,
        pump_end=pump_end,
        in_pump_window_count=in_pump_window_count,
        precision_window=precision_window,
        recall_window=recall_window,
        summary=summary,
        status_reason="success",
    )
    return _attach_summary(result, summary)
