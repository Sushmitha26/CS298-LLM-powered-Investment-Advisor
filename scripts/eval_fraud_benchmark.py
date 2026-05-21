#!/usr/bin/env python3
"""
Run a lightweight fraud/anomaly benchmark for both detection methods.

Inputs:
  - data/processed/fraud_eval_set.csv

Outputs:
  - data/processed/fraud_eval_results.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.fraud.service import run_fraud_analysis_for_ticker  # noqa: E402
from src.fraud.data_loader import download_ticker_data  # noqa: E402
from src.fraud.features import compute_fraud_features  # noqa: E402


DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "fraud_eval_set.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "fraud_eval_results.csv"
DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "data" / "processed" / "fraud_eval_summary.csv"
BASE_METHODS = ("isolation_forest", "dbscan")
OPTIONAL_METHODS = ("autoregressive", "transformer_autoencoder")
ALL_METHODS = BASE_METHODS + OPTIONAL_METHODS

# Reusable benchmark definition used for reporting and for refreshing the CSV.
# Keep this set modest (master's project scale): mixed suspicious + baseline cases.
EXPANDED_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "case_name": "GME – meme squeeze dislocation",
        "ticker": "GME",
        "start_date": "2018-01-01",
        "end_date": "2022-12-31",
        "pump_start": "2021-01-01",
        "pump_end": "2021-02-28",
        "expected_case_type": "suspicious",
        "expected_risk_label": "high",
        "notes": "Meme-squeeze dislocation window with extreme event-driven volatility.",
    },
    {
        "case_name": "AMC – meme volatility regime",
        "ticker": "AMC",
        "start_date": "2018-01-01",
        "end_date": "2022-12-31",
        "pump_start": "2021-05-15",
        "pump_end": "2021-07-31",
        "expected_case_type": "suspicious",
        "expected_risk_label": "medium",
        "notes": "Speculative volatility cluster with repeated large moves.",
    },
    {
        "case_name": "CVNA – short-squeeze style spike window",
        "ticker": "CVNA",
        "start_date": "2019-01-01",
        "end_date": "2024-12-31",
        "pump_start": "2023-05-01",
        "pump_end": "2023-08-31",
        "expected_case_type": "suspicious",
        "expected_risk_label": "high",
        "notes": "Challenge case with concentrated speculative move and large return shocks.",
    },
    {
        "case_name": "TSLA – event-driven volatility challenge",
        "ticker": "TSLA",
        "start_date": "2018-01-01",
        "end_date": "2022-12-31",
        "pump_start": "2020-10-01",
        "pump_end": "2021-02-28",
        "expected_case_type": "suspicious",
        "expected_risk_label": "medium",
        "notes": "Edge/challenge case: strong event-driven volatility without clear pump labeling.",
    },
    {
        "case_name": "AAPL – large-cap baseline",
        "ticker": "AAPL",
        "start_date": "2018-01-01",
        "end_date": "2025-10-31",
        "pump_start": "",
        "pump_end": "",
        "expected_case_type": "normal",
        "expected_risk_label": "low",
        "notes": "Stable, liquid large-cap baseline with no designated pump window.",
    },
    {
        "case_name": "MSFT – large-cap baseline",
        "ticker": "MSFT",
        "start_date": "2018-01-01",
        "end_date": "2025-10-31",
        "pump_start": "",
        "pump_end": "",
        "expected_case_type": "normal",
        "expected_risk_label": "low",
        "notes": "Stable, liquid large-cap baseline for low-risk comparison.",
    },
    {
        "case_name": "JNJ – defensive baseline",
        "ticker": "JNJ",
        "start_date": "2018-01-01",
        "end_date": "2025-10-31",
        "pump_start": "",
        "pump_end": "",
        "expected_case_type": "normal",
        "expected_risk_label": "low",
        "notes": "Defensive-sector baseline with lower speculative behavior.",
    },
    {
        "case_name": "PG – defensive consumer baseline",
        "ticker": "PG",
        "start_date": "2018-01-01",
        "end_date": "2025-10-31",
        "pump_start": "",
        "pump_end": "",
        "expected_case_type": "normal",
        "expected_risk_label": "low",
        "notes": "Low-beta consumer defensive baseline for false-positive control.",
    },
    {
        "case_name": "XOM – commodity-cycle challenge baseline",
        "ticker": "XOM",
        "start_date": "2018-01-01",
        "end_date": "2025-10-31",
        "pump_start": "",
        "pump_end": "",
        "expected_case_type": "normal",
        "expected_risk_label": "low",
        "notes": "Edge/challenge baseline: macro-driven volatility without pump-style pattern.",
    },
]


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _none_if_blank(value: str) -> str | None:
    v = str(value or "").strip()
    return v if v else None


def _safe_float(value: object) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def _safe_int(value: object) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except Exception:
        return None


def _derive_pred_case_type(
    risk_label: str,
    rule_based_flag_count: int,
    in_pump_window_count: object,
    precision_window: object,
    recall_window: object,
    anomaly_ratio: float,
) -> str:
    rl = str(risk_label or "").strip().lower()
    in_pump = _safe_int(in_pump_window_count) or 0
    precision = _safe_float(precision_window) or 0.0
    recall = _safe_float(recall_window) or 0.0
    direct_evidence = (
        rule_based_flag_count >= 1
        or in_pump >= 3
        or precision >= 0.25
        or recall >= 0.25
    )
    if rl == "high":
        return "suspicious"
    if rl == "medium":
        # Calibrated: medium without direct evidence stays "normal" to reduce
        # false positives on baseline cases.
        return "suspicious" if direct_evidence or anomaly_ratio >= 0.08 else "normal"
    if rl == "low":
        return "normal"
    return "unknown"


def _write_default_benchmark_csv(path: Path) -> None:
    fieldnames = [
        "case_name",
        "ticker",
        "start_date",
        "end_date",
        "pump_start",
        "pump_end",
        "expected_case_type",
        "expected_risk_label",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in EXPANDED_BENCHMARK_CASES:
            writer.writerow(row)


def write_results(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "case_name",
        "ticker",
        "method",
        "total_points",
        "total_anomalies",
        "anomaly_ratio",
        "rule_based_flag_count",
        "in_pump_window_count",
        "precision_window",
        "recall_window",
        "anomaly_risk_label",
        "anomaly_confidence",
        "expected_case_type",
        "expected_risk_label",
        "predicted_case_type",
        "status",
        "status_reason",
        "manual_score",
        "manual_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_summary(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "method",
        "total_cases",
        "usable_rows",
        "skipped_rows_no_data",
        "risk_low_count",
        "risk_medium_count",
        "risk_high_count",
        "risk_label_agreement",
        "case_type_agreement",
        "avg_anomaly_ratio_suspicious",
        "avg_anomaly_ratio_normal",
        "avg_rule_flags_suspicious",
        "avg_rule_flags_normal",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _avg(values: List[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _method_summary_rows(cases_count: int, rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    summary_rows: List[Dict[str, object]] = []
    by_method: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        by_method[str(r.get("method", ""))].append(r)

    methods_seen = sorted({str(r.get("method", "")) for r in rows if str(r.get("method", "")).strip()})
    for method in methods_seen:
        method_rows = by_method.get(method, [])
        usable = [r for r in method_rows if str(r.get("status", "")) == "ok"]
        skipped = [r for r in method_rows if str(r.get("status", "")) == "no_data"]
        risk_dist = Counter(str(r.get("anomaly_risk_label", "")).strip().lower() for r in usable)

        risk_matches = [
            r
            for r in usable
            if str(r.get("expected_risk_label", "")).strip().lower()
            and str(r.get("anomaly_risk_label", "")).strip().lower()
            == str(r.get("expected_risk_label", "")).strip().lower()
        ]
        risk_denom = [
            r for r in usable if str(r.get("expected_risk_label", "")).strip().lower() in {"low", "medium", "high"}
        ]
        risk_agreement = (len(risk_matches) / len(risk_denom)) if risk_denom else None

        type_matches = [
            r
            for r in usable
            if str(r.get("expected_case_type", "")).strip().lower() in {"normal", "suspicious"}
            and str(r.get("predicted_case_type", "")).strip().lower()
            == str(r.get("expected_case_type", "")).strip().lower()
        ]
        type_denom = [
            r for r in usable if str(r.get("expected_case_type", "")).strip().lower() in {"normal", "suspicious"}
        ]
        type_agreement = (len(type_matches) / len(type_denom)) if type_denom else None

        susp_rows = [r for r in usable if str(r.get("expected_case_type", "")).strip().lower() == "suspicious"]
        norm_rows = [r for r in usable if str(r.get("expected_case_type", "")).strip().lower() == "normal"]

        susp_ratio = [v for v in (_safe_float(r.get("anomaly_ratio")) for r in susp_rows) if v is not None]
        norm_ratio = [v for v in (_safe_float(r.get("anomaly_ratio")) for r in norm_rows) if v is not None]
        susp_flags = [float(v) for v in (_safe_int(r.get("rule_based_flag_count")) for r in susp_rows) if v is not None]
        norm_flags = [float(v) for v in (_safe_int(r.get("rule_based_flag_count")) for r in norm_rows) if v is not None]

        summary_rows.append(
            {
                "method": method,
                "total_cases": cases_count,
                "usable_rows": len(usable),
                "skipped_rows_no_data": len(skipped),
                "risk_low_count": risk_dist.get("low", 0),
                "risk_medium_count": risk_dist.get("medium", 0),
                "risk_high_count": risk_dist.get("high", 0),
                "risk_label_agreement": round(risk_agreement, 4) if risk_agreement is not None else "",
                "case_type_agreement": round(type_agreement, 4) if type_agreement is not None else "",
                "avg_anomaly_ratio_suspicious": round(_avg(susp_ratio), 6) if _avg(susp_ratio) is not None else "",
                "avg_anomaly_ratio_normal": round(_avg(norm_ratio), 6) if _avg(norm_ratio) is not None else "",
                "avg_rule_flags_suspicious": round(_avg(susp_flags), 4) if _avg(susp_flags) is not None else "",
                "avg_rule_flags_normal": round(_avg(norm_flags), 4) if _avg(norm_flags) is not None else "",
            }
        )
    return summary_rows


def _print_report_text(summary_rows: List[Dict[str, object]]) -> None:
    by_method = {str(r.get("method")): r for r in summary_rows}
    iso = by_method.get("isolation_forest")
    dbs = by_method.get("dbscan")
    if not iso or not dbs:
        return

    iso_norm = _safe_float(iso.get("avg_anomaly_ratio_normal"))
    dbs_norm = _safe_float(dbs.get("avg_anomaly_ratio_normal"))
    iso_susp = _safe_float(iso.get("avg_anomaly_ratio_suspicious"))
    dbs_susp = _safe_float(dbs.get("avg_anomaly_ratio_suspicious"))

    print("\n=== Report-ready interpretation ===")
    if iso_norm is not None and dbs_norm is not None:
        if iso_norm < dbs_norm:
            print(
                "- Isolation Forest produced lower anomaly ratios on normal baselines, while DBSCAN "
                "flagged more normal-case activity overall."
            )
        elif dbs_norm < iso_norm:
            print(
                "- DBSCAN produced lower anomaly ratios on normal baselines, while Isolation Forest "
                "flagged more baseline activity overall."
            )
    if iso_susp is not None and dbs_susp is not None:
        if dbs_susp > iso_susp:
            print(
                "- DBSCAN was more sensitive on suspicious cases (higher average anomaly ratio) and "
                "produced more alerts overall in those windows."
            )
        elif iso_susp > dbs_susp:
            print(
                "- Isolation Forest was more sensitive on suspicious cases (higher average anomaly ratio), "
                "while DBSCAN remained comparatively conservative there."
            )


def _preview_download_and_features(ticker: str, start_date: str, end_date: str) -> Tuple[int, int, List[str], str]:
    """
    Debug helper used by benchmark logging to show data availability before analysis.
    Returns:
      raw_like_rows, feature_rows, columns, status_reason
    """
    df = download_ticker_data(ticker, start_date, end_date)
    cols = list(df.columns)
    status_reason = str(df.attrs.get("status_reason", "success"))
    downloaded_rows = len(df)
    if downloaded_rows > 0:
        min_dt = str(df.index.min())
        max_dt = str(df.index.max())
        print(f"    downloaded row count: {downloaded_rows}")
        print(f"    columns: {cols}")
        print(f"    min/max date after download: {min_dt} -> {max_dt}")
    else:
        print("    downloaded row count: 0")
        print(f"    columns: {cols}")
        print("    min/max date after download: n/a")
    print(f"    preprocessing returned empty: {'yes' if downloaded_rows == 0 else 'no'}")

    if downloaded_rows == 0:
        print("    feature generation returned empty: yes")
        return downloaded_rows, 0, cols, status_reason

    features = compute_fraud_features(df)
    feat_rows = len(features)
    print(f"    feature generation returned empty: {'yes' if feat_rows == 0 else 'no'}")
    return downloaded_rows, feat_rows, cols, ("features_empty" if feat_rows == 0 else status_reason)


def _run_smoke_checks() -> None:
    print("\n=== Smoke test (download/preprocess/features/service) ===")
    smoke_cases = [
        ("AAPL", "2023-01-01", "2025-10-31"),
        ("GME", "2020-01-01", "2022-12-31"),
    ]
    for ticker, start_date, end_date in smoke_cases:
        print(f"\nSmoke case: {ticker} {start_date} -> {end_date}")
        rows, feat_rows, _cols, reason = _preview_download_and_features(ticker, start_date, end_date)
        result = run_fraud_analysis_for_ticker(
            ticker=ticker,
            start=start_date,
            end=end_date,
            method="isolation_forest",
            pump_start=None,
            pump_end=None,
            use_cache=True,
        )
        print(f"    raw rows downloaded: {rows}")
        print(f"    cleaned rows remaining: {rows}")
        print(f"    feature matrix non-empty: {'yes' if feat_rows > 0 else 'no'}")
        print(f"    analysis succeeded: {'yes' if result.total_points > 0 else 'no'}")
        print(f"    status reason: {getattr(result, 'status_reason', reason)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fraud module on starter benchmark cases.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_CSV),
        help="Path to fraud benchmark CSV (default: data/processed/fraud_eval_set.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Path to results CSV (default: data/processed/fraud_eval_results.csv).",
    )
    parser.add_argument(
        "--summary-output",
        default=str(DEFAULT_SUMMARY_CSV),
        help="Path to compact summary CSV (default: data/processed/fraud_eval_summary.csv).",
    )
    parser.add_argument(
        "--refresh-default-cases",
        action="store_true",
        default=False,
        help="Rewrite default benchmark CSV from the built-in expanded benchmark case list.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Disable cached per-method fraud outputs and force fresh downloads.",
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
        default=False,
        help="Run only isolation_forest and dbscan (skip autoregressive and transformer).",
    )
    parser.add_argument(
        "--include-autoregressive",
        action="store_true",
        default=False,
        help="(Deprecated) Autoregressive runs by default; use --base-only to exclude.",
    )
    parser.add_argument(
        "--include-transformer",
        action="store_true",
        default=False,
        help="(Deprecated) Transformer runs by default; use --base-only to exclude.",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        default=False,
        help="(Deprecated) All methods already run by default.",
    )
    args = parser.parse_args()
    if args.base_only:
        methods = list(BASE_METHODS)
    else:
        methods = list(ALL_METHODS)

    input_csv = Path(args.input).expanduser().resolve()
    output_csv = Path(args.output).expanduser().resolve()
    summary_csv = Path(args.summary_output).expanduser().resolve()

    if args.refresh_default_cases:
        _write_default_benchmark_csv(DEFAULT_INPUT_CSV)
        print(f"Refreshed default benchmark CSV with {len(EXPANDED_BENCHMARK_CASES)} cases: {DEFAULT_INPUT_CSV}")

    if not input_csv.is_file():
        if input_csv == DEFAULT_INPUT_CSV:
            _write_default_benchmark_csv(DEFAULT_INPUT_CSV)
            print(f"Created default benchmark CSV from built-in cases: {DEFAULT_INPUT_CSV}")
        else:
            raise SystemExit(f"Benchmark file not found: {input_csv}")

    cases = read_rows(input_csv)
    if not cases:
        raise SystemExit(f"No benchmark rows in: {input_csv}")

    _run_smoke_checks()

    rows: List[Dict[str, object]] = []
    case_has_data: Dict[str, bool] = {}

    for i, case in enumerate(cases, start=1):
        case_name = str(case.get("case_name", "")).strip()
        ticker = str(case.get("ticker", "")).strip().upper()
        start_date = str(case.get("start_date", "")).strip()
        end_date = str(case.get("end_date", "")).strip()
        pump_start = _none_if_blank(str(case.get("pump_start", "")))
        pump_end = _none_if_blank(str(case.get("pump_end", "")))
        expected_case_type = str(case.get("expected_case_type", "")).strip()
        expected_risk_label = str(case.get("expected_risk_label", "")).strip()

        print(f"[{i}/{len(cases)}] {case_name} ({ticker})")
        print(f"  ticker={ticker} start_date={start_date} end_date={end_date}")
        _, _, _, pre_reason = _preview_download_and_features(ticker, start_date, end_date)
        case_key = f"{case_name}::{ticker}"
        case_has_data[case_key] = False

        for method in methods:
            result = run_fraud_analysis_for_ticker(
                ticker=ticker,
                start=start_date,
                end=end_date,
                method=method,
                pump_start=pump_start,
                pump_end=pump_end,
                use_cache=not args.no_cache,
            )
            summary = getattr(result, "summary", None)
            rule_flags = (
                int(getattr(summary, "rule_based_flag_count", 0))
                if summary is not None
                else int(result.anomalies_df.get("is_rule_pump", 0).sum()) if "is_rule_pump" in result.anomalies_df.columns else 0
            )
            risk_label = str(getattr(summary, "anomaly_risk_label", "") or "")
            confidence = str(getattr(summary, "anomaly_confidence", "") or "")
            status = "ok" if int(result.total_points) > 0 else "no_data"
            status_reason = str(getattr(result, "status_reason", "") or "")
            if not status_reason:
                if status == "ok":
                    status_reason = "success"
                elif pre_reason in {"download_failed", "empty_download", "preprocessing_empty", "features_empty"}:
                    status_reason = pre_reason
                else:
                    status_reason = "analysis_failed"
            if status == "ok":
                case_has_data[case_key] = True
            predicted_case_type = _derive_pred_case_type(
                risk_label,
                rule_flags,
                result.in_pump_window_count,
                result.precision_window,
                result.recall_window,
                float(result.anomaly_ratio),
            )
            print(
                f"    method={method} total_points={result.total_points} total_anomalies={result.total_anomalies} "
                f"status={status} status_reason={status_reason}"
            )

            out_row: Dict[str, object] = {
                "case_name": case_name,
                "ticker": ticker,
                "method": method,
                "total_points": result.total_points,
                "total_anomalies": result.total_anomalies,
                "anomaly_ratio": round(float(result.anomaly_ratio), 6),
                "rule_based_flag_count": rule_flags,
                "in_pump_window_count": result.in_pump_window_count,
                "precision_window": result.precision_window,
                "recall_window": result.recall_window,
                "anomaly_risk_label": risk_label,
                "anomaly_confidence": confidence,
                "expected_case_type": expected_case_type,
                "expected_risk_label": expected_risk_label,
                "predicted_case_type": predicted_case_type,
                "status": status,
                "status_reason": status_reason,
                "manual_score": "",
                "manual_notes": "",
            }
            rows.append(out_row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_results(output_csv, rows)
    summary_rows = _method_summary_rows(len(cases), rows)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    write_summary(summary_csv, summary_rows)

    total_cases = len(cases)
    usable_case_count = sum(1 for _, has_data in case_has_data.items() if has_data)
    skipped_case_count = total_cases - usable_case_count

    print("\n=== Fraud benchmark summary ===")
    print(f"Total cases: {total_cases}")
    print(f"Cases with usable data: {usable_case_count}")
    print(f"Cases skipped due to missing data: {skipped_case_count}")
    print(f"Total result rows: {len(rows)}")
    for sr in summary_rows:
        print(f"\nMethod: {sr['method']}")
        print(f"  usable rows: {sr['usable_rows']}")
        print(f"  skipped rows (no_data): {sr['skipped_rows_no_data']}")
        print(f"  predicted risk low/medium/high: {sr['risk_low_count']}/{sr['risk_medium_count']}/{sr['risk_high_count']}")
        print(f"  risk-label agreement: {sr['risk_label_agreement']}")
        print(f"  case-type agreement: {sr['case_type_agreement']}")
        print(f"  avg anomaly_ratio suspicious: {sr['avg_anomaly_ratio_suspicious']}")
        print(f"  avg anomaly_ratio normal: {sr['avg_anomaly_ratio_normal']}")
        print(f"  avg rule_based_flag_count suspicious: {sr['avg_rule_flags_suspicious']}")
        print(f"  avg rule_based_flag_count normal: {sr['avg_rule_flags_normal']}")
    _print_report_text(summary_rows)
    print(f"\nOutput CSV: {output_csv}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
