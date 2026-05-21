#!/usr/bin/env python3
"""
Lightweight Phase 2 evaluation for fundamentals-based investment scoring.

Purpose:
- Validate sensible separation across expected quality buckets (strong/mixed/weak)
- Not a stock-price prediction benchmark
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.investment_scoring import (  # noqa: E402
    build_company_score_summary,
    load_investment_scores,
    run_batch_scoring,
)


DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "eval" / "fundamentals_eval.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RESULTS_CSV = DEFAULT_OUTPUT_DIR / "fundamentals_eval_results.csv"
DEFAULT_SUMMARY_CSV = DEFAULT_OUTPUT_DIR / "fundamentals_eval_summary.csv"


def score_to_bucket(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    if score < 45.0:
        return "weak"
    if score < 60.0:
        return "mixed"
    return "strong"


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fundamentals scoring separation evaluation.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_CSV),
        help="Path to fundamentals eval CSV (default: data/eval/fundamentals_eval.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for results and summary outputs (default: data/processed).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of evaluation rows (0 = all).",
    )
    parser.add_argument(
        "--recompute-scores",
        action="store_true",
        default=False,
        help="Re-run batch fundamentals scoring before evaluation.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    results_csv = output_dir / DEFAULT_RESULTS_CSV.name
    summary_csv = output_dir / DEFAULT_SUMMARY_CSV.name

    if not input_csv.is_file():
        raise SystemExit(f"Evaluation dataset not found: {input_csv}")

    if args.recompute_scores:
        run_batch_scoring()

    scores_df = load_investment_scores()
    if scores_df.empty:
        raise SystemExit(
            "No investment_scores.csv available. Run fundamentals processing/scoring first "
            "(or re-run with --recompute-scores)."
        )

    eval_rows = read_rows(input_csv)
    if args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    result_fields = [
        "ticker",
        "company_name",
        "expected_bucket",
        "expected_recommendation",
        "actual_score",
        "actual_recommendation",
        "strongest_area",
        "biggest_watch_item",
        "confidence",
        "bucket_match",
        "recommendation_match",
        "notes",
    ]

    results: List[Dict[str, Any]] = []
    skipped: List[str] = []

    for i, row in enumerate(eval_rows, start=1):
        ticker = str(row.get("ticker", "") or "").strip().upper()
        company_name = str(row.get("company_name", "") or "").strip()
        expected_bucket = str(row.get("expected_bucket", "") or "").strip().lower()
        expected_recommendation = str(row.get("expected_recommendation", "") or "").strip()
        notes = str(row.get("notes", "") or "").strip()

        print(f"[{i}/{len(eval_rows)}] {ticker} | {company_name}")

        out: Dict[str, Any] = {
            "ticker": ticker,
            "company_name": company_name,
            "expected_bucket": expected_bucket,
            "expected_recommendation": expected_recommendation,
            "actual_score": "",
            "actual_recommendation": "",
            "strongest_area": "",
            "biggest_watch_item": "",
            "confidence": "",
            "bucket_match": 0,
            "recommendation_match": 0,
            "notes": notes,
        }

        try:
            summary, candidates = build_company_score_summary(company_name, df=scores_df)
            if summary is None and ticker:
                summary, candidates = build_company_score_summary(ticker, df=scores_df)

            if summary is None:
                cand_count = len(candidates) if candidates is not None else 0
                msg = f"no unique score match (candidate_count={cand_count})"
                out["notes"] = (notes + " | " if notes else "") + msg
                skipped.append(f"{ticker or company_name}: {msg}")
                results.append(out)
                continue

            score = _safe_float(summary.overall_investment_score)
            actual_bucket = score_to_bucket(score)
            actual_rec = str(summary.recommendation_label or "").strip()

            out["actual_score"] = round(score, 4) if score is not None else ""
            out["actual_recommendation"] = actual_rec
            out["strongest_area"] = str(summary.top_strength_1 or "")
            out["biggest_watch_item"] = str(summary.top_risk_1 or "")
            out["confidence"] = str(summary.scoring_confidence or "")
            out["bucket_match"] = int(bool(actual_bucket and actual_bucket == expected_bucket))
            out["recommendation_match"] = int(actual_rec == expected_recommendation)
            results.append(out)
        except Exception as ex:
            out["notes"] = (notes + " | " if notes else "") + f"eval_error={ex}"
            skipped.append(f"{ticker or company_name}: {ex}")
            results.append(out)

    write_csv(results_csv, results, result_fields)

    total = len(results)
    bucket_match_rate = (
        sum(int(r.get("bucket_match", 0) or 0) for r in results) / total if total else 0.0
    )
    recommendation_match_rate = (
        sum(int(r.get("recommendation_match", 0) or 0) for r in results) / total if total else 0.0
    )

    def avg_for_expected_bucket(bucket: str) -> float:
        vals = [
            float(r["actual_score"])
            for r in results
            if str(r.get("expected_bucket", "")).strip().lower() == bucket
            and str(r.get("actual_score", "")).strip() != ""
        ]
        return (sum(vals) / len(vals)) if vals else 0.0

    expected_bucket_counts: Dict[str, int] = {}
    actual_recommendation_counts: Dict[str, int] = {}
    for r in results:
        eb = str(r.get("expected_bucket", "") or "").strip().lower() or "(missing)"
        expected_bucket_counts[eb] = expected_bucket_counts.get(eb, 0) + 1
        ar = str(r.get("actual_recommendation", "") or "").strip() or "(missing)"
        actual_recommendation_counts[ar] = actual_recommendation_counts.get(ar, 0) + 1

    summary_fields = [
        "total_companies",
        "avg_score_strong_bucket",
        "avg_score_mixed_bucket",
        "avg_score_weak_bucket",
        "bucket_match_rate",
        "recommendation_match_rate",
        "expected_bucket_counts",
        "actual_recommendation_counts",
    ]
    summary_row: Dict[str, Any] = {
        "total_companies": total,
        "avg_score_strong_bucket": round(avg_for_expected_bucket("strong"), 4),
        "avg_score_mixed_bucket": round(avg_for_expected_bucket("mixed"), 4),
        "avg_score_weak_bucket": round(avg_for_expected_bucket("weak"), 4),
        "bucket_match_rate": round(bucket_match_rate, 4),
        "recommendation_match_rate": round(recommendation_match_rate, 4),
        "expected_bucket_counts": json.dumps(expected_bucket_counts, sort_keys=True),
        "actual_recommendation_counts": json.dumps(actual_recommendation_counts, sort_keys=True),
    }
    write_csv(summary_csv, [summary_row], summary_fields)

    print("\nBucket ranges used:")
    print("  weak: score < 45")
    print("  mixed: 45 <= score < 60")
    print("  strong: score >= 60")
    print("\n=== Fundamentals evaluation summary ===")
    print(f"Total companies: {total}")
    print(f"Avg score (strong): {summary_row['avg_score_strong_bucket']:.4f}")
    print(f"Avg score (mixed): {summary_row['avg_score_mixed_bucket']:.4f}")
    print(f"Avg score (weak): {summary_row['avg_score_weak_bucket']:.4f}")
    print(f"Bucket match rate: {summary_row['bucket_match_rate']:.4f}")
    print(f"Recommendation match rate: {summary_row['recommendation_match_rate']:.4f}")
    if skipped:
        print(f"Skipped/failed cases: {len(skipped)}")
        for s in skipped:
            print(f"  - {s}")
    print(f"Output CSV: {results_csv}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
