#!/usr/bin/env python3
"""
Lightweight end-to-end integration evaluation for the unified prototype.

This script is for integration validation (availability/coverage), not model accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.fraud.service import run_fraud_analysis_for_ticker  # noqa: E402
from src.models.investment_scoring import (  # noqa: E402
    build_company_score_summary,
    load_investment_scores,
)
from src.rag.pipeline import (  # noqa: E402
    RAGPipeline,
    chroma_collection_name_for_strategy,
    default_rag_chroma_directory,
    persistent_chroma_collection_count,
)


DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "unified_eval_results.csv"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "data" / "processed" / "unified_eval_summary.json"


EVAL_CASES: List[Dict[str, Any]] = [
    {"ticker": "AAPL", "company_id": 320193, "fraud_start": "2023-01-01", "fraud_end": "2025-10-31"},
    {"ticker": "TSLA", "company_id": 1318605, "fraud_start": "2023-01-01", "fraud_end": "2025-10-31"},
    {"ticker": "NVDA", "company_id": 1045810, "fraud_start": "2023-01-01", "fraud_end": "2025-10-31"},
    {"ticker": "JAMN", "company_id": None, "fraud_start": "2010-01-01", "fraud_end": "2012-12-31"},
    {"ticker": "OST", "company_id": None, "fraud_start": "2025-04-01", "fraud_end": "2025-09-30"},
    {"ticker": "SNDL", "company_id": None, "fraud_start": "2023-01-01", "fraud_end": "2025-10-31"},
]


def _normalize_ticker(value: Any) -> str:
    return str(value or "").strip().upper()


def _resolve_company_row_by_ticker(scores_df, ticker: str):
    if scores_df.empty:
        return None
    t = _normalize_ticker(ticker)
    for col in ("ticker", "symbol"):
        if col in scores_df.columns:
            m = scores_df[scores_df[col].astype(str).str.upper() == t]
            if not m.empty:
                return m.sort_values("year").iloc[-1]
    return None


def _integrated_stance(
    fundamentals_summary: Optional[Any],
    anomaly_summary: Optional[Any],
    filings_indexed: bool,
) -> Dict[str, str]:
    rec = str(getattr(fundamentals_summary, "recommendation_label", "") or "").strip().lower()
    anomaly_risk = str(getattr(anomaly_summary, "anomaly_risk_label", "") or "").strip().lower()

    if fundamentals_summary is not None and anomaly_summary is not None:
        if rec in {"strong", "good"} and anomaly_risk == "low":
            stance = "Favorable"
        elif anomaly_risk == "high":
            stance = "Cautious"
        elif rec == "weak":
            stance = "Needs More Review"
        else:
            stance = "Mixed"
    elif fundamentals_summary is not None:
        stance = "Mixed"
    elif anomaly_summary is not None:
        stance = "Needs More Review" if anomaly_risk in {"medium", "high"} else "Mixed"
    else:
        stance = "Needs More Review"

    if stance == "Favorable":
        next_action = "Proceed to targeted filing Q&A verification."
    elif stance == "Cautious":
        next_action = "Prioritize risk deep-dive before any decision."
    elif stance == "Mixed":
        next_action = "Validate strengths and weak points with filing evidence."
    else:
        next_action = "Collect missing module evidence before interpretation."

    if not filings_indexed:
        next_action = next_action + " Filing guidance unavailable."

    return {"stance": stance, "next_action": next_action}


def _load_rag_index_state(strategy: str) -> Dict[str, Any]:
    persist_dir = os.path.abspath(default_rag_chroma_directory())
    collection_name = chroma_collection_name_for_strategy(strategy)
    count = persistent_chroma_collection_count(persist_dir, collection_name)
    loaded = count > 0
    rag = RAGPipeline()
    if loaded:
        loaded = rag.try_load_persistent_chroma(strategy, persist_dir)
    return {
        "loaded": bool(loaded),
        "persist_dir": persist_dir,
        "collection_name": collection_name,
    }


def count_indexed_chunks_for_ticker(
    persist_dir: str,
    collection_name: str,
    ticker: str,
) -> int:
    """
    Count indexed chunks for a ticker directly from persisted Chroma metadata.

    Returns 0 if collection or metadata lookup is unavailable.
    """
    t = _normalize_ticker(ticker)
    if not t or not os.path.isdir(persist_dir):
        return 0
    try:
        import chromadb

        client = chromadb.PersistentClient(path=persist_dir)
        coll = client.get_collection(name=collection_name)

        # Preferred path on newer clients.
        try:
            return int(coll.count(where={"ticker": t}))  # type: ignore[call-arg]
        except TypeError:
            pass
        except Exception:
            pass

        # Fallback: fetch ids filtered by metadata and count.
        try:
            out = coll.get(where={"ticker": t}, include=[])  # type: ignore[call-arg]
            ids = out.get("ids", []) if isinstance(out, dict) else []
            return len(ids)
        except Exception:
            return 0
    except Exception:
        return 0


def has_indexed_filings_for_ticker(
    persist_dir: str,
    collection_name: str,
    ticker: str,
) -> bool:
    return count_indexed_chunks_for_ticker(persist_dir, collection_name, ticker) > 0


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "ticker",
        "company_id",
        "company_name",
        "filings_indexed",
        "indexed_chunk_count",
        "fundamentals_available",
        "fundamentals_overall_score",
        "fundamentals_recommendation",
        "fundamentals_confidence",
        "anomaly_available",
        "anomaly_risk",
        "anomaly_confidence",
        "anomaly_ratio",
        "integrated_summary_generated",
        "integrated_stance",
        "suggested_next_action",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified prototype integration evaluation.")
    parser.add_argument(
        "--strategy",
        choices=("section_aware", "hybrid_recursive"),
        default="section_aware",
        help="RAG strategy/collection to check for filing index coverage.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Path to unified evaluation CSV output.",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Path to unified evaluation summary JSON output.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        default=True,
        help="Use cached fraud outputs where available.",
    )
    args = parser.parse_args()

    output_csv = Path(args.output_csv).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    scores_df = load_investment_scores()
    rag_state = _load_rag_index_state(args.strategy)
    rows: List[Dict[str, Any]] = []
    fundamentals_count = 0
    filings_count = 0
    anomaly_count = 0
    integrated_count = 0

    for case in EVAL_CASES:
        ticker = _normalize_ticker(case.get("ticker"))
        company_id = case.get("company_id")

        latest_row = _resolve_company_row_by_ticker(scores_df, ticker)
        if latest_row is not None and company_id is None:
            try:
                company_id = int(latest_row.get("company_id"))
            except Exception:
                company_id = None

        fundamentals_summary = None
        if company_id is not None:
            fundamentals_summary, _ = build_company_score_summary(str(company_id), df=scores_df)
        if fundamentals_summary is None and latest_row is not None:
            try:
                cid_fallback = int(latest_row.get("company_id"))
                fundamentals_summary, _ = build_company_score_summary(str(cid_fallback), df=scores_df)
                company_id = cid_fallback
            except Exception:
                fundamentals_summary = None

        indexed_chunk_count = (
            count_indexed_chunks_for_ticker(
                rag_state["persist_dir"],
                rag_state["collection_name"],
                ticker,
            )
            if rag_state["loaded"]
            else 0
        )
        filings_indexed = indexed_chunk_count > 0
        print(
            f"ticker={ticker}, filings_indexed={filings_indexed}, indexed_chunk_count={indexed_chunk_count}"
        )

        fr = run_fraud_analysis_for_ticker(
            ticker=ticker,
            start=str(case["fraud_start"]),
            end=str(case["fraud_end"]),
            method="isolation_forest",
            pump_start=None,
            pump_end=None,
            use_cache=args.use_cache,
        )
        anomaly_summary = getattr(fr, "summary", None)

        integrated = _integrated_stance(fundamentals_summary, anomaly_summary, filings_indexed)
        integrated_generated = bool(integrated.get("stance"))

        row = {
            "ticker": ticker,
            "company_id": company_id,
            "company_name": getattr(fundamentals_summary, "company_name", None) if fundamentals_summary else None,
            "filings_indexed": filings_indexed,
            "indexed_chunk_count": indexed_chunk_count,
            "fundamentals_available": fundamentals_summary is not None,
            "fundamentals_overall_score": getattr(fundamentals_summary, "overall_investment_score", None)
            if fundamentals_summary
            else None,
            "fundamentals_recommendation": getattr(fundamentals_summary, "recommendation_label", None)
            if fundamentals_summary
            else None,
            "fundamentals_confidence": getattr(fundamentals_summary, "scoring_confidence", None)
            if fundamentals_summary
            else None,
            "anomaly_available": anomaly_summary is not None,
            "anomaly_risk": getattr(anomaly_summary, "anomaly_risk_label", None) if anomaly_summary else None,
            "anomaly_confidence": getattr(anomaly_summary, "anomaly_confidence", None) if anomaly_summary else None,
            "anomaly_ratio": getattr(anomaly_summary, "anomaly_ratio", None) if anomaly_summary else None,
            "integrated_summary_generated": integrated_generated,
            "integrated_stance": integrated.get("stance"),
            "suggested_next_action": integrated.get("next_action"),
        }
        rows.append(row)

        fundamentals_count += 1 if row["fundamentals_available"] else 0
        filings_count += 1 if row["filings_indexed"] else 0
        anomaly_count += 1 if row["anomaly_available"] else 0
        integrated_count += 1 if row["integrated_summary_generated"] else 0

    _write_csv(output_csv, rows)

    summary_json = {
        "strategy": args.strategy,
        "rag_collection_loaded": rag_state["loaded"],
        "rag_collection_name": rag_state["collection_name"],
        "rag_persist_dir": rag_state["persist_dir"],
        "total_cases": len(rows),
        "fundamentals_available_count": fundamentals_count,
        "filings_indexed_count": filings_count,
        "anomaly_summary_available_count": anomaly_count,
        "integrated_summary_generated_count": integrated_count,
        "output_csv": str(output_csv),
        "rows_preview": rows,
    }
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("=== Unified integration evaluation ===")
    print(f"Total cases: {len(rows)}")
    print(f"Fundamentals available: {fundamentals_count}")
    print(f"Filings indexed: {filings_count}")
    print(f"Anomaly summaries available: {anomaly_count}")
    print(f"Integrated summaries generated: {integrated_count}")
    print(f"CSV output: {output_csv}")
    print(f"JSON summary: {output_json}")


if __name__ == "__main__":
    main()

