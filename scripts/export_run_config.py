#!/usr/bin/env python3
"""
Export a project-wide, report-friendly run configuration snapshot.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.run_config import (  # noqa: E402
    DEFAULT_ASK_FILINGS_TOP_K,
    write_run_config_summary,
)


DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "run_config_summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export report-ready run configuration summary.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output JSON path (default: data/processed/run_config_summary.json).",
    )
    parser.add_argument(
        "--strategy",
        choices=("section_aware", "hybrid_recursive"),
        default="section_aware",
        help="RAG chunking strategy context to report.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_ASK_FILINGS_TOP_K,
        help="Ask Filings retrieval top-k to report (default: 4).",
    )
    args = parser.parse_args()

    output_path = Path(args.output).expanduser().resolve()
    summary = write_run_config_summary(
        output_path=output_path,
        rag_strategy=args.strategy,
        qa_top_k=args.top_k,
    )

    ask = summary.get("ask_filings", {})
    fraud = summary.get("fraud_detection", {})
    fund = summary.get("fundamentals_scoring", {})
    advisor = summary.get("advisor_synthesis", {})
    ar = fraud.get("autoregressive_detector", {})
    iso = fraud.get("isolation_forest", {})
    db = fraud.get("dbscan", {})

    print("=== Project configuration summary ===")
    print("Ask Filings:")
    print(f"  LLM model: {ask.get('llm_grounded_answer_model')}")
    print(f"  Embedding model: {ask.get('embedding_model')}")
    print(f"  Vector store: {ask.get('vector_store_type')}")
    print(f"  Chunking strategy: {ask.get('chunking_strategy')}")
    print(f"  Chunk size: {ask.get('chunk_size_chars')}")
    print(f"  Chunk overlap: {ask.get('chunk_overlap_chars')}")
    print(f"  Top-k: {ask.get('default_top_k_retrieval')}")
    print(f"  Reranking: {'enabled' if ask.get('reranking_enabled') else 'disabled'}")
    print("Fraud:")
    print(
        "  Isolation Forest contamination/random_state/z-threshold: "
        f"{iso.get('contamination')} / {iso.get('random_state')} / {iso.get('anomaly_z_threshold')}"
    )
    print(f"  DBSCAN eps/min_samples: {db.get('eps')} / {db.get('min_samples')}")
    print(
        "  AR lags/train_window/residual_window/threshold: "
        f"{ar.get('lag_order_p')} / {ar.get('rolling_train_window')} / "
        f"{ar.get('residual_std_window')} / {ar.get('anomaly_threshold_z')}"
    )
    print("Fundamentals:")
    print(f"  Dimensions: {', '.join(fund.get('major_scoring_dimensions', []))}")
    print(f"  Recommendation thresholds: {fund.get('recommendation_thresholds')}")
    print("Advisor:")
    print(f"  LLM model: {advisor.get('advisor_llm_model')}")
    print(
        "  Structured prior: "
        f"{'enabled' if advisor.get('structured_prior_enabled') else 'disabled'}"
    )
    print(f"Output JSON: {output_path}")


if __name__ == "__main__":
    main()
