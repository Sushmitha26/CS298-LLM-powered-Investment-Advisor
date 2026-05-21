#!/usr/bin/env python3
"""
Run a lightweight internal Q&A benchmark over the filing-based RAG pipeline.

Inputs:
  - data/processed/qna_eval_set.csv

Outputs:
  - data/processed/qna_eval_results.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import (  # noqa: E402
    RAGPipeline,
    chroma_collection_name_for_strategy,
    default_rag_chroma_directory,
    persistent_chroma_collection_count,
)


DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "qna_eval_set.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "qna_eval_results.csv"

REFUSAL_MARKERS = (
    "i don't know",
    "i do not know",
    "not available",
    "not in the provided context",
    "not provided in the context",
    "cannot determine from the provided context",
)


def read_eval_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def source_summaries_from_debug(debug_result: Dict[str, object]) -> str:
    rows = debug_result.get("final_sources") or []
    if not isinstance(rows, list):
        return ""

    summaries: List[str] = []
    for src in rows:
        if not isinstance(src, dict):
            continue
        rank = src.get("rank", "?")
        ticker = src.get("ticker", "UNKNOWN")
        filename = src.get("filename", "")
        filing_year = src.get("filing_year", "")
        section = src.get("section_title") or "Section not available"
        chunk_id = src.get("chunk_id", "")
        summaries.append(
            f"[{rank}] {ticker} | {filename} | {filing_year} | {section} | chunk {chunk_id}"
        )
    return " || ".join(summaries)


def refusal_flag(answer: str) -> int:
    text = (answer or "").strip().lower()
    if not text:
        return 1
    return 1 if any(m in text for m in REFUSAL_MARKERS) else 0


def answered_flag(answer: str) -> int:
    text = (answer or "").strip()
    if not text:
        return 0
    if text.lower().startswith("error "):
        return 0
    if text.lower().startswith("error:"):
        return 0
    return 1


def write_results(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "ticker",
        "question",
        "expected_section",
        "gold_answer_short",
        "question_type",
        "should_answer",
        "notes",
        "model_answer",
        "retrieved_source_summaries",
        "answered_flag",
        "expected_to_answer",
        "refusal_flag",
        "source_count",
        "manual_score",
        "manual_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a lightweight Q&A benchmark.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_CSV),
        help="Path to benchmark CSV (default: data/processed/qna_eval_set.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Path to write evaluation results CSV (default: data/processed/qna_eval_results.csv).",
    )
    parser.add_argument(
        "--strategy",
        choices=("section_aware", "hybrid_recursive"),
        default="section_aware",
        help="Persistent index strategy / collection name suffix.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Final number of retrieved chunks per question.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input).expanduser().resolve()
    output_csv = Path(args.output).expanduser().resolve()

    if not input_csv.is_file():
        raise SystemExit(f"Benchmark file not found: {input_csv}")

    persist_dir = os.path.abspath(default_rag_chroma_directory())
    collection_name = chroma_collection_name_for_strategy(args.strategy)

    if not os.path.isdir(persist_dir):
        raise SystemExit(
            "Persistent Chroma directory is missing: "
            f"{persist_dir}\nRun scripts/build_rag_index.py first."
        )

    doc_count = persistent_chroma_collection_count(persist_dir, collection_name)
    if doc_count <= 0:
        raise SystemExit(
            f"Persistent collection '{collection_name}' not found or empty in {persist_dir}.\n"
            f"Run: python scripts/build_rag_index.py --strategy {args.strategy}"
        )

    pipeline = RAGPipeline()
    if not pipeline.try_load_persistent_chroma(args.strategy, persist_dir):
        raise SystemExit(
            f"Failed to load persistent Chroma collection '{collection_name}' from {persist_dir}."
        )

    eval_rows = read_eval_rows(input_csv)
    results: List[Dict[str, object]] = []

    total_answered = 0
    total_refusals = 0
    total_sources = 0

    for i, row in enumerate(eval_rows, start=1):
        ticker = str(row.get("ticker", "")).strip().upper()
        question = str(row.get("question", "")).strip()
        should_answer = str(row.get("should_answer", "0")).strip()

        print(f"[{i}/{len(eval_rows)}] {ticker}: {question}")

        debug_result = pipeline.answer_question_with_debug(
            question=question,
            ticker=ticker if ticker else None,
            k=args.k,
        )

        answer = str(debug_result.get("final_answer", "") or "")
        sources = debug_result.get("final_sources") or []
        source_count = len(sources) if isinstance(sources, list) else 0

        a_flag = answered_flag(answer)
        r_flag = refusal_flag(answer)
        expected_to_answer = 1 if should_answer == "1" else 0

        total_answered += a_flag
        total_refusals += r_flag
        total_sources += source_count

        result_row: Dict[str, object] = {
            "ticker": ticker,
            "question": question,
            "expected_section": row.get("expected_section", ""),
            "gold_answer_short": row.get("gold_answer_short", ""),
            "question_type": row.get("question_type", ""),
            "should_answer": should_answer,
            "notes": row.get("notes", ""),
            "model_answer": answer,
            "retrieved_source_summaries": source_summaries_from_debug(debug_result),
            "answered_flag": a_flag,
            "expected_to_answer": expected_to_answer,
            "refusal_flag": r_flag,
            "source_count": source_count,
            "manual_score": "",
            "manual_notes": "",
        }
        results.append(result_row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_results(output_csv, results)

    n = len(results)
    avg_sources = (total_sources / n) if n else 0.0
    print("\n=== Q&A benchmark summary ===")
    print(f"Strategy: {args.strategy}")
    print(f"Collection: {collection_name}")
    print(f"Persist directory: {persist_dir}")
    print(f"Total questions: {n}")
    print(f"Total answered: {total_answered}")
    print(f"Total refusals: {total_refusals}")
    print(f"Average source_count: {avg_sources:.2f}")
    print(f"Output CSV: {output_csv}")


if __name__ == "__main__":
    main()
