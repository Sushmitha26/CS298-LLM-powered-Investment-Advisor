#!/usr/bin/env python3
"""
Phase 1 quantitative evaluation for filing-grounded Ask Filings QA.

This script reuses the existing retrieval and answer paths:
- Retrieval + fallback answer from RAGPipeline.answer_question_with_debug
- Optional llm_grounded synthesis from src.llm.qa_reasoner.grounded_qa_synthesis
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "eval" / "filing_qa_eval.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RESULTS_CSV = DEFAULT_OUTPUT_DIR / "filing_qa_eval_results.csv"
DEFAULT_SUMMARY_CSV = DEFAULT_OUTPUT_DIR / "filing_qa_eval_summary.csv"
DEFAULT_STRATEGY = "section_aware"
DEFAULT_TOP_K = 5


def normalize_text(value: str) -> str:
    """Lowercase + remove punctuation + collapse whitespace."""
    text = str(value or "").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_keywords(raw_keywords: str) -> List[str]:
    return [normalize_text(x) for x in str(raw_keywords or "").split(";") if normalize_text(x)]


def normalize_section(value: str) -> str:
    text = normalize_text(value)
    return text.replace("management discussion and analysis", "mda")


def section_match(expected: str, actual: str) -> bool:
    e = normalize_section(expected)
    a = normalize_section(actual)
    if not e or not a:
        return False
    if e == a:
        return True
    return e in a or a in e


def keyword_coverage_fraction(answer: str, gold_keywords: Sequence[str]) -> float:
    if not gold_keywords:
        return 0.0
    answer_norm = normalize_text(answer)
    if not answer_norm:
        return 0.0
    hits = sum(1 for kw in gold_keywords if kw and kw in answer_norm)
    return hits / len(gold_keywords)


def exact_match_normalized(gold_answer_short: str, final_answer: str) -> int:
    g = normalize_text(gold_answer_short)
    f = normalize_text(final_answer)
    return 1 if g and f and g == f else 0


def safe_join(values: Sequence[str]) -> str:
    return ";".join([str(v).strip() for v in values if str(v).strip()])


def read_eval_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_pipeline(strategy: str) -> Tuple[RAGPipeline, str, str]:
    persist_dir = os.path.abspath(default_rag_chroma_directory())
    collection_name = chroma_collection_name_for_strategy(strategy)
    if not os.path.isdir(persist_dir):
        raise SystemExit(
            f"Persistent Chroma directory missing: {persist_dir}. "
            "Run `python scripts/build_rag_index.py` first."
        )
    doc_count = persistent_chroma_collection_count(persist_dir, collection_name)
    if doc_count <= 0:
        raise SystemExit(
            f"Collection '{collection_name}' not found or empty in {persist_dir}. "
            f"Run: python scripts/build_rag_index.py --strategy {strategy}"
        )
    pipeline = RAGPipeline()
    if not pipeline.try_load_persistent_chroma(strategy, persist_dir):
        raise SystemExit(
            f"Failed to load collection '{collection_name}' from {persist_dir}."
        )
    return pipeline, persist_dir, collection_name


RESULT_FIELDS: List[str] = [
    "ticker",
    "question",
    "question_type",
    "gold_answer_short",
    "gold_keywords",
    "gold_section",
    "gold_doc",
    "answer_source",
    "final_answer",
    "retrieved_chunk_ids",
    "retrieved_sections",
    "retrieved_docs",
    "top_k_used",
    "ticker_correct",
    "section_hit_at_k",
    "keyword_coverage",
    "exact_match_normalized",
    "retrieved_count",
    "notes",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "human_groundedness_score",
    "human_correctness_score",
    "human_usefulness_score",
    "human_comments",
]


SUMMARY_FIELDS: List[str] = [
    "summary_type",
    "group_key",
    "total_questions",
    "avg_ticker_accuracy",
    "avg_section_hit_at_k",
    "avg_keyword_coverage",
    "avg_exact_match_normalized",
    "count_fallback_rule_based",
    "count_llm_grounded",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "section_hit_rate",
    "ticker_accuracy",
]


def _aggregate_rows(rows: List[Dict[str, Any]], summary_type: str, group_key: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "summary_type": summary_type,
            "group_key": group_key,
            "total_questions": 0,
            "avg_ticker_accuracy": 0.0,
            "avg_section_hit_at_k": 0.0,
            "avg_keyword_coverage": 0.0,
            "avg_exact_match_normalized": 0.0,
            "count_fallback_rule_based": 0,
            "count_llm_grounded": 0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "section_hit_rate": 0.0,
            "ticker_accuracy": 0.0,
        }
    avg = lambda key: sum(float(r.get(key, 0.0) or 0.0) for r in rows) / n
    src_counter = Counter(str(r.get("answer_source", "") or "") for r in rows)
    return {
        "summary_type": summary_type,
        "group_key": group_key,
        "total_questions": n,
        "avg_ticker_accuracy": round(avg("ticker_correct"), 4),
        "avg_section_hit_at_k": round(avg("section_hit_at_k"), 4),
        "avg_keyword_coverage": round(avg("keyword_coverage"), 4),
        "avg_exact_match_normalized": round(avg("exact_match_normalized"), 4),
        "count_fallback_rule_based": int(src_counter.get("fallback_rule_based", 0)),
        "count_llm_grounded": int(src_counter.get("llm_grounded", 0)),
        "recall_at_1": round(avg("recall_at_1"), 4),
        "recall_at_3": round(avg("recall_at_3"), 4),
        "recall_at_5": round(avg("recall_at_5"), 4),
        "section_hit_rate": round(avg("section_hit_at_k"), 4),
        "ticker_accuracy": round(avg("ticker_correct"), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate filing-grounded Ask Filings QA.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_CSV),
        help="Path to evaluation dataset CSV (default: data/eval/filing_qa_eval.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for results and summary CSV outputs.",
    )
    parser.add_argument(
        "--strategy",
        choices=("section_aware", "hybrid_recursive"),
        default=DEFAULT_STRATEGY,
        help="Persistent index strategy / collection name suffix.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of retrieved chunks to evaluate per question.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of rows to run (0 = all).",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        default=False,
        help="Enable llm_grounded answer synthesis; otherwise keep fallback_rule_based answer.",
    )
    args = parser.parse_args()
    grounded_qa_fn = None
    if args.use_llm:
        from src.llm.qa_reasoner import grounded_qa_synthesis  # noqa: E402

        grounded_qa_fn = grounded_qa_synthesis

    input_csv = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_csv = output_dir / DEFAULT_RESULTS_CSV.name
    summary_csv = output_dir / DEFAULT_SUMMARY_CSV.name

    if not input_csv.is_file():
        raise SystemExit(f"Evaluation dataset not found: {input_csv}")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be >= 1")

    pipeline, persist_dir, collection_name = _load_pipeline(args.strategy)
    rows = read_eval_rows(input_csv)
    if args.limit > 0:
        rows = rows[: args.limit]

    results: List[Dict[str, Any]] = []
    fallback_count = 0
    llm_count = 0

    for i, row in enumerate(rows, start=1):
        ticker = str(row.get("ticker", "") or "").strip().upper()
        question = str(row.get("question", "") or "").strip()
        question_type = str(row.get("question_type", "") or "").strip()
        gold_answer_short = str(row.get("gold_answer_short", "") or "").strip()
        gold_keywords_raw = str(row.get("gold_keywords", "") or "").strip()
        gold_section = str(row.get("gold_section", "") or "").strip()
        gold_doc = str(row.get("gold_doc", "") or "").strip()
        notes = str(row.get("notes", "") or "").strip()

        print(f"[{i}/{len(rows)}] {ticker} | {question}")

        base_result: Dict[str, Any] = {
            "ticker": ticker,
            "question": question,
            "question_type": question_type,
            "gold_answer_short": gold_answer_short,
            "gold_keywords": gold_keywords_raw,
            "gold_section": gold_section,
            "gold_doc": gold_doc,
            "answer_source": "fallback_rule_based",
            "final_answer": "",
            "retrieved_chunk_ids": "",
            "retrieved_sections": "",
            "retrieved_docs": "",
            "top_k_used": args.top_k,
            "ticker_correct": 0,
            "section_hit_at_k": 0,
            "keyword_coverage": 0.0,
            "exact_match_normalized": 0,
            "retrieved_count": 0,
            "notes": notes,
            "recall_at_1": 0,
            "recall_at_3": 0,
            "recall_at_5": 0,
            "human_groundedness_score": "",
            "human_correctness_score": "",
            "human_usefulness_score": "",
            "human_comments": "",
        }

        try:
            debug_result = pipeline.answer_question_with_debug(
                question=question,
                ticker=ticker if ticker else None,
                k=args.top_k,
            )
            fallback_answer = str(debug_result.get("final_answer", "") or "").strip()
            retrieved = debug_result.get("retrieved_chunks") or []
            if not isinstance(retrieved, list):
                retrieved = []

            answer_source = "fallback_rule_based"
            final_answer = fallback_answer

            if args.use_llm and grounded_qa_fn is not None and retrieved:
                grounded = grounded_qa_fn(
                    ticker=ticker,
                    question=question,
                    retrieved_chunks=retrieved,
                )
                grounded_answer = str(grounded.get("answer", "") or "").strip()
                if bool(grounded.get("_ok")) and grounded_answer:
                    answer_source = "llm_grounded"
                    final_answer = grounded_answer

            chunk_ids: List[str] = []
            sections: List[str] = []
            docs: List[str] = []
            tickers: List[str] = []
            for ch in retrieved:
                if not isinstance(ch, dict):
                    continue
                chunk_ids.append(str(ch.get("chunk_id", "") or ""))
                sections.append(str(ch.get("section_title", "") or ""))
                doc_name = str(ch.get("filename", "") or "")
                if not doc_name:
                    filing_year = str(ch.get("filing_year", "") or "")
                    doc_name = filing_year
                docs.append(doc_name)
                tickers.append(str(ch.get("ticker", "") or "").strip().upper())

            ranked_sections = sections
            section_hit = int(any(section_match(gold_section, s) for s in ranked_sections))
            r1 = int(any(section_match(gold_section, s) for s in ranked_sections[:1]))
            r3 = int(any(section_match(gold_section, s) for s in ranked_sections[:3]))
            r5 = int(any(section_match(gold_section, s) for s in ranked_sections[:5]))

            ticker_correct = 0
            if tickers:
                ticker_correct = int(all(t == ticker for t in tickers if t))

            kw_list = parse_keywords(gold_keywords_raw)
            kw_cov = keyword_coverage_fraction(final_answer, kw_list)
            exact_norm = exact_match_normalized(gold_answer_short, final_answer)

            base_result.update(
                {
                    "answer_source": answer_source,
                    "final_answer": final_answer,
                    "retrieved_chunk_ids": safe_join(chunk_ids),
                    "retrieved_sections": safe_join(sections),
                    "retrieved_docs": safe_join(docs),
                    "ticker_correct": ticker_correct,
                    "section_hit_at_k": section_hit,
                    "keyword_coverage": round(kw_cov, 4),
                    "exact_match_normalized": exact_norm,
                    "retrieved_count": len(retrieved),
                    "recall_at_1": r1,
                    "recall_at_3": r3,
                    "recall_at_5": r5,
                }
            )
        except Exception as ex:
            base_result["final_answer"] = f"Evaluation error: {ex}"
            base_result["notes"] = (notes + " | " if notes else "") + f"eval_error={ex}"

        if base_result["answer_source"] == "llm_grounded":
            llm_count += 1
        else:
            fallback_count += 1
        results.append(base_result)

    write_csv(output_csv, results, RESULT_FIELDS)

    summary_rows: List[Dict[str, Any]] = []
    summary_rows.append(_aggregate_rows(results, "overall", "all"))

    by_qtype: Dict[str, List[Dict[str, Any]]] = {}
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_qtype.setdefault(str(r.get("question_type", "") or "(none)"), []).append(r)
        by_ticker.setdefault(str(r.get("ticker", "") or "(none)"), []).append(r)
        by_source.setdefault(str(r.get("answer_source", "") or "(none)"), []).append(r)

    for key, group in sorted(by_qtype.items()):
        summary_rows.append(_aggregate_rows(group, "question_type", key))
    for key, group in sorted(by_ticker.items()):
        summary_rows.append(_aggregate_rows(group, "ticker", key))
    for key, group in sorted(by_source.items()):
        summary_rows.append(_aggregate_rows(group, "answer_source", key))

    write_csv(summary_csv, summary_rows, SUMMARY_FIELDS)

    overall = summary_rows[0]
    print("\n=== Filing QA evaluation summary ===")
    print(f"Strategy: {args.strategy}")
    print(f"Collection: {collection_name}")
    print(f"Persist directory: {persist_dir}")
    print(f"Total questions: {overall['total_questions']}")
    print(f"Ticker accuracy: {overall['avg_ticker_accuracy']:.4f}")
    print(f"Section hit@k: {overall['avg_section_hit_at_k']:.4f}")
    print(f"Keyword coverage: {overall['avg_keyword_coverage']:.4f}")
    print(f"Exact match: {overall['avg_exact_match_normalized']:.4f}")
    print(f"Recall@1: {overall['recall_at_1']:.4f}")
    print(f"Recall@3: {overall['recall_at_3']:.4f}")
    print(f"Recall@5: {overall['recall_at_5']:.4f}")
    print(f"Fallback answers: {fallback_count}")
    print(f"LLM-grounded answers: {llm_count}")
    print(f"Output CSV: {output_csv}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
