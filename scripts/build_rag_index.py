#!/usr/bin/env python3
"""
Build a persistent on-disk Chroma index for the Q&A RAG module.

Example:
    python scripts/build_rag_index.py --strategy section_aware
    python scripts/build_rag_index.py --strategy hybrid_recursive --max-chunks-per-ticker 0

Then start the Streamlit app; it loads the index from ``data/processed/rag_chroma/`` by default
(override with env ``RAG_CHROMA_DIR``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project root (parent of ``scripts/``)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.document_store import (  # noqa: E402
    balance_chunks_by_ticker,
    chunk_documents,
    load_raw_documents,
)
from src.rag.pipeline import (  # noqa: E402
    RAGPipeline,
    chroma_collection_name_for_strategy,
    default_rag_chroma_directory,
    rag_manifest_path,
)


def _parse_max_chunks_env() -> int:
    """
    Parse optional env override for per-ticker cap.

    Supported:
    - unset -> 0 (no cap, default full coverage)
    - integer string (e.g., "500", "1000")
    - "none" / "unlimited" / "all" / "no_cap" -> 0
    """
    raw = str(os.getenv("RAG_MAX_CHUNKS_PER_TICKER", "0")).strip().lower()
    if raw in {"", "none", "unlimited", "all", "no_cap"}:
        return 0
    try:
        return int(raw)
    except Exception:
        print(
            "Invalid RAG_MAX_CHUNKS_PER_TICKER; expected integer or none/unlimited/all/no_cap. "
            "Falling back to 0 (no cap).",
            file=sys.stderr,
        )
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persistent Chroma RAG index.")
    parser.add_argument(
        "--strategy",
        choices=("section_aware", "hybrid_recursive"),
        default="section_aware",
        help="Chunking strategy (Chroma collection filings_<strategy>).",
    )
    parser.add_argument(
        "--max-chunks-per-ticker",
        type=int,
        default=_parse_max_chunks_env(),
        metavar="N",
        help=(
            "Per-ticker cap after chunking (0 = no cap, index all chunks). "
            "Default from RAG_MAX_CHUNKS_PER_TICKER env (unset => 0)."
        ),
    )
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Chroma persist directory (default: data/processed/rag_chroma or RAG_CHROMA_DIR).",
    )
    args = parser.parse_args()

    persist = os.path.abspath(os.path.expanduser(args.persist_dir or default_rag_chroma_directory()))
    collection = chroma_collection_name_for_strategy(args.strategy)
    max_cap: int | None = None if args.max_chunks_per_ticker <= 0 else int(args.max_chunks_per_ticker)

    docs = load_raw_documents()
    if not docs:
        print("No PDF reports found (expected under data/raw/reports). Exiting.", file=sys.stderr)
        sys.exit(1)

    chunks = chunk_documents(docs, chunk_size=1500, overlap=200, strategy=args.strategy)
    total_raw = len(chunks)
    balanced, per_ticker_indexed, _ = balance_chunks_by_ticker(chunks, max_cap)

    os.makedirs(persist, exist_ok=True)
    pipeline = RAGPipeline()
    pipeline.build_persistent_vector_store(
        balanced,
        persist_directory=persist,
        collection_name=collection,
        replace_collection=True,
    )

    manifest = {
        "chunking_strategy": args.strategy,
        "collection_name": collection,
        "persist_directory": persist,
        "total_chunks": len(balanced),
        "raw_chunks_before_balance": total_raw,
        "chunks_per_ticker": per_ticker_indexed,
        "max_chunks_per_ticker": max_cap,
        "embedding_model": pipeline.embedding_model_name,
    }
    mpath = rag_manifest_path(persist, args.strategy)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("=== RAG index build complete ===\n")
    print(f"Chunking strategy:     {args.strategy}")
    print(f"Collection name:       {collection}")
    print(f"Persist directory:     {persist}")
    print(f"Manifest written:      {mpath}")
    print(f"Embedding model:       {pipeline.embedding_model_name}")
    print(f"Total chunks indexed:  {len(balanced)}")
    print(f"Raw chunks (pre-cap):  {total_raw}")
    print(f"Max per ticker:        {max_cap if max_cap is not None else 'none'}")
    print("\nChunks per ticker:")
    for t, n in sorted(per_ticker_indexed.items()):
        print(f"  {t}: {n}")


if __name__ == "__main__":
    main()
