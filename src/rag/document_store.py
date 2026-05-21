from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

try:
    import pypdf
except ImportError:
    pypdf = None

logger = logging.getLogger(__name__)

# Expected flat filenames: TICKER_10K_YYYY.pdf (e.g. AAPL_10K_2025.pdf)
_REPORT_FILENAME_RE = re.compile(r"^([^_]+)_10K_(\d{4})\.pdf$", re.IGNORECASE)

# Heuristic 10-K section boundaries (favor ITEM lines + curated phrases; reject cover/legal noise)
# Matches e.g. "ITEM 1.", "ITEM 1A.", "ITEM 7. MANAGEMENT'S DISCUSSION"
_ITEM_HEADING_RE = re.compile(r"^ITEM\s+\d+[A-Z]?[\.\:]?\s*", re.IGNORECASE)

# Non-ITEM lines must contain one of these (case-insensitive) and pass length / noise filters.
_CURATED_SECTION_PHRASES: Tuple[str, ...] = (
    "risk factors",
    "business",
    "management's discussion",
    "management’s discussion",  # curly apostrophe
    "md&a",
    "financial statements and supplementary data",
    "financial statements",
    "properties",
    "legal proceedings",
    "controls and procedures",
    "market for registrant's common equity",
    "market for registrant’s common equity",
    "quantitative and qualitative disclosures",
    "mine safety",
)

# Reject obvious cover page / SEC boilerplate (substring match on normalized line)
_NOISE_SUBSTRINGS: Tuple[str, ...] = (
    "united states",
    "securities and exchange commission",
    "form 10-k",
    "form 10k",
    "commission file number",
    "washington, d.c.",
    "washington, dc",
    "pursuant to section",
    "pursuant to the securities exchange act",
)

# Heading length bounds (characters) — real titles are usually short; long lines are narrative text
_HEADING_MAX_LEN_ITEM = 200
_HEADING_MAX_LEN_NON_ITEM = 120
_HEADING_MIN_LEN_NON_ITEM = 10
_MAX_WORDS_NON_ITEM = 22

ChunkStrategy = Literal["section_aware", "hybrid_recursive"]


@dataclass
class Document:
    text: str
    metadata: Dict[str, Any]


def balance_chunks_by_ticker(
    chunks: List[Document],
    max_per_ticker: Optional[int],
) -> Tuple[List[Document], Dict[str, int], Dict[str, int]]:
    """
    Group chunks by metadata ``ticker`` and keep up to ``max_per_ticker`` per company (stable order).

    ``max_per_ticker`` of ``None`` or ``<= 0`` means no cap — all chunks are kept.

    Returns:
        (chunks_to_index, counts_after_selection_by_ticker, raw_counts_by_ticker)
    """
    raw_counts: Dict[str, int] = defaultdict(int)
    for c in chunks:
        t = str(c.metadata.get("ticker", "UNKNOWN")).strip().upper() or "UNKNOWN"
        raw_counts[t] += 1
    raw_sorted = dict(sorted(raw_counts.items()))

    if max_per_ticker is None or max_per_ticker <= 0:
        return chunks, raw_sorted.copy(), raw_sorted

    by_ticker: Dict[str, List[Document]] = defaultdict(list)
    for c in chunks:
        t = str(c.metadata.get("ticker", "UNKNOWN")).strip().upper() or "UNKNOWN"
        by_ticker[t].append(c)

    balanced: List[Document] = []
    final_counts: Dict[str, int] = {}
    for t in sorted(by_ticker.keys()):
        take = by_ticker[t][: int(max_per_ticker)]
        balanced.extend(take)
        final_counts[t] = len(take)
    return balanced, final_counts, raw_sorted


def _parse_report_metadata(pdf_path: Path) -> Dict[str, Any]:
    """
    Infer metadata from a report filename (TICKER_10K_YYYY.pdf).

    Returns keys: ticker, filing_type, filing_year (may be None if not parseable),
    filename, filepath. Also sets year for backward compatibility with RAG pipeline.
    """
    filename = pdf_path.name
    filepath = str(pdf_path.resolve())
    ticker = "UNKNOWN"
    filing_type: Optional[str] = None
    filing_year: Optional[int] = None

    m = _REPORT_FILENAME_RE.match(filename)
    if m:
        ticker = m.group(1).strip().upper()
        filing_year = int(m.group(2))
        filing_type = "10-K"
    else:
        logger.warning(
            "Filename does not match TICKER_10K_YYYY.pdf: %s — using fallback parsing",
            filename,
        )
        parts = filename.rsplit(".", 1)
        stem = parts[0] if parts else filename
        tokens = stem.split("_")
        if tokens:
            ticker = tokens[0].strip().upper() or "UNKNOWN"
        if len(tokens) >= 2 and tokens[1].upper() == "10K":
            filing_type = "10-K"
        ym = re.search(r"(20\d{2})", filename)
        if ym:
            filing_year = int(ym.group(1))

    # Avoid None in metadata (vector stores / Chroma expect scalar types).
    year_for_store = filing_year if filing_year is not None else -1

    meta: Dict[str, Any] = {
        "ticker": ticker,
        "filing_type": filing_type or "unknown",
        "filing_year": year_for_store,
        "filename": filename,
        "filepath": filepath,
        # Backward compatibility for src/rag/pipeline.py (uses "year" in filters/context)
        "year": year_for_store,
        "source_file": filename,
    }
    return meta


def _chunk_metadata_for_slice(
    doc_metadata: Dict[str, Any],
    chunk_index: int,
    char_start: int,
    char_end: int,
    chunk_text: str,
    *,
    chunk_strategy: str = "fixed",
    section_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build metadata for one chunk: copy document fields and add chunk-specific keys.

    char_start / char_end follow Python slicing: chunk text equals doc.text[char_start:char_end]
    (char_end is exclusive).
    """
    meta = doc_metadata.copy()
    ticker = str(meta.get("ticker", "UNKNOWN"))
    filing_year = meta.get("filing_year", -1)

    meta["chunk_index"] = chunk_index
    meta["chunk_id"] = f"{ticker}_{filing_year}_{chunk_index}"
    meta["char_start"] = char_start
    meta["char_end"] = char_end
    meta["chunk_length"] = len(chunk_text)

    # Ensure core document fields are present on every chunk (for clarity / downstream tools).
    meta.setdefault("ticker", ticker)
    meta.setdefault("filename", meta.get("source_file", ""))
    meta.setdefault("filepath", "")
    meta.setdefault("filing_type", "unknown")
    meta.setdefault("filing_year", filing_year)

    meta["chunk_strategy"] = chunk_strategy
    # Vector stores prefer strings over None
    meta["section_title"] = (section_title or "").strip()

    return meta


def load_raw_documents(base_path: Path | str | None = None) -> List[Document]:
    """
    Load PDF documents from the data/raw/reports directory.

    Args:
        base_path: Project root directory. If None, inferred from this file's location.

    Returns:
        List of Document objects containing extracted text and metadata.
    """
    if pypdf is None:
        raise ImportError("pypdf is required to load PDF documents. Please install it via pip.")

    if base_path is None:
        project_root = Path(__file__).resolve().parents[2]
    else:
        project_root = Path(base_path)

    reports_dir = project_root / "data" / "raw" / "reports"

    if not reports_dir.exists():
        logger.warning("Reports directory not found at %s", reports_dir)
        return []

    pdf_files = sorted(reports_dir.glob("*.pdf"))
    logger.info("Found %d PDF file(s) in %s", len(pdf_files), reports_dir)

    documents: List[Document] = []

    for pdf_file in pdf_files:
        metadata = _parse_report_metadata(pdf_file)
        logger.info(
            "Loading %s | ticker=%s filing_type=%s filing_year=%s",
            metadata["filename"],
            metadata["ticker"],
            metadata["filing_type"],
            metadata["filing_year"],
        )

        try:
            reader = pypdf.PdfReader(pdf_file)
        except Exception as e:
            logger.exception("Skipping unreadable PDF %s: %s", pdf_file.name, e)
            continue

        text_parts: List[str] = []
        try:
            for page in reader.pages:
                try:
                    extracted = page.extract_text()
                except Exception as pe:
                    logger.warning("Page extract failed in %s: %s", pdf_file.name, pe)
                    extracted = None
                if extracted:
                    text_parts.append(extracted)
        except Exception as e:
            logger.exception("Failed reading pages from %s: %s", pdf_file.name, e)
            continue

        full_text = "\n".join(text_parts)

        if not full_text.strip():
            logger.warning("No text extracted from %s (skipped)", pdf_file.name)
            continue

        documents.append(Document(text=full_text, metadata=metadata))
        logger.info(
            "Loaded %s: %d characters | ticker=%s filing_type=%s filing_year=%s",
            metadata["filename"],
            len(full_text),
            metadata["ticker"],
            metadata["filing_type"],
            metadata["filing_year"],
        )

    logger.info("Successfully loaded %d document(s).", len(documents))
    return documents


def _normalize_heading_line(s: str) -> str:
    """Lowercase, collapse whitespace — for noise substring checks."""
    return " ".join(s.lower().split())


def _alnum_ratio(s: str) -> float:
    """Share of letters+digits vs total length (reject punctuation-heavy boilerplate)."""
    if not s:
        return 0.0
    n = sum(1 for c in s if c.isalnum())
    return n / len(s)


def _is_noise_heading_line(stripped: str) -> bool:
    """Cover page / legal / administrative lines we do not want as section breaks."""
    norm = _normalize_heading_line(stripped)
    for frag in _NOISE_SUBSTRINGS:
        if frag in norm:
            return True
    # Very short all-caps fragments (e.g. "UNITED STATES") — but keep ITEM / curated titles
    letters = "".join(c for c in stripped if c.isalpha())
    if letters and letters == letters.upper() and len(letters) < 18:
        lowered = stripped.lower()
        if _ITEM_HEADING_RE.match(stripped):
            return False
        if any(p in lowered for p in _CURATED_SECTION_PHRASES):
            return False
        return True
    return False


def _is_meaningful_section_heading(line: str) -> bool:
    """
    Heuristic 10-K section start: prefer ITEM … lines, else curated phrases.

    Does not treat generic ALL CAPS lines as headings (reduces cover-page noise).
    """
    stripped = line.strip()
    if len(stripped) < 4:
        return False

    if len(stripped) > _HEADING_MAX_LEN_ITEM:
        return False

    if _is_noise_heading_line(stripped):
        return False

    if _alnum_ratio(stripped) < 0.35:
        return False

    # Strong signal: SEC-style ITEM headings
    if _ITEM_HEADING_RE.match(stripped):
        return len(stripped) <= _HEADING_MAX_LEN_ITEM

    # Weaker signal: single-line title containing a known section phrase
    if len(stripped) > _HEADING_MAX_LEN_NON_ITEM or len(stripped) < _HEADING_MIN_LEN_NON_ITEM:
        return False

    word_count = len(stripped.split())
    if word_count > _MAX_WORDS_NON_ITEM:
        return False

    lowered = stripped.lower()
    for phrase in _CURATED_SECTION_PHRASES:
        if phrase in lowered:
            # Extra guard: avoid matching narrative that mentions "business" in passing
            if phrase in ("business",) and "item" not in lowered and len(stripped) > 80:
                return False
            return True

    return False


def _iter_lines_with_offsets(text: str) -> Iterable[Tuple[int, int, str]]:
    """Yield (line_start, line_end_without_newline, line_content) for each line."""
    pos = 0
    n = len(text)
    while pos <= n:
        nl = text.find("\n", pos)
        if nl == -1:
            if pos < n:
                yield pos, n, text[pos:n]
            break
        yield pos, nl, text[pos:nl]
        pos = nl + 1


def _section_spans(text: str) -> List[Tuple[str, int, int]]:
    """
    Split full document text into (section_title, start, end_exclusive) spans.
    section_title is empty when no heading was detected for that span (e.g. preamble).
    """
    if not text:
        return []

    sections: List[Tuple[str, int, int]] = []
    section_start = 0
    current_title = ""

    for line_start, _line_end, line_text in _iter_lines_with_offsets(text):
        if not _is_meaningful_section_heading(line_text):
            continue
        if line_start > section_start:
            sections.append((current_title, section_start, line_start))
        current_title = line_text.strip()[:200]
        section_start = line_start

    if section_start < len(text):
        sections.append((current_title, section_start, len(text)))

    if not sections:
        sections.append(("", 0, len(text)))

    return sections


def _iter_fixed_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> Iterable[Tuple[int, int, str]]:
    """
    Fixed-size chunking with overlap and soft breaks (same rules as baseline).

    Yields (char_start, char_end_exclusive, chunk_text) relative to `text`.
    """
    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            lookback_limit = max(start, end - int(chunk_size * 0.1))
            last_newline = text.rfind("\n", lookback_limit, end)
            if last_newline != -1:
                end = last_newline + 1
            else:
                last_space = text.rfind(" ", lookback_limit, end)
                if last_space != -1:
                    end = last_space + 1

        yield start, end, text[start:end]

        start += chunk_size - overlap
        if start >= end:
            start = end


def _paragraph_local_spans(text: str) -> List[Tuple[int, int]]:
    """
    Split a section into paragraph blocks using blank-line boundaries (\\n + optional space + \\n).

    Returns (start, end_exclusive) spans relative to ``text``, preserving order. Skips runs of
    only whitespace between blocks.
    """
    n = len(text)
    if n == 0:
        return []

    spans: List[Tuple[int, int]] = []
    pos = 0
    while pos < n:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        if pos >= n:
            break
        m = re.search(r"\n\s*\n+", text[pos:])
        if m:
            end = pos + m.start()
            if end > pos:
                spans.append((pos, end))
            pos = pos + m.end()
        else:
            spans.append((pos, n))
            break
    return spans


def _append_hybrid_recursive_slice(
    out: List[Document],
    doc_metadata: Dict[str, Any],
    chunk_idx: List[int],
    blob: str,
    abs_start: int,
    chunk_size: int,
    overlap: int,
    section_title: Optional[str],
) -> None:
    """
    Emit one or more chunks for ``blob`` at global offset ``abs_start``.

    If ``blob`` fits in ``chunk_size``, one chunk; otherwise reuse fixed-size + overlap splitting.
    """
    if not blob:
        return
    if len(blob) <= chunk_size:
        abs_end = abs_start + len(blob)
        meta = _chunk_metadata_for_slice(
            doc_metadata,
            chunk_idx[0],
            abs_start,
            abs_end,
            blob,
            chunk_strategy="hybrid_recursive",
            section_title=section_title,
        )
        out.append(Document(text=blob, metadata=meta))
        chunk_idx[0] += 1
        return

    for local_start, local_end, chunk_text in _iter_fixed_chunks(blob, chunk_size, overlap):
        g0 = abs_start + local_start
        g1 = abs_start + local_end
        meta = _chunk_metadata_for_slice(
            doc_metadata,
            chunk_idx[0],
            g0,
            g1,
            chunk_text,
            chunk_strategy="hybrid_recursive",
            section_title=section_title,
        )
        out.append(Document(text=chunk_text, metadata=meta))
        chunk_idx[0] += 1


def _chunk_document_hybrid_recursive(
    doc: Document,
    chunk_size: int,
    overlap: int,
) -> List[Document]:
    """
    Section boundaries → paragraph groups → merge up to ``chunk_size`` → fixed fallback if needed.
    """
    full_text = doc.text
    if not full_text:
        return []

    out: List[Document] = []
    chunk_idx = [0]

    for section_title, sec_start, sec_end in _section_spans(full_text):
        section_text = full_text[sec_start:sec_end]
        if not section_text.strip():
            continue
        title_for_meta = section_title or None

        para_spans = _paragraph_local_spans(section_text)
        if not para_spans:
            para_spans = [(0, len(section_text))]

        group_start: Optional[int] = None
        group_end: Optional[int] = None

        for ps, pe in para_spans:
            if not section_text[ps:pe].strip():
                continue
            if group_start is None:
                group_start, group_end = ps, pe
                continue
            # Try to extend group through ``pe`` while staying under chunk_size.
            if pe - group_start <= chunk_size:
                group_end = pe
            else:
                _append_hybrid_recursive_slice(
                    out,
                    doc.metadata,
                    chunk_idx,
                    section_text[group_start:group_end],
                    sec_start + group_start,
                    chunk_size,
                    overlap,
                    title_for_meta,
                )
                group_start, group_end = ps, pe

        if group_start is not None and group_end is not None:
            _append_hybrid_recursive_slice(
                out,
                doc.metadata,
                chunk_idx,
                section_text[group_start:group_end],
                sec_start + group_start,
                chunk_size,
                overlap,
                title_for_meta,
            )

    return out


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1500,
    overlap: int = 200,
    strategy: ChunkStrategy = "section_aware",
) -> List[Document]:
    """
    Split documents into smaller chunks for embedding.

    Args:
        documents: List of full-text Documents.
        chunk_size: Target size of each chunk in characters.
        overlap: Number of overlapping characters between chunks.
        strategy:
            - "section_aware": split on heuristic headings, then apply fixed chunking per section.
            - "hybrid_recursive": sections → paragraph merge up to ``chunk_size`` → fixed+overlap if needed.

    Returns:
        List of chunked Document objects.
    """
    if strategy not in ("section_aware", "hybrid_recursive"):
        raise ValueError(
            f"Unknown chunking strategy: {strategy!r}. "
            "Use 'section_aware' or 'hybrid_recursive'."
        )

    chunked_docs: List[Document] = []

    for doc in documents:
        text = doc.text
        if not text:
            continue

        chunk_idx = 0

        if strategy == "section_aware":
            for section_title, sec_start, sec_end in _section_spans(text):
                section_text = text[sec_start:sec_end]
                if not section_text.strip():
                    continue
                title_for_meta = section_title or None
                for local_start, local_end, chunk_text in _iter_fixed_chunks(
                    section_text, chunk_size, overlap
                ):
                    g_start = sec_start + local_start
                    g_end = sec_start + local_end
                    chunk_metadata = _chunk_metadata_for_slice(
                        doc.metadata,
                        chunk_idx,
                        g_start,
                        g_end,
                        chunk_text,
                        chunk_strategy="section_aware",
                        section_title=title_for_meta,
                    )
                    chunked_docs.append(Document(text=chunk_text, metadata=chunk_metadata))
                    chunk_idx += 1
        else:
            hybrid_chunks = _chunk_document_hybrid_recursive(doc, chunk_size, overlap)
            chunked_docs.extend(hybrid_chunks)

    return chunked_docs


def _summarize_chunk_metadata(meta: Dict[str, Any]) -> str:
    """Short one-line description for smoke tests / debugging."""
    keys = (
        "chunk_id",
        "ticker",
        "chunk_strategy",
        "section_title",
        "filename",
        "filepath",
        "filing_type",
        "filing_year",
        "chunk_index",
        "char_start",
        "char_end",
        "chunk_length",
    )
    parts = [f"{k}={meta.get(k)!r}" for k in keys if k in meta]
    return " | ".join(parts)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    print("=== document_store.py smoke test ===\n")
    try:
        loaded = load_raw_documents()
    except ImportError as e:
        print(f"Skip load: {e}")
        raise SystemExit(1) from e

    print(f"\n--- Summary: {len(loaded)} document(s) loaded ---\n")
    for i, doc in enumerate(loaded, start=1):
        meta = doc.metadata
        print(
            f"{i}. {meta.get('filename')} | "
            f"ticker={meta.get('ticker')} | "
            f"filing_type={meta.get('filing_type')} | "
            f"filing_year={meta.get('filing_year')} | "
            f"chars={len(doc.text)}"
        )

    strategies: Tuple[str, ...] = ("section_aware", "hybrid_recursive")

    for strat in strategies:
        chunks = chunk_documents(loaded, chunk_size=1500, overlap=200, strategy=strat)  # type: ignore[arg-type]
        print(f"\n--- Strategy={strat!r}: {len(chunks)} chunk(s) ---")
        print("--- First 5 chunks (metadata summary) ---\n")
        for j, ch in enumerate(chunks[:5], start=1):
            print(f"{j}. {_summarize_chunk_metadata(ch.metadata)}")

        seen_titles: List[str] = []
        for ch in chunks:
            t = (ch.metadata.get("section_title") or "").strip()
            if t and t not in seen_titles:
                seen_titles.append(t)
            if len(seen_titles) >= 10:
                break
        print(f"\n--- First 10 unique section_title values ({strat}) ---\n")
        if not seen_titles:
            print("(none detected)\n")
        else:
            for i, title in enumerate(seen_titles, start=1):
                print(f"{i}. {title}")
            print()
