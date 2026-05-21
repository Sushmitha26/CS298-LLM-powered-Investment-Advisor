import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.rag.document_store import Document

logger = logging.getLogger(__name__)

# First-stage retrieval pool size before dedupe + heuristic rerank → final k chunks.
TOP_K_INITIAL = 12
# Near-duplicate detection: same ticker + identical normalized text, or long chunks sharing this prefix.
_NEAR_DUP_PREFIX_LEN = 120
# Same-ticker overlap vs already-selected chunks (diversity pass).
_OVERLAP_PREFIX_VS_PICKED = 88
# If a lower-ranked chunk scores within this margin of a higher one, prefer a new section_title.
_SCORE_SIMILAR_FOR_DIVERSITY = 0.35
_DIVERSITY_LOOKAHEAD = 8
# Adjacent chunk_index + same section: keep both only if candidate beats kept neighbor on keyword overlap by this margin.
_ADJ_SECTION_KW_MARGIN = 0.4
# Bonus terms in section_title (lowercased) for reranking.
_SECTION_TITLE_BONUS_TERMS: Tuple[str, ...] = (
    "business",
    "risk factors",
    "management",
    "financial statements",
)
_HEADING_ONLY_PENALTY = 0.9
_SHORT_CHUNK_PENALTY = 0.6
_ANSWERABLE_CHUNK_BONUS = 0.7
_NEIGHBOR_EXPANSION_MAX = 1

try:
    from langchain_community.embeddings import OpenAIEmbeddings
    from langchain_community.vectorstores import Chroma
    from openai import OpenAI
except ImportError:
    OpenAIEmbeddings = None
    Chroma = None
    OpenAI = None


def project_root_path() -> Path:
    """Repository root (parent of ``src``)."""
    return Path(__file__).resolve().parent.parent.parent


def default_rag_chroma_directory() -> str:
    """On-disk Chroma root. Override with env ``RAG_CHROMA_DIR``."""
    override = os.getenv("RAG_CHROMA_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return str(project_root_path() / "data" / "processed" / "rag_chroma")


def chroma_collection_name_for_strategy(strategy: str) -> str:
    """
    One Chroma collection per chunking strategy, e.g. ``filings_section_aware``.

    Supported keys: ``fixed``, ``section_aware``, ``hybrid_recursive`` (and hyphen variants).
    """
    s = strategy.strip().lower().replace("-", "_")
    known = ("fixed", "section_aware", "hybrid_recursive")
    if s not in known:
        s = "section_aware"
    return f"filings_{s}"


def rag_manifest_path(persist_directory: str, strategy: str) -> str:
    safe = strategy.strip().lower().replace("-", "_").replace(os.sep, "")
    return os.path.join(persist_directory, f"manifest_{safe}.json")


def read_rag_manifest(persist_directory: str, strategy: str) -> Optional[Dict[str, Any]]:
    path = rag_manifest_path(persist_directory, strategy)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def persistent_chroma_collection_count(persist_directory: str, collection_name: str) -> int:
    """Return document count for a collection, or 0 if missing / unreadable."""
    if not persist_directory or not os.path.isdir(persist_directory):
        return 0
    try:
        import chromadb

        client = chromadb.PersistentClient(path=persist_directory)
        coll = client.get_collection(name=collection_name)
        return int(coll.count())
    except Exception:
        return 0


def delete_chroma_collection_if_exists(persist_directory: str, collection_name: str) -> None:
    """Remove a collection so ``from_texts`` can recreate it cleanly."""
    if not os.path.isdir(persist_directory):
        return
    try:
        import chromadb

        client = chromadb.PersistentClient(path=persist_directory)
        client.delete_collection(collection_name)
    except Exception:
        pass

class RAGPipeline:
    """
    Orchestrates the Retrieval-Augmented Generation (RAG) flow:
    1. Embeds documents into a vector store.
    2. Retrieves relevant context for a query.
    3. Generates an answer using an LLM.
    """

    def __init__(self, embedding_model_name: str = "text-embedding-3-small") -> None:
        """
        Initialize the RAG pipeline with embeddings and vector store.
        
        Args:
            embedding_model_name: Name of the OpenAI embedding model to use.
        """
        if OpenAIEmbeddings is None:
            raise ImportError("LangChain or OpenAI dependencies missing.")

        if not os.getenv("OPENAI_API_KEY"):
            print("Warning: OPENAI_API_KEY not found in environment variables.")

        self.embedding_model_name = embedding_model_name
        self.embeddings = OpenAIEmbeddings(model=embedding_model_name)
        self.vector_store: Optional[Chroma] = None
        self.client = OpenAI()

        # Filled when using persistent Chroma (see ``try_load_persistent_chroma``).
        self.chroma_persist_directory: str = ""
        self.chroma_collection_name: str = ""
        # Set by Streamlit ``get_rag_pipeline`` after loading (UI hints).
        self.rag_index_loaded: bool = False
        self.rag_status_message: str = ""

        # TODO: Support other embedding backends (e.g., HuggingFace) in the future.

    def build_persistent_vector_store(
        self,
        documents: List[Document],
        persist_directory: str,
        collection_name: str,
        *,
        replace_collection: bool = True,
    ) -> None:
        """
        Embed ``documents`` and write to on-disk Chroma (used by ``scripts/build_rag_index.py``).

        Args:
            documents: Chunked ``Document`` objects.
            persist_directory: Chroma persist root (e.g. ``data/processed/rag_chroma``).
            collection_name: e.g. ``filings_section_aware``.
            replace_collection: If True, delete an existing collection with the same name first.
        """
        if Chroma is None:
            raise ImportError("LangChain Chroma is not available.")
        if not documents:
            logger.warning("No documents provided; skipping vector store build.")
            self.vector_store = None
            return

        os.makedirs(persist_directory, exist_ok=True)
        if replace_collection:
            delete_chroma_collection_if_exists(persist_directory, collection_name)

        texts = [doc.text for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self.vector_store = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        if hasattr(self.vector_store, "persist"):
            try:
                self.vector_store.persist()
            except Exception as ex:
                logger.debug("Chroma persist() skipped: %s", ex)

        self.chroma_persist_directory = persist_directory
        self.chroma_collection_name = collection_name
        logger.info(
            "Persistent Chroma built: %d chunks → %s / %s",
            len(documents),
            persist_directory,
            collection_name,
        )

    def try_load_persistent_chroma(
        self,
        strategy: str,
        persist_directory: Optional[str] = None,
    ) -> bool:
        """
        Open an existing on-disk Chroma collection for ``strategy``.

        Returns:
            True if a non-empty collection was opened.
        """
        if Chroma is None:
            raise ImportError("LangChain Chroma is not available.")

        pd = persist_directory or default_rag_chroma_directory()
        cn = chroma_collection_name_for_strategy(strategy)
        self.chroma_persist_directory = os.path.abspath(pd)
        self.chroma_collection_name = cn

        n = persistent_chroma_collection_count(self.chroma_persist_directory, cn)
        if n <= 0:
            self.vector_store = None
            return False

        try:
            try:
                self.vector_store = Chroma(
                    persist_directory=self.chroma_persist_directory,
                    embedding=self.embeddings,
                    collection_name=cn,
                )
            except TypeError:
                self.vector_store = Chroma(
                    persist_directory=self.chroma_persist_directory,
                    embedding_function=self.embeddings,
                    collection_name=cn,
                )
        except Exception as ex:
            logger.exception("Failed to open persistent Chroma collection %r: %s", cn, ex)
            self.vector_store = None
            return False
        return True

    def build_vector_store(self, documents: List[Document]) -> None:
        """
        Back-compat: build an **ephemeral** in-memory store (not used by the Streamlit app).

        Prefer ``build_persistent_vector_store`` for on-disk indexes.
        """
        if Chroma is None:
            raise ImportError("LangChain Chroma is not available.")
        if not documents:
            print("No documents provided to build vector store.")
            return

        texts = [doc.text for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        self.vector_store = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
        )
        print(f"In-memory vector store built with {len(documents)} chunks.")

    @staticmethod
    def _doc_ticker_upper(doc: Any) -> str:
        return str((getattr(doc, "metadata", None) or {}).get("ticker", "")).strip().upper()

    @staticmethod
    def _strict_filter_by_ticker(docs: List[Any], ticker_upper: str) -> List[Any]:
        """Keep only documents whose metadata ticker matches (case-insensitive)."""
        return [d for d in docs if RAGPipeline._doc_ticker_upper(d) == ticker_upper]

    @staticmethod
    def _normalize_chunk_text_for_dup(text: str) -> str:
        return " ".join(text.split())

    @staticmethod
    def _meta_dict(doc: Any) -> Dict[str, Any]:
        return getattr(doc, "metadata", None) or {}

    @staticmethod
    def _chunk_id_str(doc: Any) -> str:
        return str(RAGPipeline._meta_dict(doc).get("chunk_id", "") or "")

    @staticmethod
    def _norm_section_key(meta: Dict[str, Any]) -> str:
        s = str(meta.get("section_title", "") or "").strip().lower()
        return s if s else "(none)"

    @staticmethod
    def _chunk_index_int(meta: Dict[str, Any]) -> Optional[int]:
        v = meta.get("chunk_index")
        try:
            if v is None or v == "":
                return None
            return int(v)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _dedupe_exact_chunk_ids(docs: List[Any]) -> List[Any]:
        """First occurrence wins (retrieval order). Guarantees unique non-empty chunk_id."""
        seen: Set[str] = set()
        out: List[Any] = []
        for d in docs:
            cid = RAGPipeline._chunk_id_str(d)
            if cid:
                if cid in seen:
                    continue
                seen.add(cid)
            out.append(d)
        return out

    @staticmethod
    def _suppress_near_duplicate_chunks(docs: List[Any], question: str) -> List[Any]:
        """
        In retrieval order: drop same-ticker body/near-prefix dupes and adjacent same-section siblings
        unless the later chunk is clearly more keyword-aligned with the question.
        """
        kept: List[Any] = []
        for d in docs:
            if RAGPipeline._is_near_duplicate_retrieval_doc(d, kept, question):
                continue
            kept.append(d)
        return kept

    @staticmethod
    def _is_near_duplicate_retrieval_doc(candidate: Any, kept: List[Any], question: str) -> bool:
        meta = RAGPipeline._meta_dict(candidate)
        tkr = RAGPipeline._doc_ticker_upper(candidate)
        body = RAGPipeline._normalize_chunk_text_for_dup(
            getattr(candidate, "page_content", "") or ""
        )
        idx = RAGPipeline._chunk_index_int(meta)
        sec = RAGPipeline._norm_section_key(meta)
        ctext = getattr(candidate, "page_content", "") or ""

        for other in kept:
            if RAGPipeline._doc_ticker_upper(other) != tkr:
                continue
            ometa = RAGPipeline._meta_dict(other)
            obody = RAGPipeline._normalize_chunk_text_for_dup(getattr(other, "page_content", "") or "")
            if body == obody:
                return True
            if (
                len(body) > 60
                and len(obody) > 60
                and body[:_NEAR_DUP_PREFIX_LEN] == obody[:_NEAR_DUP_PREFIX_LEN]
            ):
                return True

            oidx = RAGPipeline._chunk_index_int(ometa)
            osec = RAGPipeline._norm_section_key(ometa)
            otext = getattr(other, "page_content", "") or ""
            if (
                sec
                and sec == osec
                and sec != "(none)"
                and idx is not None
                and oidx is not None
                and abs(idx - oidx) == 1
            ):
                kw_c = RAGPipeline._keyword_overlap_score(question, ctext)
                kw_o = RAGPipeline._keyword_overlap_score(question, otext)
                if kw_c < kw_o + _ADJ_SECTION_KW_MARGIN:
                    return True
        return False

    @staticmethod
    def _heavy_prefix_overlap_with_picked(doc: Any, picked: List[Any]) -> bool:
        """Same ticker + long shared text prefix vs an already-selected chunk."""
        tkr = RAGPipeline._doc_ticker_upper(doc)
        body = RAGPipeline._normalize_chunk_text_for_dup(getattr(doc, "page_content", "") or "")
        if len(body) < 50:
            return False
        pre = body[:_OVERLAP_PREFIX_VS_PICKED]
        for p in picked:
            if RAGPipeline._doc_ticker_upper(p) != tkr:
                continue
            pb = RAGPipeline._normalize_chunk_text_for_dup(getattr(p, "page_content", "") or "")
            if body == pb:
                return True
            if len(pb) >= 50 and pre == pb[:_OVERLAP_PREFIX_VS_PICKED]:
                return True
        return False

    @staticmethod
    def _doc_passes_hard_pick_constraints(doc: Any, picked: List[Any], picked_cids: Set[str]) -> bool:
        cid = RAGPipeline._chunk_id_str(doc)
        if cid and cid in picked_cids:
            return False
        if RAGPipeline._heavy_prefix_overlap_with_picked(doc, picked):
            return False
        return True

    @staticmethod
    def _lookahead_has_diverse_alternative(
        scored: List[Tuple[Any, float]],
        start_idx: int,
        score: float,
        current_section: str,
        used_sections: Set[str],
        picked: List[Any],
        picked_cids: Set[str],
    ) -> bool:
        """True if a similar-scoring later chunk uses a section we have not picked yet."""
        n = len(scored)
        for j in range(start_idx + 1, min(start_idx + 1 + _DIVERSITY_LOOKAHEAD, n)):
            od, osc = scored[j]
            if osc < score - _SCORE_SIMILAR_FOR_DIVERSITY:
                break
            m2 = RAGPipeline._meta_dict(od)
            s2 = RAGPipeline._norm_section_key(m2)
            if s2 == "(none)" or s2 in used_sections:
                continue
            if s2 == current_section:
                continue
            if RAGPipeline._doc_passes_hard_pick_constraints(od, picked, picked_cids):
                return True
        return False

    @staticmethod
    def _greedy_diversity_pick(
        scored: List[Tuple[Any, float]],
        target_total: int,
        strict_section_preference: bool,
        picked_seed: Optional[List[Any]] = None,
    ) -> List[Any]:
        """
        ``scored`` is sorted by rerank score descending. Greedily add up to ``target_total`` docs.

        When ``strict_section_preference`` is True, defer picking a chunk whose section_title was
        already used if a similar-scoring alternative in the lookahead introduces a new section.
        """
        picked: List[Any] = list(picked_seed or [])
        picked_cids: Set[str] = {c for c in (RAGPipeline._chunk_id_str(d) for d in picked) if c}
        used_sections: Set[str] = {
            RAGPipeline._norm_section_key(RAGPipeline._meta_dict(d)) for d in picked
        }

        i = 0
        n = len(scored)
        while len(picked) < target_total and i < n:
            doc, sc = scored[i]
            if not RAGPipeline._doc_passes_hard_pick_constraints(doc, picked, picked_cids):
                i += 1
                continue

            sec = RAGPipeline._norm_section_key(RAGPipeline._meta_dict(doc))
            if strict_section_preference and sec not in ("(none)",) and sec in used_sections:
                if RAGPipeline._lookahead_has_diverse_alternative(
                    scored, i, sc, sec, used_sections, picked, picked_cids
                ):
                    i += 1
                    continue

            picked.append(doc)
            cid = RAGPipeline._chunk_id_str(doc)
            if cid:
                picked_cids.add(cid)
            used_sections.add(sec)
            i += 1

        return picked

    @staticmethod
    def _keyword_overlap_score(question: str, chunk_text: str) -> float:
        q_tokens = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 1}
        c_tokens = {t for t in re.findall(r"[a-z0-9]+", chunk_text.lower()) if len(t) > 1}
        if not q_tokens or not c_tokens:
            return 0.0
        inter = len(q_tokens & c_tokens)
        return inter / (1.0 + math.log(1 + len(c_tokens)))

    @staticmethod
    def _section_title_bonus(doc: Any) -> float:
        title = str((getattr(doc, "metadata", None) or {}).get("section_title", "") or "").lower()
        bonus = 0.0
        for term in _SECTION_TITLE_BONUS_TERMS:
            if term in title:
                bonus += 0.75
        return min(bonus, 2.25)

    @staticmethod
    def _heuristic_rerank_score(question: str, doc: Any, vector_rank: int, pool_size: int) -> float:
        """Higher is better: vector order + keyword overlap + section-title bonus."""
        retrieval = (pool_size - vector_rank) / max(pool_size, 1) * 3.0
        text = getattr(doc, "page_content", "") or ""
        kw = RAGPipeline._keyword_overlap_score(question, text) * 2.5
        sec = RAGPipeline._section_title_bonus(doc)
        return retrieval + kw + sec

    @staticmethod
    def _is_heading_like_text(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return True
        if len(t) <= 80 and t.count(".") <= 1 and t.count("\n") <= 2:
            low = t.lower()
            if low.startswith("item ") or "risk factors" in low or "business" in low:
                return True
        alnum = re.findall(r"[a-zA-Z0-9]+", t)
        return len(alnum) <= 8

    @staticmethod
    def _sentence_like_score(text: str) -> float:
        t = (text or "").strip()
        if not t:
            return 0.0
        sentences = re.split(r"(?<=[.!?])\s+", t)
        long_sent = sum(1 for s in sentences if len(s.strip()) >= 45)
        return min(1.0, long_sent / 3.0)

    @staticmethod
    def _question_is_risk_style(question: str) -> bool:
        q = (question or "").lower()
        return any(k in q for k in ("risk", "risk factor", "item 1a"))

    @staticmethod
    def _question_is_business_style(question: str) -> bool:
        q = (question or "").lower()
        return any(k in q for k in ("business", "segment", "revenue driver", "business model"))

    @staticmethod
    def _heading_neighbor_candidate(
        doc: Any, pool: List[Any], direction: int = 1
    ) -> Optional[Any]:
        meta = RAGPipeline._meta_dict(doc)
        idx = RAGPipeline._chunk_index_int(meta)
        if idx is None:
            return None
        tkr = str(meta.get("ticker", "") or "").strip().upper()
        fname = str(meta.get("filename", "") or meta.get("source_file", "") or "").strip().lower()
        target_idx = idx + direction
        for cand in pool:
            m2 = RAGPipeline._meta_dict(cand)
            i2 = RAGPipeline._chunk_index_int(m2)
            if i2 is None or i2 != target_idx:
                continue
            t2 = str(m2.get("ticker", "") or "").strip().upper()
            f2 = str(m2.get("filename", "") or m2.get("source_file", "") or "").strip().lower()
            if t2 == tkr and f2 == fname:
                return cand
        return None

    @staticmethod
    def _expand_heading_neighbors(final_docs: List[Any], pool: List[Any], k: int) -> Tuple[List[Any], bool]:
        if not final_docs:
            return final_docs, False
        out = list(final_docs)
        used_ids = {id(d) for d in out}
        expanded = False
        for d in list(final_docs):
            if len(out) >= k:
                break
            text = getattr(d, "page_content", "") or ""
            if not RAGPipeline._is_heading_like_text(text):
                continue
            added = 0
            for direction in (1, 2):
                if len(out) >= k or added >= _NEIGHBOR_EXPANSION_MAX:
                    break
                nb = RAGPipeline._heading_neighbor_candidate(d, pool, direction=direction)
                if nb is None or id(nb) in used_ids:
                    continue
                out.append(nb)
                used_ids.add(id(nb))
                added += 1
                expanded = True
        return out[:k], expanded

    @staticmethod
    def _ensure_unique_chunk_ids(docs: List[Any]) -> List[Any]:
        """Last-line guard: never return two chunks with the same non-empty chunk_id."""
        seen: Set[str] = set()
        out: List[Any] = []
        for d in docs:
            cid = RAGPipeline._chunk_id_str(d)
            if cid:
                if cid in seen:
                    continue
                seen.add(cid)
            out.append(d)
        return out

    def _rerank_candidates(
        self, question: str, candidates: List[Any]
    ) -> Tuple[List[Any], List[Dict[str, Any]]]:
        """Sort by heuristic score descending. Returns full sorted list + per-doc debug rows (same order)."""
        if not candidates:
            return [], []
        n = len(candidates)
        rows: List[Dict[str, Any]] = []
        for i, d in enumerate(candidates):
            score = RAGPipeline._heuristic_rerank_score(question, d, i, n)
            text = getattr(d, "page_content", "") or ""
            heading_penalty = 0.0
            short_penalty = 0.0
            answer_bonus = 0.0
            if RAGPipeline._is_heading_like_text(text):
                heading_penalty = _HEADING_ONLY_PENALTY
                score -= heading_penalty
            if len((text or "").strip()) < 180:
                short_penalty = _SHORT_CHUNK_PENALTY
                score -= short_penalty
            if RAGPipeline._sentence_like_score(text) >= 0.34:
                answer_bonus = _ANSWERABLE_CHUNK_BONUS
                score += answer_bonus
            meta = getattr(d, "metadata", None) or {}
            rows.append(
                {
                    "doc": d,
                    "rerank_score": score,
                    "vector_rank": i + 1,
                    "chunk_id": str(meta.get("chunk_id", "") or ""),
                    "heading_only_penalty": round(float(heading_penalty), 4),
                    "short_chunk_penalty": round(float(short_penalty), 4),
                    "answerability_bonus": round(float(answer_bonus), 4),
                    "neighbor_expansion_applied": False,
                }
            )
        rows.sort(key=lambda r: -r["rerank_score"])
        sorted_docs = [r["doc"] for r in rows]
        debug_rows = [
            {
                "chunk_id": r["chunk_id"],
                "rerank_score": round(float(r["rerank_score"]), 4),
                "vector_rank": r["vector_rank"],
                "heading_only_penalty": r.get("heading_only_penalty", 0.0),
                "short_chunk_penalty": r.get("short_chunk_penalty", 0.0),
                "answerability_bonus": r.get("answerability_bonus", 0.0),
                "neighbor_expansion_applied": bool(r.get("neighbor_expansion_applied", False)),
            }
            for r in rows
        ]
        return sorted_docs, debug_rows

    def _gather_strict_ticker_candidates(self, question: str, ticker_upper: str, want: int) -> List[Any]:
        """Strict ticker: semantic search with optional Chroma filter, then Python filter / backfill."""
        candidates: List[Any] = []
        try:
            batch = self.vector_store.similarity_search(
                question,
                k=min(2000, max(want * 4, want)),
                filter={"ticker": ticker_upper},
            )
        except Exception as ex:
            logger.warning("Filtered similarity_search failed (%s); using unfiltered pool.", ex)
            batch = []
        candidates = self._strict_filter_by_ticker(batch, ticker_upper)[:want]
        if len(candidates) < want:
            raw_docs = self.vector_store.similarity_search(question, k=2000)
            seen = {id(x) for x in candidates}
            for d in raw_docs:
                if id(d) in seen:
                    continue
                if self._doc_ticker_upper(d) == ticker_upper:
                    candidates.append(d)
                    seen.add(id(d))
                if len(candidates) >= want:
                    break
        return candidates[:want]

    def _retrieve_context_documents(
        self,
        question: str,
        ticker: Optional[str],
        k: int,
    ) -> Tuple[Optional[str], List[Any], str, Dict[str, Any]]:
        """
        Retrieve, exact chunk_id dedupe, near-dup suppression, heuristic rerank,
        diversity-aware top-``k`` selection.

        When ``ticker`` is set, only that ticker's chunks are candidates (strict).

        Returns:
            (error_message, final_docs, prefix_for_prompt, retrieval_debug)
        """
        debug: Dict[str, Any] = {
            "initial_candidate_count": 0,
            "after_exact_dedupe_count": 0,
            "after_near_dup_suppression_count": 0,
            "after_dedupe_count": 0,
            "rerank_input_candidate_count": 0,
            "rerank_output_candidate_count": 0,
            "final_chunk_ids": [],
            "final_section_titles": [],
            "final_k": k,
            "rerank_scores": [],
        }

        if not self.vector_store:
            return (
                "No documents have been indexed yet. Please index documents before asking questions.",
                [],
                "",
                debug,
            )

        ticker_upper: Optional[str] = None
        if ticker and str(ticker).strip():
            ticker_upper = str(ticker).strip().upper()

        if not ticker_upper:
            raw_docs = self.vector_store.similarity_search(question, k=TOP_K_INITIAL)
            if not raw_docs:
                return (
                    "No documents found in the vector store for your query. "
                    "Please ensure reports are indexed correctly.",
                    [],
                    "",
                    debug,
                )
            candidates = raw_docs
        else:
            candidates = self._gather_strict_ticker_candidates(question, ticker_upper, TOP_K_INITIAL)
            if not candidates:
                logger.warning("RAG retrieval: no chunks for ticker=%s (initial pool)", ticker_upper)
                return (
                    f"No indexed chunks matched ticker '{ticker_upper}'. "
                    "Check that this company's filing is loaded and indexed, or try without a ticker filter.",
                    [],
                    "",
                    debug,
                )
            bad = [d for d in candidates if self._doc_ticker_upper(d) != ticker_upper]
            if bad:
                logger.error(
                    "Ticker mismatch in candidate pool; stripping. wanted=%s got=%s",
                    ticker_upper,
                    [self._doc_ticker_upper(d) for d in bad],
                )
                candidates = self._strict_filter_by_ticker(candidates, ticker_upper)

        debug["initial_candidate_count"] = len(candidates)

        after_exact = self._dedupe_exact_chunk_ids(candidates)
        debug["after_exact_dedupe_count"] = len(after_exact)

        after_near = self._suppress_near_duplicate_chunks(after_exact, question)
        debug["after_near_dup_suppression_count"] = len(after_near)
        debug["after_dedupe_count"] = len(after_near)

        debug["rerank_input_candidate_count"] = len(after_near)
        logger.info(
            "RAG rerank input: %d candidates (after dedupe / near-dup suppression)",
            len(after_near),
        )

        reranked, full_rerank_rows = self._rerank_candidates(question, after_near)

        debug["rerank_output_candidate_count"] = len(reranked)
        logger.info(
            "RAG rerank output: %d candidates (after heuristic rerank, before diversity pick)",
            len(reranked),
        )
        scored: List[Tuple[Any, float]] = [
            (reranked[i], float(full_rerank_rows[i]["rerank_score"]))
            for i in range(len(reranked))
        ]

        final_docs = self._greedy_diversity_pick(scored, k, True)
        if len(final_docs) < k:
            used_ids = {id(d) for d in final_docs}
            rest_scored = [(d, s) for d, s in scored if id(d) not in used_ids]
            final_docs = self._greedy_diversity_pick(rest_scored, k, False, picked_seed=final_docs)

        final_docs = RAGPipeline._ensure_unique_chunk_ids(final_docs)[:k]
        final_docs, neighbor_expansion_applied = RAGPipeline._expand_heading_neighbors(final_docs, reranked, k)
        final_docs = RAGPipeline._ensure_unique_chunk_ids(final_docs)[:k]

        row_by_chunk_id: Dict[str, Dict[str, Any]] = {}
        for i, d in enumerate(reranked):
            cid = RAGPipeline._chunk_id_str(d)
            if cid:
                row_by_chunk_id[cid] = full_rerank_rows[i]

        debug["rerank_scores"] = []
        for d in final_docs:
            cid = RAGPipeline._chunk_id_str(d)
            base = row_by_chunk_id.get(cid)
            if base is not None:
                row = dict(base)
                row["neighbor_expansion_applied"] = bool(neighbor_expansion_applied)
                debug["rerank_scores"].append(row)
            else:
                debug["rerank_scores"].append(
                    {
                        "chunk_id": cid,
                        "rerank_score": None,
                        "vector_rank": None,
                        "heading_only_penalty": None,
                        "short_chunk_penalty": None,
                        "answerability_bonus": None,
                        "neighbor_expansion_applied": bool(neighbor_expansion_applied),
                    }
                )

        debug["final_chunk_ids"] = [RAGPipeline._chunk_id_str(d) for d in final_docs]
        debug["final_section_titles"] = [
            str(RAGPipeline._meta_dict(d).get("section_title", "") or "").strip() or "—"
            for d in final_docs
        ]

        if ticker_upper and os.getenv("RAG_RAISE_ON_TICKER_MISMATCH", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            mismatched = [d for d in final_docs if self._doc_ticker_upper(d) != ticker_upper]
            if mismatched:
                raise ValueError(
                    f"Ticker mismatch after retrieval: wanted {ticker_upper!r}, "
                    f"got {[self._doc_ticker_upper(d) for d in mismatched]!r}"
                )

        logger.info(
            "RAG retrieval: initial=%d exact_dedupe=%d near_suppress=%d final=%d tickers=%s",
            debug["initial_candidate_count"],
            debug["after_exact_dedupe_count"],
            debug["after_near_dup_suppression_count"],
            len(final_docs),
            [self._doc_ticker_upper(d) for d in final_docs] if final_docs else [],
        )

        return (None, final_docs, "", debug)

    @staticmethod
    def _chunk_debug_dict(
        doc: Any,
        rank: int,
        preview_chars: int = 300,
        requested_ticker_upper: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a debug-friendly view of one retrieved LangChain document."""
        meta = getattr(doc, "metadata", None) or {}
        text = getattr(doc, "page_content", "") or ""
        preview = text[:preview_chars]
        if len(text) > preview_chars:
            preview = preview + "…"

        filing_year = meta.get("filing_year")
        if filing_year is None:
            filing_year = meta.get("year", "")

        section = (meta.get("section_title") or "").strip()
        if not section:
            section = ""

        chunk_ticker = str(meta.get("ticker", "UNKNOWN") or "UNKNOWN")
        matches_req: Optional[bool] = None
        if requested_ticker_upper:
            matches_req = chunk_ticker.strip().upper() == requested_ticker_upper

        return {
            "rank": rank,
            "chunk_id": str(meta.get("chunk_id", "") or ""),
            "ticker": chunk_ticker,
            "filename": str(meta.get("filename") or meta.get("source_file") or ""),
            "filing_year": filing_year,
            "section_title": section,
            "chunk_index": meta.get("chunk_index", ""),
            "chunk_strategy": str(meta.get("chunk_strategy", "") or ""),
            "text_preview": preview,
            "matches_requested_ticker": matches_req,
        }

    @staticmethod
    def _source_citation_dict(
        doc: Any,
        rank: int,
        preview_chars: int = 200,
    ) -> Dict[str, Any]:
        """Build a compact user-facing citation entry for one final source chunk."""
        meta = getattr(doc, "metadata", None) or {}
        text = getattr(doc, "page_content", "") or ""
        preview = text[:preview_chars]
        if len(text) > preview_chars:
            preview = preview + "..."

        filing_year = meta.get("filing_year")
        if filing_year is None:
            filing_year = meta.get("year", "")

        section = str(meta.get("section_title", "") or "").strip()
        if not section:
            section = "Section not available"

        return {
            "rank": rank,
            "ticker": str(meta.get("ticker", "UNKNOWN") or "UNKNOWN"),
            "filename": str(meta.get("filename") or meta.get("source_file") or ""),
            "filing_year": filing_year,
            "section_title": section,
            "chunk_id": str(meta.get("chunk_id", "") or ""),
            "evidence_preview": preview,
        }

    def _generate_answer_from_docs(
        self,
        question: str,
        docs: List[Any],
        prefix: str,
    ) -> str:
        """Format retrieved docs into a prompt and call the LLM."""
        context_chunks = []
        for i, d in enumerate(docs):
            meta_ticker = d.metadata.get("ticker", "UNKNOWN")
            meta_year = d.metadata.get("year", "UNKNOWN")
            context_chunks.append(
                f"[Chunk {i + 1} | {meta_ticker} {meta_year}]:\n{d.page_content}"
            )
        context_text = "\n\n".join(context_chunks)

        print("=== RETRIEVED CONTEXT SAMPLE ===")
        print(context_text[:2000])

        prompt = (
            "You are a helpful financial analysis assistant.\n"
            "Use ONLY the provided context from official company filings to answer the question.\n"
            "If the answer is not clearly present in the context, say \"I don't know\" "
            "and DO NOT make up numbers.\n\n"
            f"{prefix}"
            "CONTEXT:\n"
            f"{context_text}\n\n"
            "QUESTION:\n"
            f"{question}\n\n"
            "ANSWER:"
        )

        response = self.client.chat.completions.create(
            model="gpt-4o",  # or gpt-4o-mini
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )

        answer = response.choices[0].message.content.strip()
        if re.search(r"\bi don't know\b", answer.lower()):
            cautious = self._cautious_fallback_answer(question, docs)
            if cautious:
                return cautious
        return answer

    @staticmethod
    def _cautious_fallback_answer(question: str, docs: List[Any]) -> str:
        """
        If retrieval appears relevant but LLM emits 'I don't know', provide a cautious evidence-first answer.
        """
        if not docs:
            return ""
        # Pick the longest sentence-like chunk, with query-style title preference.
        ranked: List[Tuple[float, Any]] = []
        q_risk = RAGPipeline._question_is_risk_style(question)
        q_biz = RAGPipeline._question_is_business_style(question)
        for d in docs:
            text = (getattr(d, "page_content", "") or "").strip()
            if len(text) < 140:
                continue
            meta = RAGPipeline._meta_dict(d)
            title = str(meta.get("section_title", "") or "").lower()
            title_bonus = 0.0
            if q_risk and "risk factor" in title:
                title_bonus += 1.0
            if q_biz and ("business" in title or "segment" in title):
                title_bonus += 1.0
            score = RAGPipeline._sentence_like_score(text) + title_bonus + min(len(text), 2000) / 4000.0
            ranked.append((score, d))
        if not ranked:
            return ""
        ranked.sort(key=lambda x: -x[0])
        best = ranked[0][1]
        best_text = (getattr(best, "page_content", "") or "").strip()
        if not best_text:
            return ""
        snippet = re.split(r"(?<=[.!?])\s+", best_text)
        snippet = " ".join([s.strip() for s in snippet[:2] if s.strip()])
        if len(snippet) < 80:
            snippet = best_text[:260].strip()
        if len(snippet) > 420:
            snippet = snippet[:417].rstrip() + "..."
        return (
            "Based on the retrieved filing evidence, the most relevant section indicates: "
            f"{snippet} "
            "This is a cautious synthesis from the selected chunks."
        )

    def answer_question(
        self,
        question: str,
        ticker: Optional[str] = None,
        k: int = 4,
    ) -> str:
        """
        Answer a user question using RAG, optionally focusing on a specific ticker.

        Args:
            question: The user's query.
            ticker: Optional ticker symbol to prioritize (e.g., "AAPL").
            k: Number of context chunks to retrieve.

        Returns:
            Generated answer string.
        """
        try:
            err, docs, prefix, _rdebug = self._retrieve_context_documents(question, ticker, k)
            if err:
                return err
            return self._generate_answer_from_docs(question, docs, prefix)
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def answer_question_with_debug(
        self,
        question: str,
        ticker: Optional[str] = None,
        k: int = 4,
        preview_chars: int = 300,
    ) -> Dict[str, Any]:
        """
        Same retrieval and answering as ``answer_question``, but also returns chunk metadata for UI/debug.

        Returns:
            Dict with ``final_answer``, ``retrieved_chunks``, plus ``requested_ticker``,
            ``retrieved_chunk_tickers``, and ``strict_ticker_filter_applied`` for inspection.
        """
        req_ticker = str(ticker).strip().upper() if ticker and str(ticker).strip() else None
        strict = bool(req_ticker)

        def _debug_shell(
            final_answer: str,
            chunks: List[Dict[str, Any]],
            sources: List[Dict[str, Any]],
            retrieval_debug: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            tickers = [c.get("ticker", "") for c in chunks]
            out: Dict[str, Any] = {
                "final_answer": final_answer,
                "retrieved_chunks": chunks,
                "final_sources": sources,
                "requested_ticker": req_ticker,
                "retrieved_chunk_tickers": tickers,
                "strict_ticker_filter_applied": strict,
            }
            if retrieval_debug is not None:
                out["retrieval_initial_candidate_count"] = retrieval_debug.get(
                    "initial_candidate_count", 0
                )
                out["retrieval_after_exact_dedupe_count"] = retrieval_debug.get(
                    "after_exact_dedupe_count", 0
                )
                out["retrieval_after_near_dup_suppression_count"] = retrieval_debug.get(
                    "after_near_dup_suppression_count", 0
                )
                out["retrieval_after_dedupe_count"] = retrieval_debug.get("after_dedupe_count", 0)
                out["retrieval_rerank_input_candidate_count"] = retrieval_debug.get(
                    "rerank_input_candidate_count", 0
                )
                out["retrieval_rerank_output_candidate_count"] = retrieval_debug.get(
                    "rerank_output_candidate_count", 0
                )
                out["retrieval_final_chunk_ids"] = retrieval_debug.get("final_chunk_ids", [])
                out["retrieval_final_section_titles"] = retrieval_debug.get(
                    "final_section_titles", []
                )
                out["retrieval_rerank_scores"] = retrieval_debug.get("rerank_scores", [])
            return out

        try:
            err, docs, prefix, rdebug = self._retrieve_context_documents(question, ticker, k)
            rerank_rows: List[Dict[str, Any]] = list(rdebug.get("rerank_scores") or [])
            chunks = []
            for i, d in enumerate(docs):
                cd = self._chunk_debug_dict(
                    d,
                    rank=i + 1,
                    preview_chars=preview_chars,
                    requested_ticker_upper=req_ticker,
                )
                if i < len(rerank_rows):
                    row = rerank_rows[i]
                    cd["rerank_score"] = row.get("rerank_score")
                    cd["vector_rank_before_rerank"] = row.get("vector_rank")
                chunks.append(cd)
            sources = [self._source_citation_dict(d, rank=i + 1) for i, d in enumerate(docs)]
            if err:
                return _debug_shell(err, chunks, sources, rdebug)
            try:
                answer = self._generate_answer_from_docs(question, docs, prefix)
                return _debug_shell(answer, chunks, sources, rdebug)
            except Exception as e:
                return _debug_shell(f"Error generating answer: {str(e)}", chunks, sources, rdebug)
        except Exception as e:
            return _debug_shell(f"Error generating answer: {str(e)}", [], [])


    # TODO: Add multi-turn conversation support (Memory).
    # TODO: Integration with quantitative evaluation datasets (Phase 2).
    # TODO: Better numeric consistency / hallucination checks.
