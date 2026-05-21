import streamlit as st
import requests
import sys
import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Add project root to sys.path to resolve 'src' imports
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.rag.pipeline import (
    RAGPipeline,
    chroma_collection_name_for_strategy,
    default_rag_chroma_directory,
    persistent_chroma_collection_count,
    read_rag_manifest,
)
from src.fraud.service import run_fraud_analysis_for_ticker
from src.models.investment_scoring import (
    build_company_score_summary,
    load_investment_scores,
)
from src.llm.qa_reasoner import grounded_qa_synthesis
from src.llm.grounded_summary import grounded_unified_summary
from src.llm.advisor_reasoner import (
    build_advisor_evidence_payload,
    generate_advisor_answer,
    route_question_intent,
)

# Constants
API_URL = "http://localhost:8000"

# Build-time default cap for scripts/build_rag_index.py guidance.
# 0 means uncapped/full-coverage indexing.
DEFAULT_MAX_CHUNKS_PER_TICKER = 0


def _env_flag(name: str, default: bool = False) -> bool:
    val = str(os.getenv(name, "1" if default else "0")).strip().lower()
    return val in {"1", "true", "yes", "on"}


USE_LLM_GROUNDED_QA = _env_flag("USE_LLM_GROUNDED_QA", default=False)
USE_LLM_UNIFIED_SUMMARY = _env_flag("USE_LLM_UNIFIED_SUMMARY", default=False)
USE_LLM_ADVISOR_REASONER = _env_flag("USE_LLM_ADVISOR_REASONER", default=True)

st.set_page_config(page_title="Investment Advisor Assistant", layout="wide")


def _empty_rag_stats(pipeline: RAGPipeline) -> None:
    """Reset index stats when nothing is loaded."""
    pipeline.vector_store = None  # type: ignore[attr-defined]
    pipeline.indexed_chunk_count = 0  # type: ignore[attr-defined]
    pipeline.indexed_chunks_per_ticker = {}  # type: ignore[attr-defined]
    pipeline.indexed_ticker_count = 0  # type: ignore[attr-defined]
    pipeline.indexed_chunk_total_raw = 0  # type: ignore[attr-defined]
    pipeline.qa_max_chunks_per_ticker = None  # type: ignore[attr-defined]
    pipeline.rag_index_loaded = False  # type: ignore[attr-defined]


@st.cache_resource
def get_rag_pipeline(strategy: str = "section_aware") -> RAGPipeline:
    """
    Open the on-disk Chroma index for ``strategy`` (no embedding work on reload).

    Build indexes first: ``python scripts/build_rag_index.py --strategy <name>``
    """
    strat: str = strategy if strategy in ("section_aware", "hybrid_recursive") else "section_aware"
    persist_dir = os.path.abspath(default_rag_chroma_directory())
    collection_name = chroma_collection_name_for_strategy(strat)

    pipeline = RAGPipeline()
    pipeline.qa_chunking_strategy = strat  # type: ignore[attr-defined]
    pipeline.chroma_persist_directory = persist_dir  # type: ignore[attr-defined]
    pipeline.chroma_collection_name = collection_name  # type: ignore[attr-defined]

    if not os.path.isdir(persist_dir):
        _empty_rag_stats(pipeline)
        pipeline.rag_status_message = (  # type: ignore[attr-defined]
            f"The RAG persist directory does not exist: `{persist_dir}`. "
            "Run `python scripts/build_rag_index.py` from the project root; it will create this folder "
            "and the Chroma index."
        )
        return pipeline

    doc_count = persistent_chroma_collection_count(persist_dir, collection_name)
    if doc_count <= 0:
        _empty_rag_stats(pipeline)
        pipeline.rag_status_message = (  # type: ignore[attr-defined]
            f"No Chroma collection `{collection_name}` in `{persist_dir}` (or it is empty) "
            f"for strategy `{strat}`. Run: `python scripts/build_rag_index.py --strategy {strat}`"
        )
        return pipeline

    loaded = pipeline.try_load_persistent_chroma(strat, persist_dir)
    manifest = read_rag_manifest(persist_dir, strat) or {}

    if not loaded:
        _empty_rag_stats(pipeline)
        pipeline.rag_status_message = (  # type: ignore[attr-defined]
            "Chroma reported documents but opening the vector store failed. "
            "Check logs, embedding model settings, and that `OPENAI_API_KEY` is set for the app."
        )
        return pipeline

    n_manifest = manifest.get("total_chunks")
    n_coll = persistent_chroma_collection_count(persist_dir, collection_name)
    n_indexed = int(n_manifest) if isinstance(n_manifest, int) else n_coll
    pipeline.indexed_chunk_count = n_indexed  # type: ignore[attr-defined]
    per = manifest.get("chunks_per_ticker")
    pipeline.indexed_chunks_per_ticker = per if isinstance(per, dict) else {}  # type: ignore[attr-defined]
    pipeline.indexed_ticker_count = len(pipeline.indexed_chunks_per_ticker)  # type: ignore[attr-defined]
    raw_m = manifest.get("raw_chunks_before_balance")
    pipeline.indexed_chunk_total_raw = (  # type: ignore[attr-defined]
        int(raw_m) if isinstance(raw_m, int) else n_indexed
    )
    pipeline.qa_max_chunks_per_ticker = manifest.get("max_chunks_per_ticker")  # type: ignore[attr-defined]
    pipeline.rag_index_loaded = True  # type: ignore[attr-defined]
    pipeline.rag_status_message = (  # type: ignore[attr-defined]
        f"Loaded RAG index: strategy `{strat}`, collection `{collection_name}`, "
        f"persist `{persist_dir}` (~{n_indexed} chunks)."
    )

    return pipeline


INVESTMENT_SCORES_CSV = project_root / "data/processed/fundamentals/investment_scores.csv"
UNIFIED_EVAL_RESULTS_CSV = project_root / "data/processed/unified_eval_results.csv"


@st.cache_data(show_spinner=False)
def load_investment_scores_cached() -> pd.DataFrame:
    """Load precomputed investment_scores.csv (cached for Streamlit reruns)."""
    return load_investment_scores(INVESTMENT_SCORES_CSV)


def _format_metric_value(value: Optional[Any], decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def get_unique_scored_companies(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per scored company: company_id and name_latest, sorted by name for browsing.
    """
    if df.empty or "company_id" not in df.columns or "name_latest" not in df.columns:
        return pd.DataFrame(columns=["company_id", "name_latest"])
    out = df[["company_id", "name_latest"]].drop_duplicates()
    return out.sort_values(["name_latest", "company_id"], kind="mergesort").reset_index(drop=True)


def build_company_option(ticker: str, company_name: str) -> str:
    """Build 'AAPL | Apple Inc' style selection label."""
    t = (ticker or "UNKNOWN").strip().upper()
    n = (company_name or "Unknown Company").strip()
    return f"{t} | {n}"


def parse_company_id_from_option(option_text: str) -> int:
    """Backwards-compatible parser for legacy 'company_id | name' options."""
    if not option_text or "|" not in option_text:
        raise ValueError("Invalid company selection.")
    left = option_text.split("|", 1)[0].strip()
    return int(left)


def _normalize_company_name(raw_name: Any, ticker: str = "") -> str:
    """Normalize company name for display; avoid showing NaN."""
    if raw_name is None or pd.isna(raw_name):
        return "Unknown"
    name = str(raw_name).strip()
    if not name or name.lower() == "nan":
        return "Unknown"
    return name


def _build_shared_company_options(
    scores_df: pd.DataFrame,
    rag: Optional[RAGPipeline] = None,
) -> Tuple[list[str], Dict[str, Dict[str, Any]]]:
    """
    Build single shared company selector options.
    Source of truth uses ticker + company name, with mapped company_id when available.
    """
    context_map: Dict[str, Dict[str, Any]] = {}

    # 1) Prefer explicit ticker/company mappings from unified evaluation artifact.
    ticker_to_name: Dict[str, str] = {}
    if UNIFIED_EVAL_RESULTS_CSV.exists():
        try:
            unified_df = pd.read_csv(UNIFIED_EVAL_RESULTS_CSV)
            for _, row in unified_df.iterrows():
                ticker = str(row.get("ticker", "") or "").strip().upper()
                if not ticker:
                    continue
                company_name = _normalize_company_name(row.get("company_name"), ticker=ticker)
                cid_raw = row.get("company_id")
                company_id: Optional[int] = None
                if pd.notna(cid_raw):
                    try:
                        company_id = int(cid_raw)
                    except Exception:
                        company_id = None
                key = build_company_option(ticker, company_name)
                context_map[key] = {
                    "ticker": ticker,
                    "company_id": company_id,
                    "company_name": company_name,
                }
                ticker_to_name[ticker] = company_name
        except Exception:
            pass

    # 2) Add fundamentals/scoring universe (even without ticker mapping).
    companies = get_unique_scored_companies(scores_df)
    if not companies.empty:
        for _, row in companies.iterrows():
            company_name = _normalize_company_name(row.get("name_latest"))
            company_id: Optional[int] = None
            try:
                company_id = int(row.get("company_id"))
            except Exception:
                company_id = None

            mapped_ticker = ""
            for opt_ctx in context_map.values():
                if company_id is not None and opt_ctx.get("company_id") == company_id:
                    mapped_ticker = str(opt_ctx.get("ticker", "") or "").strip().upper()
                    break

            display_ticker = mapped_ticker if mapped_ticker else "UNKNOWN"
            key = build_company_option(display_ticker, company_name)
            # Preserve known ticker if present; otherwise keep empty ticker for safe downstream behavior.
            context_map[key] = {
                "ticker": mapped_ticker,
                "company_id": company_id,
                "company_name": company_name,
            }

    # 3) Add RAG-indexed tickers (RAG-only coverage should appear in selector too).
    if rag is not None:
        per_ticker = getattr(rag, "indexed_chunks_per_ticker", {}) or {}
        for tk in sorted(per_ticker.keys()):
            ticker = str(tk or "").strip().upper()
            if not ticker:
                continue
            company_name = ticker_to_name.get(ticker) or "Unknown"
            key = build_company_option(ticker, company_name)
            if key not in context_map:
                context_map[key] = {
                    "ticker": ticker,
                    "company_id": None,
                    "company_name": company_name,
                }

    options = sorted(context_map.keys())
    return options, context_map


def generate_investment_explanation(
    latest_row: pd.Series,
    history_df: Optional[pd.DataFrame] = None,
) -> str:
    """
    Deterministic template-based interpretation for one company's latest score row.
    """
    if latest_row is None or latest_row.empty:
        return "No explanation is available because score data is missing."

    def _safe_float(col: str) -> Optional[float]:
        val = latest_row.get(col)
        if pd.isna(val):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    year = latest_row.get("year")
    rec = str(latest_row.get("recommendation_label", "Unrated"))
    conf = str(latest_row.get("scoring_confidence", "unknown")).strip().lower()
    overall = _safe_float("overall_investment_score")

    sub_scores = {
        "Profitability": _safe_float("profitability_score"),
        "Leverage": _safe_float("leverage_score"),
        "Cash Flow": _safe_float("cashflow_score"),
        "Growth": _safe_float("growth_score"),
    }
    available_sub = {k: v for k, v in sub_scores.items() if v is not None}

    strengths = [latest_row.get("top_strength_1"), latest_row.get("top_strength_2")]
    strengths = [str(s) for s in strengths if pd.notna(s) and str(s).strip()]
    risks = [latest_row.get("top_risk_1"), latest_row.get("top_risk_2")]
    risks = [str(r) for r in risks if pd.notna(r) and str(r).strip()]

    if rec.lower() == "strong":
        tone = "The company receives a Strong fundamentals rating"
    elif rec.lower() == "weak":
        tone = "The company receives a Weak fundamentals rating, which calls for caution"
    else:
        tone = f"The company receives a {rec} overall fundamentals rating"

    if overall is None:
        s1 = f"{tone} based on the latest available year ({year})."
    else:
        s1 = f"{tone} in {year}, with an overall investment score of {overall:.1f}."

    high_area = low_area = None
    score_spread = None
    if available_sub:
        high_area = max(available_sub, key=available_sub.get)
        low_area = min(available_sub, key=available_sub.get)
        score_spread = available_sub[high_area] - available_sub[low_area]

    if strengths:
        s2 = f"Its strongest areas are {', '.join(strengths)}."
    elif high_area is not None:
        s2 = f"{high_area} stands out as a relative strength in the current scoring profile."
    else:
        s2 = "The current profile shows mixed strengths across the available sub-scores."

    if risks:
        s3 = f"The main risks are {', '.join(risks)}."
    elif low_area is not None:
        s3 = f"{low_area} appears to be the main limiting factor for the overall score."
    else:
        s3 = "No clear single risk driver is identified from the available fields."

    if score_spread is not None and score_spread >= 18 and high_area and low_area:
        s3 += f" {low_area} is meaningfully below {high_area}, making it the main drag."
        s2 += f" {high_area} is a clear standout versus other sub-scores."

    if conf == "low":
        s4 = "This result has low confidence because sub-score coverage is limited."
    elif conf == "medium":
        s4 = "This result has medium confidence because not all sub-scores were available."
    elif conf == "high":
        s4 = "This result has high confidence with broad sub-score coverage."
    else:
        s4 = f"This result has {conf} confidence based on available scoring inputs."

    trend_sentence = ""
    if history_df is not None and not history_df.empty and "overall_investment_score" in history_df.columns:
        hist = history_df.dropna(subset=["overall_investment_score"]).sort_values("year")
        if len(hist) >= 2:
            first = float(hist["overall_investment_score"].iloc[0])
            last = float(hist["overall_investment_score"].iloc[-1])
            delta = last - first
            if delta >= 5:
                trend_word = "improving"
            elif delta <= -5:
                trend_word = "weakening"
            else:
                trend_word = "stable"
            y0 = int(hist["year"].iloc[0]) if "year" in hist.columns else "earliest year"
            y1 = int(hist["year"].iloc[-1]) if "year" in hist.columns else "latest year"
            trend_sentence = (
                f" Recent trend: the overall score is {trend_word}, moving from {first:.1f} "
                f"in {y0} to {last:.1f} in {y1}."
            )

    return f"{s1} {s2} {s3} {s4}{trend_sentence}"


SCORE_TREND_COLUMN_LABELS: Dict[str, str] = {
    "profitability_score": "Profitability",
    "leverage_score": "Balance Sheet",
    "cashflow_score": "Cash Flow Quality",
    "growth_score": "Growth",
    "overall_investment_score": "Overall Score",
}

SCORE_TREND_LEGEND_ORDER = [
    "Profitability",
    "Balance Sheet",
    "Cash Flow Quality",
    "Growth",
    "Overall Score",
]


def _history_scores_long(history_df: pd.DataFrame) -> pd.DataFrame:
    """Wide score history -> long format with friendly score_type labels; drops null values."""
    cols = [c for c in SCORE_TREND_COLUMN_LABELS if c in history_df.columns]
    if not cols or "year" not in history_df.columns:
        return pd.DataFrame(columns=["year", "score_type", "score_value"])

    slim = history_df[["year"] + cols].sort_values("year", kind="mergesort").copy()
    long = slim.melt(
        id_vars=["year"],
        value_vars=cols,
        var_name="_col",
        value_name="score_value",
    )
    long["score_type"] = long["_col"].map(SCORE_TREND_COLUMN_LABELS)
    long = long.drop(columns=["_col"])
    long = long.dropna(subset=["score_value"])
    return long


def build_score_trend_chart(history_df: pd.DataFrame) -> Optional[alt.Chart]:
    """Multi-line Altair chart of sub-scores and overall over time."""
    long_df = _history_scores_long(history_df)
    if long_df.empty:
        return None

    present_types = [t for t in SCORE_TREND_LEGEND_ORDER if t in long_df["score_type"].unique()]

    return (
        alt.Chart(long_df)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("year:Q", title="Year", axis=alt.Axis(format="d")),
            y=alt.Y("score_value:Q", title="Score", scale=alt.Scale(zero=False, nice=True)),
            color=alt.Color(
                "score_type:N",
                title="Score type",
                sort=present_types,
                legend=alt.Legend(orient="bottom", titleOrient="left"),
            ),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("score_type:N", title="Score type"),
                alt.Tooltip("score_value:Q", title="Score value", format=".2f"),
            ],
        )
        .properties(height=420, width="container")
    )


def summarize_score_trend(history_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Earliest vs latest overall score, delta, and improving / weakening / stable label."""
    if history_df.empty or "overall_investment_score" not in history_df.columns:
        return None
    h = history_df.dropna(subset=["overall_investment_score"]).sort_values("year", kind="mergesort")
    if h.empty:
        return None

    earliest = float(h["overall_investment_score"].iloc[0])
    latest = float(h["overall_investment_score"].iloc[-1])
    change = latest - earliest

    if change >= 5:
        trend = "improving"
    elif change <= -5:
        trend = "weakening"
    else:
        trend = "relatively stable"

    y0 = int(h["year"].iloc[0]) if "year" in h.columns and pd.notna(h["year"].iloc[0]) else None
    y1 = int(h["year"].iloc[-1]) if "year" in h.columns and pd.notna(h["year"].iloc[-1]) else None

    return {
        "earliest": earliest,
        "latest": latest,
        "change": change,
        "trend_label": trend,
        "year_first": y0,
        "year_last": y1,
    }


def _display_investment_score_results(scores_df: pd.DataFrame, company_id: int) -> None:
    """Show latest score package, interpretation, and trends for one company_id."""
    summary, _ = build_company_score_summary(str(company_id), df=scores_df)
    if summary is None:
        st.warning(f"No score rows found for company_id **{company_id}**.")
        return

    history = pd.DataFrame(summary.score_history)
    if not history.empty and "year" in history.columns:
        history = history.sort_values("year", kind="mergesort")

    st.subheader("Investment Score Summary")
    c0, c1, c2, c3 = st.columns(4)
    with c0:
        st.markdown(f"**Company:** {summary.company_name or '—'}")
    with c1:
        st.markdown(f"**Company ID:** {summary.company_id if summary.company_id is not None else '—'}")
    with c2:
        st.markdown(f"**Latest Year:** {summary.latest_year if summary.latest_year is not None else '—'}")
    with c3:
        if summary.ticker:
            st.markdown(f"**Ticker:** {summary.ticker}")
        else:
            st.markdown("**Ticker:** Ticker not available")

    m0, m1, m2 = st.columns(3)
    m0.metric("Overall score", _format_metric_value(summary.overall_investment_score))
    m1.metric("Recommendation", summary.recommendation_label or "—")
    m2.metric("Confidence", summary.scoring_confidence or "—")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Profitability", _format_metric_value(summary.profitability_score))
    s2.metric("Leverage", _format_metric_value(summary.leverage_score))
    s3.metric("Cash flow", _format_metric_value(summary.cashflow_score))
    s4.metric("Growth", _format_metric_value(summary.growth_score))

    st.caption(f"Interpretation: {summary.interpretation_summary}")
    st.markdown("### Investment Interpretation")
    st.info(summary.explanation_text)

    strengths = [s for s in (summary.top_strength_1, summary.top_strength_2) if s]
    risks = [r for r in (summary.top_risk_1, summary.top_risk_2) if r]
    if strengths or risks:
        with st.container():
            st.markdown("**Latest year — strengths & risks**")
            if strengths:
                st.markdown("**Top strengths**")
                for s in strengths:
                    st.markdown(f"- {s}")
            if risks:
                st.markdown("**Top risks**")
                for r in risks:
                    st.markdown(f"- {r}")

    missing_subscores = [
        name
        for name, val in [
            ("Profitability", summary.profitability_score),
            ("Leverage", summary.leverage_score),
            ("Cash flow", summary.cashflow_score),
            ("Growth", summary.growth_score),
        ]
        if val is None
    ]
    if missing_subscores:
        st.info(
            "Some sub-scores are unavailable for this company/year: "
            + ", ".join(missing_subscores)
            + "."
        )

    if summary.scoring_confidence.strip().lower() == "low":
        st.warning("Confidence is low because the latest row has limited scoring inputs.")

    if summary.history_year_count <= 1:
        st.info("Only one scored year is available; trend analysis is limited.")
    elif summary.history_year_count < 3:
        st.info(f"Only {summary.history_year_count} scored years are available; trends may be noisy.")

    if history.empty:
        return

    display_cols = [
        "year",
        "profitability_score",
        "leverage_score",
        "cashflow_score",
        "growth_score",
        "overall_investment_score",
        "recommendation_label",
        "scoring_confidence",
    ]
    table_cols = [c for c in display_cols if c in history.columns]
    st.subheader("Score history")
    st.dataframe(
        history[table_cols].sort_values("year"),
        use_container_width=True,
        hide_index=True,
    )

    hist_chart = history.sort_values("year").copy()
    if "overall_investment_score" in hist_chart.columns and "year" in hist_chart.columns:
        line = (
            alt.Chart(hist_chart)
            .mark_line(point=True, color="#1f77b4")
            .encode(
                x=alt.X("year:Q", title="Year"),
                y=alt.Y("overall_investment_score:Q", title="Overall investment score"),
                tooltip=[
                    alt.Tooltip("year:Q", title="Year"),
                    alt.Tooltip("overall_investment_score:Q", title="Overall score", format=".2f"),
                    alt.Tooltip("recommendation_label:N", title="Recommendation"),
                    alt.Tooltip("scoring_confidence:N", title="Confidence"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(line, use_container_width=True)

    st.subheader("Score Trends Over Time")
    trend_mode = st.radio(
        "Trend chart mode",
        options=["Overall only", "Overall + sub-scores"],
        horizontal=True,
        key=f"score_trend_mode_{company_id}",
    )
    show_multi = trend_mode == "Overall + sub-scores"
    trend_chart = build_score_trend_chart(hist_chart) if show_multi else None
    if show_multi and trend_chart is not None:
        st.altair_chart(trend_chart, use_container_width=True)
        trend_summary = summarize_score_trend(hist_chart)
        if trend_summary:
            y0 = trend_summary["year_first"]
            y1 = trend_summary["year_last"]
            years_note = (
                f" ({y0} → {y1})" if y0 is not None and y1 is not None else ""
            )
            st.info(
                f"**Overall score trend{years_note}:** "
                f"earliest **{trend_summary['earliest']:.1f}**, "
                f"latest **{trend_summary['latest']:.1f}**, "
                f"change **{trend_summary['change']:+.1f}** — "
                f"*{trend_summary['trend_label']}*."
            )
    elif show_multi:
        st.caption("Not enough non-null score values to plot multi-series trends.")


def render_investment_score_tab(shared_company_id: Optional[int] = None) -> None:
    st.header("Investment Analysis")
    st.markdown(
        "This score summarizes **rule-based fundamentals analysis** (profitability, leverage, "
        "cash flow, and growth). It is derived from standardized financial statement features, "
        "not from market price or news sentiment."
    )

    scores_df = load_investment_scores_cached()
    if scores_df.empty:
        st.warning(
            f"No investment scores found. Expected file: `{INVESTMENT_SCORES_CSV}`. "
            "Run the fundamentals pipeline and batch scoring to generate it."
        )
        return

    companies = get_unique_scored_companies(scores_df)
    if companies.empty:
        st.warning("No companies found in the scores file.")
        return

    options = [
        f"{int(companies.iloc[i]['company_id'])} | {companies.iloc[i]['name_latest']}"
        for i in range(len(companies))
    ]
    default_index: Optional[int] = None
    if shared_company_id is not None:
        for i, opt in enumerate(options):
            try:
                if parse_company_id_from_option(opt) == shared_company_id:
                    default_index = i
                    break
            except ValueError:
                continue

    selected_label = st.selectbox(
        "Select Company:",
        options=options,
        index=default_index,
        placeholder="Type to search for a company...",
        key="investment_score_company_select",
    )

    if not st.button("Analyze Fundamentals", key="investment_score_analyze"):
        return

    if not selected_label:
        st.warning("Please choose a company first.")
        return

    try:
        chosen_id = parse_company_id_from_option(selected_label)
    except ValueError:
        st.warning("Could not read the selected company.")
        return

    with st.spinner("Loading scores for selected company..."):
        _display_investment_score_results(scores_df, chosen_id)


def _build_integrated_recommendation(
    fundamentals_summary: Optional[Any],
    anomaly_summary: Optional[Any],
    filing_ready: bool,
    filing_has_ticker: bool,
    filing_examples: list[str],
) -> Dict[str, Any]:
    """
    Build a compact rule-based integrated recommendation from existing module outputs.
    No extra LLM call; purely template + branching logic.
    """
    fundamentals_available = fundamentals_summary is not None
    anomaly_available = anomaly_summary is not None

    rec = str(getattr(fundamentals_summary, "recommendation_label", "") or "").strip().lower()
    anomaly_risk = str(getattr(anomaly_summary, "anomaly_risk_label", "") or "").strip().lower()

    if fundamentals_available and anomaly_available:
        if rec in {"strong", "good"} and anomaly_risk == "low":
            stance = "Favorable"
        elif anomaly_risk == "high":
            stance = "Cautious"
        elif rec in {"weak"}:
            stance = "Needs More Review"
        else:
            stance = "Mixed"
    elif fundamentals_available:
        stance = "Mixed"
    elif anomaly_available:
        stance = "Needs More Review" if anomaly_risk in {"medium", "high"} else "Mixed"
    else:
        stance = "Needs More Review"

    strengths = []
    risks = []
    if fundamentals_available:
        for s in (
            getattr(fundamentals_summary, "top_strength_1", ""),
            getattr(fundamentals_summary, "top_strength_2", ""),
        ):
            if s and str(s).strip():
                strengths.append(str(s).strip())
        for r in (
            getattr(fundamentals_summary, "top_risk_1", ""),
            getattr(fundamentals_summary, "top_risk_2", ""),
        ):
            if r and str(r).strip():
                risks.append(str(r).strip())

    anomaly_assessment = "Anomaly review pending."
    if anomaly_available:
        conf = str(getattr(anomaly_summary, "anomaly_confidence", "unknown")).title()
        risk = str(getattr(anomaly_summary, "anomaly_risk_label", "unknown")).title()
        anomaly_assessment = f"{risk} anomaly risk ({conf} confidence)."
    elif fundamentals_available:
        anomaly_assessment = "Anomaly snapshot not run yet; evaluate fraud tab for market-behavior risk."

    if filing_ready and filing_has_ticker and filing_examples:
        next_questions = filing_examples[:3]
    elif filing_ready:
        next_questions = ["No filing chunks indexed for this ticker under current strategy."]
    else:
        next_questions = ["Filing index unavailable; build/load persistent Chroma first."]

    if stance == "Favorable":
        next_action = "Proceed with deeper filing Q&A checks before any decision."
    elif stance == "Cautious":
        next_action = "Prioritize risk-factor and governance questions before considering exposure."
    elif stance == "Mixed":
        next_action = "Validate both strengths and weak points with targeted filing questions."
    else:
        next_action = "Collect missing evidence from all three modules before drawing conclusions."

    evidence_tags = []
    evidence_tags.append("Fundamentals-driven" if fundamentals_available else "Fundamentals unavailable")
    evidence_tags.append("Anomaly-driven" if anomaly_available else "Anomaly pending")
    evidence_tags.append("Filing-guided" if filing_ready and filing_has_ticker else "Filing guidance limited")

    return {
        "stance": stance,
        "strengths": strengths,
        "risks": risks,
        "anomaly_assessment": anomaly_assessment,
        "next_questions": next_questions,
        "next_action": next_action,
        "evidence_tags": evidence_tags,
    }


def _retrieve_unified_filing_evidence(
    rag: Optional[RAGPipeline],
    ticker: str,
    k: int = 4,
) -> List[Dict[str, Any]]:
    """
    Pull small filing evidence snippets for unified synthesis.
    Returns up to ``k`` snippets with metadata and short text preview.
    """
    if rag is None or not getattr(rag, "rag_index_loaded", False):
        return []
    if not ticker:
        return []
    try:
        err, docs, _prefix, _debug = rag._retrieve_context_documents(  # type: ignore[attr-defined]
            question="main business risks, revenue drivers, and business outlook",
            ticker=ticker,
            k=k,
        )
        if err or not docs:
            return []
        snippets: List[Dict[str, Any]] = []
        for i, d in enumerate(docs[:k], start=1):
            meta = getattr(d, "metadata", None) or {}
            text = str(getattr(d, "page_content", "") or "").strip()
            preview = text[:260] + ("..." if len(text) > 260 else "")
            snippets.append(
                {
                    "rank": i,
                    "ticker": str(meta.get("ticker", "") or ticker),
                    "filename": str(meta.get("filename") or meta.get("source_file") or ""),
                    "section_title": str(meta.get("section_title", "") or "").strip() or "Section not available",
                    "chunk_id": str(meta.get("chunk_id", "") or ""),
                    "text_preview": preview,
                }
            )
        return snippets
    except Exception:
        return []


def _llm_json_from_text(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try fenced JSON block extraction.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return None
    return None


def _stringify_display_value(value: Any, default: str = "Unavailable") -> str:
    """Convert arbitrary LLM field values into safe, user-facing text."""
    if value is None:
        return default
    if isinstance(value, str):
        v = value.strip()
        return v if v else default
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            parts.append(f"{k}: {v}")
        return "; ".join(parts) if parts else default
    if isinstance(value, (list, tuple, set)):
        parts = [str(x).strip() for x in value if str(x).strip()]
        return ", ".join(parts) if parts else default
    return str(value)


def _as_string_list(value: Any) -> List[str]:
    """Normalize a field to a list[str] for consistent rendering/export."""
    if value is None:
        return []
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    if isinstance(value, dict):
        out = []
        for k, v in value.items():
            kv = f"{k}: {v}".strip()
            if kv:
                out.append(kv)
        return out
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append(_stringify_display_value(item, default=""))
            else:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    s = str(value).strip()
    return [s] if s else []


def _format_anomaly_watch(value: Any) -> str:
    """
    Normalize anomaly_watch into a single analyst-friendly sentence.
    Never returns raw dict/list representations.
    """
    if value is None:
        return "Anomaly review pending."
    if isinstance(value, str):
        v = value.strip()
        return v if v else "Anomaly review pending."
    if isinstance(value, dict):
        risk = _stringify_display_value(
            value.get("risk_label") or value.get("risk") or value.get("anomaly_risk"),
            default="unknown",
        )
        conf = _stringify_display_value(value.get("confidence"), default="unknown")
        ratio = value.get("anomaly_ratio")
        ratio_txt = ""
        try:
            if ratio is not None:
                ratio_txt = f" and anomaly ratio of {float(ratio):.1%}"
        except Exception:
            ratio_txt = ""
        detail = _stringify_display_value(
            value.get("summary")
            or value.get("interpretation")
            or value.get("text")
            or value.get("note"),
            default="",
        )
        sentence = f"{risk.title()} anomaly risk with {conf.lower()} confidence{ratio_txt}."
        if detail:
            sentence = sentence + " " + detail
        return sentence.strip()
    if isinstance(value, (list, tuple, set)):
        parts = [_stringify_display_value(v, default="") for v in value]
        parts = [p for p in parts if p]
        return "; ".join(parts) if parts else "Anomaly review pending."
    return _stringify_display_value(value, default="Anomaly review pending.")


def normalize_evidence_basis_note_for_display(value: Any, filing_evidence_available: bool) -> str:
    """
    Convert arbitrary evidence-basis content into concise analyst-facing text.
    Never returns raw dict/list/JSON-style payloads.
    """
    base_with_filing = "Summary based on available fundamentals, anomaly evidence, and filing snippets."
    base_without_filing = (
        "Summary based on available fundamentals and anomaly evidence. Filing evidence was unavailable."
    )
    fallback_generic = "Summary generated from available module outputs."

    def _clean_text(raw: str) -> str:
        txt = " ".join(str(raw).split()).strip()
        return txt

    def _is_structured_payload_text(txt: str) -> bool:
        lowered = txt.lower()
        return any(
            token in lowered
            for token in (
                "{",
                "}",
                "[",
                "]",
                "\"",
                "filing_evidence",
                "evidence_snippets",
                "fraud_summary",
                "fundamentals_payload",
                "shared_context",
                "inputs",
                "anomaly_payload",
            )
        )

    def _mentions_fundamentals(txt: str) -> bool:
        lowered = txt.lower()
        return "fundamental" in lowered or "investment score" in lowered

    def _mentions_anomaly(txt: str) -> bool:
        lowered = txt.lower()
        return "anomaly" in lowered or "fraud" in lowered

    if value is None:
        return base_with_filing if filing_evidence_available else base_without_filing

    if isinstance(value, str):
        text = _clean_text(value)
        if not text:
            return base_with_filing if filing_evidence_available else base_without_filing
        if _is_structured_payload_text(text):
            if filing_evidence_available:
                return base_with_filing
            return base_without_filing

        has_fund = _mentions_fundamentals(text)
        has_anom = _mentions_anomaly(text)
        if filing_evidence_available:
            if has_fund and has_anom:
                candidate = "Summary based on available fundamentals, anomaly evidence, and filing snippets."
            else:
                candidate = "Summary based on available module evidence, including filing snippets."
        else:
            if has_fund and has_anom:
                candidate = (
                    "Summary based on available fundamentals and anomaly evidence. "
                    "Filing evidence was unavailable."
                )
            else:
                candidate = "Summary generated from available module outputs. Filing evidence was unavailable."
        return candidate

    if isinstance(value, (dict, list, tuple, set)):
        return base_with_filing if filing_evidence_available else base_without_filing

    text = _clean_text(str(value))
    if not text or _is_structured_payload_text(text):
        return base_with_filing if filing_evidence_available else base_without_filing
    return fallback_generic if len(text) > 160 else text


def normalize_unified_fraud_summary(anomaly_snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize fraud/anomaly output for Unified Analysis.

    Fraud tab may generate richer LLM-grounded interpretation fields.
    Unified Analysis should consume this normalized object first, and only
    fall back to snapshot-style risk/confidence/ratio text when needed.
    """
    unavailable = {
        "available": False,
        "summary_source": "unavailable",
        "overall_risk": "unavailable",
        "confidence": "unavailable",
        "analyst_summary": "Anomaly review pending.",
        "key_evidence": [],
        "limitations": [],
        "recommended_follow_up": "Run anomaly analysis first.",
        "detection_method": "unavailable",
        "total_points": None,
        "total_anomalies": None,
        "anomaly_ratio": None,
        "rule_based_flag_count": None,
        "in_pump_window_count": None,
        "precision_window": None,
        "recall_window": None,
    }
    if not isinstance(anomaly_snapshot, dict):
        return unavailable

    def _norm_label(value: Any) -> str:
        v = str(value or "").strip().lower()
        return v if v in {"low", "medium", "high", "unavailable"} else "unavailable"

    available = bool(anomaly_snapshot.get("available", False))
    rich_keys = [
        "fraud_summary",
        "rich_fraud_summary",
        "llm_fraud_summary",
        "normalized_fraud_summary",
        "fraud_interpretation",
    ]
    rich_obj = None
    for k in rich_keys:
        candidate = anomaly_snapshot.get(k)
        if isinstance(candidate, dict):
            rich_obj = candidate
            break
    if rich_obj is None and any(
        key in anomaly_snapshot
        for key in ("analyst_summary", "key_evidence", "limitations", "recommended_follow_up")
    ):
        rich_obj = anomaly_snapshot

    if isinstance(rich_obj, dict):
        out = {
            "available": bool(rich_obj.get("available", available)),
            "summary_source": _stringify_display_value(
                rich_obj.get("summary_source"), default="llm_grounded"
            ),
            "overall_risk": _norm_label(
                rich_obj.get("overall_risk")
                or rich_obj.get("risk_label")
                or rich_obj.get("anomaly_risk")
                or rich_obj.get("anomaly_risk_label")
            ),
            "confidence": _norm_label(rich_obj.get("confidence") or rich_obj.get("anomaly_confidence")),
            "analyst_summary": _stringify_display_value(
                rich_obj.get("analyst_summary")
                or rich_obj.get("summary_text")
                or rich_obj.get("interpretation_text")
                or rich_obj.get("interpretation"),
                default="Anomaly review pending.",
            ),
            "key_evidence": _as_string_list(
                rich_obj.get("key_evidence")
                or rich_obj.get("top_warning_reasons")
                or rich_obj.get("evidence")
                or []
            ),
            "limitations": _as_string_list(
                rich_obj.get("limitations") or rich_obj.get("analysis_limitations") or []
            ),
            "recommended_follow_up": _stringify_display_value(
                rich_obj.get("recommended_follow_up")
                or rich_obj.get("follow_up")
                or rich_obj.get("suggested_next_step"),
                default="Validate anomaly windows and confirm with filing disclosures.",
            ),
            "detection_method": _stringify_display_value(
                rich_obj.get("detection_method") or anomaly_snapshot.get("detection_method"),
                default="unavailable",
            ),
            "total_points": rich_obj.get("total_points", anomaly_snapshot.get("total_points")),
            "total_anomalies": rich_obj.get("total_anomalies", anomaly_snapshot.get("total_anomalies")),
            "anomaly_ratio": rich_obj.get("anomaly_ratio", anomaly_snapshot.get("anomaly_ratio")),
            "rule_based_flag_count": rich_obj.get(
                "rule_based_flag_count", anomaly_snapshot.get("rule_based_flag_count")
            ),
            "in_pump_window_count": rich_obj.get(
                "in_pump_window_count", anomaly_snapshot.get("in_pump_window_count")
            ),
            "precision_window": rich_obj.get("precision_window", anomaly_snapshot.get("precision_window")),
            "recall_window": rich_obj.get("recall_window", anomaly_snapshot.get("recall_window")),
        }
        if out["overall_risk"] == "unavailable":
            out["overall_risk"] = _norm_label(anomaly_snapshot.get("anomaly_risk"))
        if out["confidence"] == "unavailable":
            out["confidence"] = _norm_label(anomaly_snapshot.get("confidence"))
        return out

    risk = _stringify_display_value(anomaly_snapshot.get("anomaly_risk"), default="unavailable").lower()
    conf = _stringify_display_value(anomaly_snapshot.get("confidence"), default="unavailable").lower()
    ratio = anomaly_snapshot.get("anomaly_ratio")
    summary_text = _stringify_display_value(anomaly_snapshot.get("summary_text"), default="")
    ratio_text = ""
    try:
        if ratio is not None:
            ratio_text = f" and anomaly ratio of {float(ratio):.1%}"
    except Exception:
        ratio_text = ""

    if summary_text:
        analyst_summary = summary_text
        source = "fallback_rule_based"
    elif available or risk != "unavailable" or conf != "unavailable":
        analyst_summary = f"{risk.title()} anomaly risk with {conf} confidence{ratio_text}."
        source = "snapshot_only"
    else:
        analyst_summary = "Anomaly review pending."
        source = "unavailable"

    return {
        "available": available,
        "summary_source": source,
        "overall_risk": _norm_label(risk),
        "confidence": _norm_label(conf),
        "analyst_summary": analyst_summary,
        "key_evidence": _as_string_list(anomaly_snapshot.get("top_warning_reasons") or []),
        "limitations": [],
        "recommended_follow_up": "Validate anomaly behavior with filing risk factors and governance disclosures.",
        "detection_method": _stringify_display_value(anomaly_snapshot.get("detection_method"), default="unavailable"),
        "total_points": anomaly_snapshot.get("total_points"),
        "total_anomalies": anomaly_snapshot.get("total_anomalies"),
        "anomaly_ratio": anomaly_snapshot.get("anomaly_ratio"),
        "rule_based_flag_count": anomaly_snapshot.get("rule_based_flag_count"),
        "in_pump_window_count": anomaly_snapshot.get("in_pump_window_count"),
        "precision_window": anomaly_snapshot.get("precision_window"),
        "recall_window": anomaly_snapshot.get("recall_window"),
    }


def normalize_unified_summary_for_display(
    summary: Dict[str, Any],
    fallback_summary: Dict[str, Any],
    *,
    summary_source: str,
    filing_evidence_available: bool,
) -> Dict[str, Any]:
    """
    Normalize unified summary into a strict display/export schema.

    Output schema:
      - summary_source
      - overall_stance
      - strengths (list[str])
      - risks (list[str])
      - anomaly_watch (string)
      - anomaly_key_evidence (list[str])
      - anomaly_limitations (list[str])
      - anomaly_follow_up (string)
      - fraud_summary_source (string)
      - suggested_next_questions (list[str])
      - suggested_next_action (string)
      - evidence_sources (list[str])
      - evidence_basis_note (string)
    """
    fallback = {
        "overall_stance": fallback_summary.get("overall_stance")
        or fallback_summary.get("stance")
        or "Needs More Review",
        "strengths": _as_string_list(
            fallback_summary.get("strengths") or fallback_summary.get("key_strengths") or []
        ),
        "risks": _as_string_list(fallback_summary.get("risks") or fallback_summary.get("key_risks") or []),
        "anomaly_watch": _format_anomaly_watch(
            fallback_summary.get("anomaly_watch") or fallback_summary.get("anomaly_assessment"),
        ),
        "anomaly_key_evidence": _as_string_list(fallback_summary.get("anomaly_key_evidence") or []),
        "anomaly_limitations": _as_string_list(fallback_summary.get("anomaly_limitations") or []),
        "anomaly_follow_up": _stringify_display_value(
            fallback_summary.get("anomaly_follow_up"), default="Review anomaly evidence in Fraud Detection tab."
        ),
        "fraud_summary_source": _stringify_display_value(
            fallback_summary.get("fraud_summary_source"), default="unavailable"
        ),
        "suggested_next_questions": _as_string_list(
            fallback_summary.get("suggested_next_questions")
            or fallback_summary.get("next_questions")
            or []
        ),
        "suggested_next_action": _stringify_display_value(
            fallback_summary.get("suggested_next_action") or fallback_summary.get("next_action"),
            default="Collect additional evidence.",
        ),
        "evidence_sources": _as_string_list(
            fallback_summary.get("evidence_sources") or fallback_summary.get("evidence_tags") or []
        ),
        "evidence_basis_note": _stringify_display_value(
            fallback_summary.get("evidence_basis_note") or fallback_summary.get("evidence_basis"),
            default="Summary generated from available module outputs.",
        ),
    }

    normalized = {
        "summary_source": summary_source,
        "overall_stance": _stringify_display_value(
            summary.get("overall_stance") or summary.get("stance"),
            default=fallback["overall_stance"],
        ),
        "strengths": _as_string_list(summary.get("strengths") or summary.get("key_strengths") or fallback["strengths"]),
        "risks": _as_string_list(summary.get("risks") or summary.get("key_risks") or fallback["risks"]),
        "anomaly_watch": _format_anomaly_watch(
            summary.get("anomaly_watch") or summary.get("anomaly_assessment") or fallback["anomaly_watch"]
        ),
        "anomaly_key_evidence": _as_string_list(
            summary.get("anomaly_key_evidence") or fallback["anomaly_key_evidence"]
        ),
        "anomaly_limitations": _as_string_list(
            summary.get("anomaly_limitations") or fallback["anomaly_limitations"]
        ),
        "anomaly_follow_up": _stringify_display_value(
            summary.get("anomaly_follow_up"), default=fallback["anomaly_follow_up"]
        ),
        "fraud_summary_source": _stringify_display_value(
            summary.get("fraud_summary_source"), default=fallback["fraud_summary_source"]
        ),
        "suggested_next_questions": _as_string_list(
            summary.get("suggested_next_questions")
            or summary.get("next_questions")
            or fallback["suggested_next_questions"]
        ),
        "suggested_next_action": _stringify_display_value(
            summary.get("suggested_next_action") or summary.get("next_action"),
            default=fallback["suggested_next_action"],
        ),
        "evidence_sources": _as_string_list(
            summary.get("evidence_sources") or summary.get("evidence_tags") or fallback["evidence_sources"]
        ),
        "evidence_basis_note": _stringify_display_value(
            summary.get("evidence_basis_note") or summary.get("evidence_basis"),
            default=fallback["evidence_basis_note"],
        ),
    }

    normalized["evidence_basis_note"] = normalize_evidence_basis_note_for_display(
        normalized.get("evidence_basis_note"),
        filing_evidence_available=filing_evidence_available,
    )

    if not filing_evidence_available:
        note = normalized["evidence_basis_note"]
        if "filing evidence unavailable" not in note.lower():
            normalized["evidence_basis_note"] = (
                note.rstrip(".") + ". Filing evidence unavailable; summary based on available fundamentals/anomaly evidence."
            )

    if not normalized["strengths"]:
        normalized["strengths"] = ["Fundamentals summary unavailable."]
    if not normalized["risks"]:
        normalized["risks"] = ["Fundamentals summary unavailable."]
    if not normalized["suggested_next_questions"]:
        normalized["suggested_next_questions"] = ["No filing guidance questions available."]
    if not normalized["evidence_sources"]:
        normalized["evidence_sources"] = ["Evidence sources unavailable"]

    return normalized


def generate_grounded_unified_summary(
    *,
    rag: Optional[RAGPipeline],
    shared_ticker: Optional[str],
    shared_company_id: Optional[int],
    fundamentals_summary: Optional[Any],
    normalized_fraud_summary: Dict[str, Any],
    filing_guidance_questions: List[str],
    fallback_integrated: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """
    Generate an LLM-grounded unified summary.

    Returns:
      (summary_dict, source_label) where source_label is:
        - "llm_grounded"
        - "fallback_rule_based"
    """
    ticker = (shared_ticker or "").strip().upper()
    evidence = _retrieve_unified_filing_evidence(rag, ticker=ticker, k=4)

    # LLM disabled or unavailable -> fallback.
    if (not USE_LLM_UNIFIED_SUMMARY) or rag is None:
        out = dict(fallback_integrated)
        out["evidence_basis_note"] = (
            "Rule-based fallback (LLM summary disabled)." if not USE_LLM_UNIFIED_SUMMARY
            else "Rule-based fallback (LLM unavailable)."
        )
        out["anomaly_watch"] = normalized_fraud_summary.get("analyst_summary")
        out["anomaly_key_evidence"] = normalized_fraud_summary.get("key_evidence", [])
        out["anomaly_limitations"] = normalized_fraud_summary.get("limitations", [])
        out["anomaly_follow_up"] = normalized_fraud_summary.get("recommended_follow_up")
        out["fraud_summary_source"] = normalized_fraud_summary.get("summary_source", "unavailable")
        if not evidence:
            out["anomaly_watch"] = out.get("anomaly_watch") or out.get(
                "anomaly_assessment", "Anomaly review pending."
            )
        normalized = normalize_unified_summary_for_display(
            out,
            fallback_integrated,
            summary_source="fallback_rule_based",
            filing_evidence_available=bool(evidence),
        )
        return normalized, "fallback_rule_based"

    company_name = str(getattr(fundamentals_summary, "company_name", "") or "").strip() or "Unavailable"
    fundamentals_payload = {
        "available": fundamentals_summary is not None,
        "company_name": company_name,
        "company_id": shared_company_id,
        "ticker": ticker or "Unavailable",
        "overall_score": getattr(fundamentals_summary, "overall_investment_score", None),
        "recommendation": getattr(fundamentals_summary, "recommendation_label", None),
        "confidence": getattr(fundamentals_summary, "scoring_confidence", None),
        "latest_year": getattr(fundamentals_summary, "latest_year", None),
        "strengths": [
            s
            for s in (
                getattr(fundamentals_summary, "top_strength_1", ""),
                getattr(fundamentals_summary, "top_strength_2", ""),
            )
            if s
        ],
        "risks": [
            r
            for r in (
                getattr(fundamentals_summary, "top_risk_1", ""),
                getattr(fundamentals_summary, "top_risk_2", ""),
            )
            if r
        ],
    }
    anomaly_payload = {
        "available": bool(normalized_fraud_summary.get("available")),
        "summary_source": normalized_fraud_summary.get("summary_source"),
        "overall_risk": normalized_fraud_summary.get("overall_risk"),
        "confidence": normalized_fraud_summary.get("confidence"),
        "analyst_summary": normalized_fraud_summary.get("analyst_summary"),
        "key_evidence": normalized_fraud_summary.get("key_evidence", []),
        "limitations": normalized_fraud_summary.get("limitations", []),
        "recommended_follow_up": normalized_fraud_summary.get("recommended_follow_up"),
        "detection_method": normalized_fraud_summary.get("detection_method"),
        "total_points": normalized_fraud_summary.get("total_points"),
        "total_anomalies": normalized_fraud_summary.get("total_anomalies"),
        "anomaly_ratio": normalized_fraud_summary.get("anomaly_ratio"),
        "rule_based_flag_count": normalized_fraud_summary.get("rule_based_flag_count"),
        "in_pump_window_count": normalized_fraud_summary.get("in_pump_window_count"),
        "precision_window": normalized_fraud_summary.get("precision_window"),
        "recall_window": normalized_fraud_summary.get("recall_window"),
    }
    filing_payload = {
        "evidence_available": len(evidence) > 0,
        "evidence_snippets": evidence,
        "suggested_questions": filing_guidance_questions[:3],
    }

    try:
        parsed = grounded_unified_summary(
            shared_context={
                "ticker": ticker or "Unavailable",
                "company_id": shared_company_id,
                "company_name": company_name,
            },
            fundamentals_snapshot=fundamentals_payload,
            anomaly_snapshot=anomaly_payload,
            filing_evidence_snippets=evidence,
            fallback_rule_based_summary=fallback_integrated,
        )
        if not parsed:
            raise ValueError("LLM response was not valid JSON")

        out = {
            "overall_stance": parsed.get("overall_stance"),
            "key_strengths": parsed.get("key_strengths"),
            "key_risks": parsed.get("key_risks"),
            "anomaly_watch": parsed.get("anomaly_watch"),
            "anomaly_key_evidence": parsed.get("anomaly_key_evidence")
            or anomaly_payload.get("key_evidence", []),
            "anomaly_limitations": parsed.get("anomaly_limitations")
            or anomaly_payload.get("limitations", []),
            "anomaly_follow_up": parsed.get("anomaly_follow_up")
            or anomaly_payload.get("recommended_follow_up"),
            "fraud_summary_source": anomaly_payload.get("summary_source", "unavailable"),
            "suggested_next_questions": fallback_integrated.get("next_questions", []),
            "suggested_next_action": parsed.get("suggested_next_action"),
            "evidence_sources": fallback_integrated.get("evidence_tags", []),
            "evidence_basis_note": parsed.get("evidence_basis")
            or (
                "Filing evidence unavailable; summary based on fundamentals + anomaly only."
                if not evidence
                else "Grounded on fundamentals, anomaly, and filing snippets."
            ),
        }
        normalized = normalize_unified_summary_for_display(
            out,
            fallback_integrated,
            summary_source="llm_grounded",
            filing_evidence_available=bool(evidence),
        )
        return normalized, "llm_grounded"
    except Exception:
        out = dict(fallback_integrated)
        out["anomaly_watch"] = normalized_fraud_summary.get("analyst_summary")
        out["anomaly_key_evidence"] = normalized_fraud_summary.get("key_evidence", [])
        out["anomaly_limitations"] = normalized_fraud_summary.get("limitations", [])
        out["anomaly_follow_up"] = normalized_fraud_summary.get("recommended_follow_up")
        out["fraud_summary_source"] = normalized_fraud_summary.get("summary_source", "unavailable")
        out["evidence_basis_note"] = (
            "Rule-based fallback used. "
            + ("Filing evidence unavailable." if not evidence else "Filing snippets were available.")
        )
        normalized = normalize_unified_summary_for_display(
            out,
            fallback_integrated,
            summary_source="fallback_rule_based",
            filing_evidence_available=bool(evidence),
        )
        return normalized, "fallback_rule_based"


def build_unified_analysis_export(
    *,
    shared_ticker: Optional[str],
    shared_company_id: Optional[int],
    fundamentals_summary: Optional[Any],
    anomaly_snapshot: Dict[str, Any],
    normalized_fraud_summary: Dict[str, Any],
    filing_ready: bool,
    filing_has_ticker: bool,
    filing_examples: list[str],
    integrated: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a JSON-ready unified analysis export payload."""
    strongest_area = str(getattr(fundamentals_summary, "top_strength_1", "") or "").strip()
    biggest_watch = str(getattr(fundamentals_summary, "top_risk_1", "") or "").strip()
    company_name = str(getattr(fundamentals_summary, "company_name", "") or "").strip()
    if not company_name:
        company_name = "Unavailable"

    export_obj: Dict[str, Any] = {
        "shared_context": {
            "ticker": (shared_ticker or "").strip().upper() or "Unavailable",
            "company_id": shared_company_id,
            "company_name": company_name,
        },
        "fundamentals_snapshot": {
            "available": fundamentals_summary is not None,
            "overall_score": getattr(fundamentals_summary, "overall_investment_score", None),
            "recommendation": getattr(fundamentals_summary, "recommendation_label", "Unavailable"),
            "confidence": getattr(fundamentals_summary, "scoring_confidence", "Unavailable"),
            "latest_year": getattr(fundamentals_summary, "latest_year", None),
            "strongest_area": strongest_area or "Unavailable",
            "biggest_watch_item": biggest_watch or "Unavailable",
        },
        "anomaly_snapshot": anomaly_snapshot,
        "filing_guidance": {
            "filings_indexed_for_ticker": bool(filing_ready and filing_has_ticker),
            "suggested_questions": filing_examples
            if filing_examples
            else ["Filing guidance unavailable for current context."],
        },
        "integrated_assistant_summary": {
            "summary_source": integrated.get("summary_source", "fallback_rule_based"),
            "overall_stance": integrated.get("overall_stance", "Needs More Review"),
            "strengths": integrated.get("strengths", []),
            "risks": integrated.get("risks", []),
            "anomaly_watch": integrated.get("anomaly_watch", "Anomaly review pending."),
            "anomaly_key_evidence": integrated.get("anomaly_key_evidence", []),
            "anomaly_limitations": integrated.get("anomaly_limitations", []),
            "anomaly_follow_up": integrated.get("anomaly_follow_up", "Review anomaly details in Fraud tab."),
            "fraud_summary_source": integrated.get(
                "fraud_summary_source", normalized_fraud_summary.get("summary_source", "unavailable")
            ),
            "suggested_next_questions": integrated.get("suggested_next_questions", []),
            "suggested_next_action": integrated.get("suggested_next_action", "Collect more evidence."),
            "evidence_sources": integrated.get("evidence_sources", []),
            "evidence_basis_note": integrated.get("evidence_basis_note", "Summary generated from available outputs."),
        },
    }
    return export_obj


def render_unified_analysis_tab(
    rag: Optional[RAGPipeline],
    qa_chunk_strategy: str,
    shared_ticker: Optional[str],
    shared_company_id: Optional[int],
    scores_df: pd.DataFrame,
) -> None:
    st.header("Overview")
    st.markdown(
        "Combined company snapshot from fundamentals, filing evidence, and anomaly analysis for decision support."
    )

    ticker = (shared_ticker or "").strip().upper()

    fundamentals_summary: Optional[Any] = None
    anomaly_summary_obj: Optional[Any] = st.session_state.get("unified_anomaly_summary")
    filing_examples: list[str] = []
    filing_has_ticker = False

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fundamentals Snapshot")
        if scores_df.empty:
            st.caption("Investment score data unavailable.")
        elif shared_company_id is None:
            st.caption("No shared company selected. Choose one in the sidebar shared context.")
        else:
            summary_obj, _ = build_company_score_summary(str(shared_company_id), df=scores_df)
            if summary_obj is None:
                st.caption("No investment score summary available for the selected company.")
            else:
                fundamentals_summary = summary_obj
                st.metric("Overall Investment Score", _format_metric_value(summary_obj.overall_investment_score))
                st.markdown(
                    f"**Recommendation:** {summary_obj.recommendation_label or '—'}  \n"
                    f"**Confidence:** {summary_obj.scoring_confidence or '—'}  \n"
                    f"**Strongest area:** {getattr(summary_obj, 'top_strength_1', '') or '—'}  \n"
                    f"**Biggest watch item:** {getattr(summary_obj, 'top_risk_1', '') or '—'}"
                )

    with c2:
        st.subheader("Anomaly Snapshot")
        if not ticker:
            st.caption("No company ticker is available from current sidebar selection.")
        else:
            run_unified_fraud = st.button("Run anomaly snapshot", key="unified_run_fraud_snapshot")
            if run_unified_fraud:
                with st.spinner(f"Running anomaly snapshot for {ticker}..."):
                    fr = run_fraud_analysis_for_ticker(
                        ticker=ticker,
                        start="2023-01-01",
                        end="2025-10-31",
                        method="isolation_forest",
                        pump_start=None,
                        pump_end=None,
                        use_cache=True,
                    )
                summary_obj = getattr(fr, "summary", None)
                st.session_state["unified_anomaly_summary"] = summary_obj
                if summary_obj is None:
                    st.caption("Fraud/anomaly summary unavailable.")
                else:
                    anomaly_summary_obj = summary_obj
                    st.metric("Anomaly Risk", str(getattr(summary_obj, "anomaly_risk_label", "unknown")).title())
                    st.markdown(
                        f"**Confidence:** {str(getattr(summary_obj, 'anomaly_confidence', 'unknown')).title()}  \n"
                        f"**Anomaly ratio:** {fr.anomaly_ratio:.1%}"
                    )
                    interp = str(getattr(summary_obj, "interpretation_text", "No interpretation available."))
                    st.caption(interp.split(". ")[0].strip() + ".")
            else:
                if anomaly_summary_obj is not None:
                    st.metric(
                        "Anomaly Risk",
                        str(getattr(anomaly_summary_obj, "anomaly_risk_label", "unknown")).title(),
                    )
                    interp = str(getattr(anomaly_summary_obj, "interpretation_text", "No interpretation available."))
                    st.caption(interp.split(". ")[0].strip() + ".")
                else:
                    st.caption("Click **Run anomaly snapshot** to compute latest anomaly summary for selected company.")

    st.divider()
    st.subheader("Filing Guidance")
    rag_ready = bool(rag is not None and getattr(rag, "rag_index_loaded", False))
    if not rag_ready:
        st.caption("Filing evidence is currently unavailable for this strategy.")
    else:
        per_ticker = getattr(rag, "indexed_chunks_per_ticker", {}) or {}
        if not ticker:
            st.caption("No ticker available from the selected company.")
        elif ticker not in per_ticker:
            st.caption(f"Filings are not indexed for `{ticker}` under current retrieval strategy.")
        else:
            filing_has_ticker = True
            st.caption(f"Filings indexed for `{ticker}` ({per_ticker.get(ticker)} chunks).")
            filing_examples = [
                f"What are {ticker}'s main business segments?",
                f"What major risk factors does {ticker} disclose?",
                f"How does {ticker} describe revenue drivers and business model?",
            ]
            for q in filing_examples[:2]:
                st.markdown(f"- {q}")
    st.caption("Open **Chat / Q&A** tab for filing-grounded questions.")

    st.divider()
    st.subheader("What matters most")
    integrated = _build_integrated_recommendation(
        fundamentals_summary=fundamentals_summary,
        anomaly_summary=anomaly_summary_obj,
        filing_ready=rag_ready,
        filing_has_ticker=filing_has_ticker,
        filing_examples=filing_examples,
    )

    anomaly_snapshot: Dict[str, Any] = {
        "available": anomaly_summary_obj is not None,
        "anomaly_risk": getattr(anomaly_summary_obj, "anomaly_risk_label", "Unavailable"),
        "confidence": getattr(anomaly_summary_obj, "anomaly_confidence", "Unavailable"),
        "detection_method": getattr(anomaly_summary_obj, "detection_method", None),
        "total_points": getattr(anomaly_summary_obj, "total_points", None),
        "total_anomalies": getattr(anomaly_summary_obj, "total_anomalies", None),
        "anomaly_ratio": getattr(anomaly_summary_obj, "anomaly_ratio", None),
        "rule_based_flag_count": getattr(anomaly_summary_obj, "rule_based_flag_count", None),
        "in_pump_window_count": getattr(anomaly_summary_obj, "in_pump_window_count", None),
        "precision_window": getattr(anomaly_summary_obj, "precision_window", None),
        "recall_window": getattr(anomaly_summary_obj, "recall_window", None),
        "anomaly_risk_label": getattr(anomaly_summary_obj, "anomaly_risk_label", None),
        "anomaly_confidence": getattr(anomaly_summary_obj, "anomaly_confidence", None),
        "interpretation_text": getattr(anomaly_summary_obj, "interpretation_text", None),
        "summary_text": getattr(anomaly_summary_obj, "interpretation_text", "Anomaly review pending."),
        "top_warning_reasons": getattr(anomaly_summary_obj, "top_warning_reasons", []),
    }
    for rich_attr in ("fraud_summary", "rich_fraud_summary", "llm_fraud_summary", "normalized_fraud_summary"):
        rich_val = getattr(anomaly_summary_obj, rich_attr, None)
        if isinstance(rich_val, dict):
            anomaly_snapshot[rich_attr] = rich_val
    normalized_fraud_summary = normalize_unified_fraud_summary(anomaly_snapshot)
    st.session_state["unified_normalized_fraud_summary"] = normalized_fraud_summary

    integrated_generated, _integrated_source = generate_grounded_unified_summary(
        rag=rag,
        shared_ticker=ticker,
        shared_company_id=shared_company_id,
        fundamentals_summary=fundamentals_summary,
        normalized_fraud_summary=normalized_fraud_summary,
        filing_guidance_questions=filing_examples,
        fallback_integrated=integrated,
    )
    display_summary = normalize_unified_summary_for_display(
        integrated_generated,
        integrated,
        summary_source=str(integrated_generated.get("summary_source") or "fallback_rule_based"),
        filing_evidence_available=filing_has_ticker,
    )
    st.session_state["unified_display_summary"] = display_summary

    company_name = str(getattr(fundamentals_summary, "company_name", "") or st.session_state.get("shared_company_name") or "Unknown")
    fundamentals_reco = str(getattr(fundamentals_summary, "recommendation_label", "Unavailable") or "Unavailable")
    anomaly_risk = str(getattr(anomaly_summary_obj, "anomaly_risk_label", "Unavailable") or "Unavailable").title()
    filing_status = "Indexed" if filing_has_ticker else "Unavailable"

    st.subheader("Company Snapshot")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Company", company_name)
    k2.metric("Ticker", ticker or "—")
    k3.metric("Overall stance", display_summary["overall_stance"])
    k4.metric("Fundamentals", fundamentals_reco)
    k5.metric("Anomaly risk", anomaly_risk)
    k6.metric("Filing status", filing_status)

    st.markdown(f"**Top strengths:** {', '.join(display_summary['strengths'])}")
    st.markdown(f"**Top risks:** {', '.join(display_summary['risks'])}")
    st.markdown(f"**Fraud/anomaly watch:** {display_summary['anomaly_watch']}")
    st.markdown(f"**Suggested next action:** {display_summary['suggested_next_action']}")
    st.caption("Sources: " + " · ".join(display_summary["evidence_sources"]))
    st.caption("Evidence basis: " + display_summary["evidence_basis_note"])

    st.divider()
    st.subheader("Ask Advisor")
    st.caption("Use this for investment-style questions. Filing-specific questions still belong in Ask Filings.")
    if "advisor_question_input" not in st.session_state:
        st.session_state["advisor_question_input"] = ""
    advisor_question = st.text_input(
        "Ask an investment/advisor question",
        key="advisor_question_input",
        placeholder="e.g., Is AAPL a good long-term investment?",
    )
    advisor_clicked = st.button("Get Advisor View", key="overview_advisor_ask")
    if advisor_clicked:
        if not advisor_question.strip():
            st.warning("Please enter a question.")
        else:
            routed_intent = route_question_intent(advisor_question)
            if routed_intent != "advisor":
                st.info("This looks like a filing-specific question. Use Ask Filings for strict filing-grounded answers.")
            else:
                advisor_filing_snippets = _retrieve_unified_filing_evidence(rag, ticker=ticker, k=4)
                advisor_fundamentals_payload = {
                    "available": fundamentals_summary is not None,
                    "company_name": company_name,
                    "company_id": shared_company_id,
                    "ticker": ticker or "Unavailable",
                    "overall_score": getattr(fundamentals_summary, "overall_investment_score", None),
                    "recommendation": getattr(fundamentals_summary, "recommendation_label", None),
                    "confidence": getattr(fundamentals_summary, "scoring_confidence", None),
                    "latest_year": getattr(fundamentals_summary, "latest_year", None),
                    "strengths": [
                        s
                        for s in (
                            getattr(fundamentals_summary, "top_strength_1", ""),
                            getattr(fundamentals_summary, "top_strength_2", ""),
                        )
                        if s
                    ],
                    "risks": [
                        r
                        for r in (
                            getattr(fundamentals_summary, "top_risk_1", ""),
                            getattr(fundamentals_summary, "top_risk_2", ""),
                        )
                        if r
                    ],
                }
                advisor_anomaly_payload = {
                    "available": bool(normalized_fraud_summary.get("available")),
                    "overall_risk": normalized_fraud_summary.get("overall_risk"),
                    "confidence": normalized_fraud_summary.get("confidence"),
                    "analyst_summary": normalized_fraud_summary.get("analyst_summary"),
                    "key_evidence": normalized_fraud_summary.get("key_evidence", []),
                    "limitations": normalized_fraud_summary.get("limitations", []),
                    "recommended_follow_up": normalized_fraud_summary.get("recommended_follow_up"),
                    "detection_method": normalized_fraud_summary.get("detection_method"),
                }
                advisor_evidence_payload = build_advisor_evidence_payload(
                    shared_context={
                        "ticker": ticker or "Unavailable",
                        "company_id": shared_company_id,
                        "company_name": company_name,
                    },
                    fundamentals_snapshot=advisor_fundamentals_payload,
                    anomaly_snapshot=advisor_anomaly_payload,
                    filing_evidence_snippets=advisor_filing_snippets,
                    market_context=None,
                )
                advisor_output = generate_advisor_answer(
                    question=advisor_question,
                    evidence_payload=advisor_evidence_payload,
                    use_llm=USE_LLM_ADVISOR_REASONER,
                )

                st.markdown("### Advisor Answer")
                st.write(str(advisor_output.get("answer") or "Insufficient evidence."))
                st.caption(f"Answer source: `{advisor_output.get('answer_source', 'fallback_rule_based')}`")
                m1, m2, m3 = st.columns(3)
                m1.metric("Recommendation", str(advisor_output.get("recommendation", "insufficient_evidence")))
                m2.metric("Confidence", str(advisor_output.get("confidence", "low")))
                m3.metric("Time horizon", str(advisor_output.get("time_horizon", "unclear")))

                bull_case = advisor_output.get("bull_case") or []
                bear_case = advisor_output.get("bear_case") or []
                evidence_used = advisor_output.get("evidence_used") or []
                missing_evidence = advisor_output.get("missing_evidence") or []

                st.markdown("**Bull case**")
                if bull_case:
                    for item in bull_case:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No clear bull-case evidence available.")

                st.markdown("**Bear case**")
                if bear_case:
                    for item in bear_case:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No specific bear-case evidence available.")

                st.markdown(f"**Fraud / anomaly caution:** {advisor_output.get('fraud_caution', 'Unavailable')}")

                st.markdown("**Evidence used**")
                if evidence_used:
                    st.caption(" · ".join(evidence_used))
                else:
                    st.caption("No evidence modules available.")

                st.markdown("**Missing evidence**")
                if missing_evidence:
                    for item in missing_evidence:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No major evidence gaps detected.")

                st.markdown(
                    f"**Suggested next step:** {advisor_output.get('suggested_next_step', 'Gather more evidence.')}"
                )

    st.divider()
    st.subheader("Supporting evidence")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("**Fundamentals Snapshot**")
        if fundamentals_summary is None:
            st.caption("Unavailable.")
        else:
            st.markdown(f"- Overall score: {_format_metric_value(getattr(fundamentals_summary, 'overall_investment_score', None))}")
            st.markdown(f"- Recommendation: {fundamentals_reco}")
            st.markdown(f"- Confidence: {getattr(fundamentals_summary, 'scoring_confidence', '—')}")
            st.markdown(f"- Strongest area: {getattr(fundamentals_summary, 'top_strength_1', '') or '—'}")
            st.markdown(f"- Biggest watch item: {getattr(fundamentals_summary, 'top_risk_1', '') or '—'}")
    with s2:
        st.markdown("**Fraud / Anomaly Snapshot**")
        if anomaly_summary_obj is None:
            st.caption("Unavailable.")
        else:
            ratio_val = getattr(anomaly_summary_obj, "anomaly_ratio", None)
            try:
                ratio_txt = f"{float(ratio_val):.1%}" if ratio_val is not None else "—"
            except Exception:
                ratio_txt = "—"
            st.markdown(f"- Risk: {anomaly_risk}")
            st.markdown(f"- Confidence: {str(getattr(anomaly_summary_obj, 'anomaly_confidence', 'unknown')).title()}")
            st.markdown(f"- Anomaly ratio: {ratio_txt}")
            interp = str(getattr(anomaly_summary_obj, "interpretation_text", "No interpretation available."))
            st.caption(interp.split(". ")[0].strip() + ".")
    with s3:
        st.markdown("**Filing Guidance**")
        if filing_has_ticker:
            st.caption(f"Filings indexed for `{ticker}`.")
            for q in filing_examples[:2]:
                st.markdown(f"- {q}")
        else:
            st.caption("Filings not indexed for selected company/ticker.")
        st.caption("Open **Chat / Q&A** for filing questions.")

    st.divider()
    st.subheader("Export Analysis")
    export_payload = build_unified_analysis_export(
        shared_ticker=ticker,
        shared_company_id=shared_company_id,
        fundamentals_summary=fundamentals_summary,
        anomaly_snapshot=anomaly_snapshot,
        normalized_fraud_summary=normalized_fraud_summary,
        filing_ready=rag_ready,
        filing_has_ticker=filing_has_ticker,
        filing_examples=filing_examples,
        integrated=display_summary,
    )
    export_json = json.dumps(export_payload, indent=2)
    st.download_button(
        label="Download Overview (JSON)",
        data=export_json,
        file_name=f"unified_analysis_{(ticker or 'unknown').lower()}.json",
        mime="application/json",
        key="download_unified_analysis_json",
    )


def main():
    st.title("🤖 LLM-Powered Investment Advisor")
    st.markdown("Ask questions about company fundamentals, check investment scores, and detect anomalies.")

    # Sidebar for controls
    st.sidebar.header("Retrieval Settings")
    qa_chunk_strategy = st.sidebar.selectbox(
        "Q&A Chunking Strategy",
        options=["section_aware", "hybrid_recursive"],
        index=0,
        help=(
            "Chooses which **persisted** Chroma collection to load (e.g. `filings_section_aware`). "
            "Build on disk with: `python scripts/build_rag_index.py --strategy …`"
        ),
        key="qa_chunk_strategy",
    )
    qa_max_chunks_per_ticker = DEFAULT_MAX_CHUNKS_PER_TICKER

    # Initialize RAG: load persistent Chroma only (no chunk/embed on reload)
    rag = None
    try:
        rag = get_rag_pipeline(qa_chunk_strategy)
    except Exception as e:
        st.error(f"Failed to initialize RAG pipeline: {e}")

    if rag is not None:
        # Intentionally keep retrieval config active but hide low-level storage/debug metadata in sidebar.
        _ = getattr(rag, "rag_status_message", "")

    scores_df_shared = load_investment_scores_cached()
    if "shared_ticker" not in st.session_state:
        st.session_state["shared_ticker"] = ""
    if "shared_company_id" not in st.session_state:
        st.session_state["shared_company_id"] = None
    if "shared_company_name" not in st.session_state:
        st.session_state["shared_company_name"] = ""
    if "shared_company_option" not in st.session_state:
        st.session_state["shared_company_option"] = ""

    st.sidebar.divider()
    st.sidebar.subheader("Company")
    options_ctx, option_to_context = _build_shared_company_options(scores_df_shared, rag=rag)
    default_idx = 0
    existing_option = str(st.session_state.get("shared_company_option") or "")
    if existing_option and existing_option in options_ctx:
        default_idx = options_ctx.index(existing_option)
    else:
        existing_ticker = str(st.session_state.get("shared_ticker") or "").strip().upper()
        if existing_ticker:
            for i, opt in enumerate(options_ctx):
                ctx = option_to_context.get(opt, {})
                if str(ctx.get("ticker", "")).strip().upper() == existing_ticker:
                    default_idx = i
                    break
    selected_ctx_label = st.sidebar.selectbox(
        "Select company",
        options=options_ctx if options_ctx else ["UNKNOWN | Unknown Company"],
        index=default_idx if options_ctx else 0,
        key="shared_context_company_single",
        help="Single shared context for ticker and fundamentals across all tabs.",
    )
    selected_ctx = option_to_context.get(selected_ctx_label, {})
    st.session_state["shared_company_option"] = selected_ctx_label
    st.session_state["shared_ticker"] = str(selected_ctx.get("ticker", "") or "").strip().upper()
    st.session_state["shared_company_id"] = selected_ctx.get("company_id")
    st.session_state["shared_company_name"] = str(selected_ctx.get("company_name", "") or "").strip()
    selected_chunk_count: Optional[int] = None
    if rag is not None:
        selected_ticker = st.session_state.get("shared_ticker")
        per_ticker = getattr(rag, "indexed_chunks_per_ticker", {}) or {}
        if selected_ticker and selected_ticker in per_ticker:
            try:
                selected_chunk_count = int(per_ticker[selected_ticker])
            except Exception:
                selected_chunk_count = None

    indexed_yes_no = "yes" if bool(rag is not None and getattr(rag, "rag_index_loaded", False)) else "no"
    chunks_txt = str(selected_chunk_count) if selected_chunk_count is not None else "0"
    st.sidebar.caption(f"Indexed: {indexed_yes_no}")
    st.sidebar.caption(f"Selected company chunks: {chunks_txt}")

    # Main Interface
    tab0, tab1, tab2, tab3 = st.tabs(
        ["🧩 Overview", "💬 Ask Filings", "📈 Investment Score", "⚠️ Fraud Detection"]
    )

    with tab0:
        render_unified_analysis_tab(
            rag=rag,
            qa_chunk_strategy=qa_chunk_strategy,
            shared_ticker=st.session_state.get("shared_ticker"),
            shared_company_id=st.session_state.get("shared_company_id"),
            scores_df=scores_df_shared,
        )

    # --- Tab 1: Ask Filings ---
    with tab1:
        st.header("Ask Filings")
        st.caption("Ask questions grounded in the selected company's indexed filings.")

        rag_ready = bool(rag is not None and getattr(rag, "rag_index_loaded", False))
        ticker_qa_norm = str(st.session_state.get("shared_ticker") or "").strip().upper() or None
        company_name_ctx = str(st.session_state.get("shared_company_name") or "").strip()
        if ticker_qa_norm:
            display_company = company_name_ctx if company_name_ctx else ticker_qa_norm
            st.markdown(f"**Current company:** {display_company} ({ticker_qa_norm})")
        else:
            st.info("Select a company from the sidebar to ask filing-grounded questions.")

        per_ticker: Dict[str, int] = getattr(rag, "indexed_chunks_per_ticker", {}) or {}
        filing_questions: List[str] = []
        filings_available_for_ticker = bool(ticker_qa_norm and ticker_qa_norm in per_ticker and rag_ready)
        if filings_available_for_ticker and ticker_qa_norm:
            filing_questions = [
                f"What are {ticker_qa_norm}'s main business segments?",
                f"What major risk factors does {ticker_qa_norm} disclose?",
                f"How does {ticker_qa_norm} describe revenue drivers and business model?",
            ]
        elif rag is not None and not rag_ready:
            hint = str(getattr(rag, "rag_status_message", "") or "").strip()
            st.warning(
                hint
                if hint
                else (
                    "No persistent RAG index is loaded for the selected strategy. "
                    "Run `python scripts/build_rag_index.py` from the project root, then refresh this app "
                    "(or clear Streamlit cache if the index was just built)."
                )
            )
        elif rag is None:
            st.info("**Active Q&A chunking:** pipeline not available.")
        elif ticker_qa_norm and ticker_qa_norm not in per_ticker:
            st.caption(
                f"No indexed filings are available for `{ticker_qa_norm}` under the current retrieval strategy."
            )

        if "qa_question_input" not in st.session_state:
            st.session_state["qa_question_input"] = ""
        if filings_available_for_ticker and filing_questions:
            st.markdown("**Suggested questions**")
            qcols = st.columns(3)
            for i, q in enumerate(filing_questions[:3]):
                with qcols[i]:
                    if st.button(q, key=f"qa_suggested_{i}", use_container_width=True):
                        st.session_state["qa_question_input"] = q

        st.markdown("### Question")
        user_question = st.text_input(
            "Ask a filing-grounded question",
            key="qa_question_input",
            placeholder="e.g., What major risk factors does this company disclose?",
        )
        ask_clicked = st.button("Ask")
        with st.expander("Advanced", expanded=False):
            show_retrieved_chunks = st.checkbox(
                "Show retrieved chunks",
                value=False,
                help="List top context chunks with metadata + preview.",
                key="qa_show_retrieved_chunks",
            )

        if ask_clicked:
            if not user_question:
                st.warning("Please enter a question.")
            elif not ticker_qa_norm:
                st.info("Select a company from the sidebar first.")
            elif not rag:
                st.error("RAG pipeline is not available.")
            elif not getattr(rag, "rag_index_loaded", False):
                err_detail = str(getattr(rag, "rag_status_message", "") or "").strip()
                st.error(
                    err_detail
                    if err_detail
                    else (
                        "No persistent index is loaded. Run `python scripts/build_rag_index.py` for this "
                        f"strategy (`{qa_chunk_strategy}`), then reload the app."
                    )
                )
            else:
                debug_result: Optional[Dict[str, Any]] = None
                try:
                    with st.spinner("Thinking..."):
                        debug_result = rag.answer_question_with_debug(
                            question=user_question,
                            ticker=ticker_qa_norm,
                            k=4,
                        )
                        answer = debug_result["final_answer"]
                        qa_source = "fallback_rule_based"
                        fallback_reason = ""
                        retrieved = debug_result.get("retrieved_chunks") or []
                        sources = debug_result.get("final_sources") or []
                        if not USE_LLM_GROUNDED_QA:
                            fallback_reason = "LLM disabled"
                        elif not retrieved:
                            fallback_reason = "no retrieved filing chunks"
                        else:
                            grounded = grounded_qa_synthesis(
                                ticker=ticker_qa_norm or "",
                                question=user_question,
                                retrieved_chunks=retrieved,
                            )
                            ans = str(grounded.get("answer") or "").strip()
                            llm_ok = bool(grounded.get("_ok"))
                            if llm_ok and ans:
                                answer = ans
                                qa_source = "llm_grounded"
                            else:
                                provider_error = str(grounded.get("_provider_error") or "").strip()
                                fallback_reason = str(grounded.get("_reason") or "LLM fallback").strip()
                                if provider_error:
                                    fallback_reason = f"{fallback_reason} ({provider_error})"

                    st.markdown("### Answer:")
                    st.write(answer)
                    st.caption(f"Answer source: `{qa_source}`")
                    if qa_source != "llm_grounded":
                        st.caption(f"Fallback reason: {fallback_reason or 'LLM fallback'}")
                    with st.expander("Advanced", expanded=False):
                        st.caption(
                            "LLM grounded QA enabled: "
                            f"`{USE_LLM_GROUNDED_QA}` · model: `{os.getenv('LLM_MODEL', 'gpt-4o-mini')}`"
                        )
                    st.markdown("### Evidence / Sources")
                    if not sources:
                        st.caption("No filing sources available for this answer.")
                    else:
                        for src in sources:
                            rank = src.get("rank", "?")
                            ticker = src.get("ticker") or "UNKNOWN"
                            filename = src.get("filename") or "Unknown file"
                            filing_year = src.get("filing_year", "—")
                            section = src.get("section_title") or "Section not available"
                            chunk_id = src.get("chunk_id") or "—"
                            st.markdown(
                                f"- **{ticker}** · {filename} · {filing_year} · {section}"
                            )
                            preview = src.get("evidence_preview") or ""
                            if preview:
                                with st.expander(f"Preview source {rank}", expanded=False):
                                    st.text(preview)

                    if show_retrieved_chunks and debug_result is not None:
                        req = debug_result.get("requested_ticker")
                        tks = debug_result.get("retrieved_chunk_tickers", [])
                        strict_on = debug_result.get("strict_ticker_filter_applied")
                        n0 = debug_result.get("retrieval_initial_candidate_count")
                        n_exact = debug_result.get("retrieval_after_exact_dedupe_count")
                        n_near = debug_result.get("retrieval_after_near_dup_suppression_count")
                        f_ids = debug_result.get("retrieval_final_chunk_ids") or []
                        f_secs = debug_result.get("retrieval_final_section_titles") or []
                        st.caption(
                            f"**Retrieval debug:** requested_ticker=`{req}` · "
                            f"strict_ticker_filter=`{strict_on}` · chunk_tickers={tks!r}"
                        )
                        if (
                            n0 is not None
                            and n_exact is not None
                            and n_near is not None
                        ):
                            st.caption(
                                f"**RAG pool:** initial **{n0}** → after exact chunk_id dedupe **{n_exact}** "
                                f"→ after near-dup suppression **{n_near}** "
                                f"(final context: **{len(retrieved)}** chunks)."
                            )
                        n_rin = debug_result.get("retrieval_rerank_input_candidate_count")
                        n_rout = debug_result.get("retrieval_rerank_output_candidate_count")
                        if n_rin is not None and n_rout is not None:
                            st.caption(
                                f"**Rerank:** **{n_rin}** candidates in → **{n_rout}** after heuristic rerank "
                                "(before diversity pick)."
                            )
                        if f_ids or f_secs:
                            st.markdown("**Final selection (post rerank + diversity):**")
                            st.json(
                                {
                                    "chunk_ids": f_ids,
                                    "section_titles": f_secs,
                                }
                            )
                        rr = debug_result.get("retrieval_rerank_scores") or []
                        if rr:
                            st.markdown("**Rerank scores (final context, heuristic):**")
                            st.json(rr)

                    if show_retrieved_chunks and retrieved:
                        st.markdown("### Retrieved chunks (debug)")
                        for ch in retrieved:
                            sec = (ch.get("section_title") or "").strip() or "—"
                            sec_short = (sec[:60] + "…") if len(sec) > 60 else sec
                            cid = ch.get("chunk_id") or "—"
                            label = (
                                f"Rank {ch.get('rank', '?')} | {ch.get('ticker', '—')} | "
                                f"{sec_short} | chunk {cid}"
                            )
                            with st.expander(label):
                                st.markdown(f"**Chunk ticker:** `{ch.get('ticker', '—')}`")
                                mreq = ch.get("matches_requested_ticker")
                                if mreq is not None:
                                    st.markdown(f"**Matches requested ticker:** `{mreq}`")
                                st.markdown(f"**Filename:** `{ch.get('filename') or '—'}`")
                                st.markdown(f"**Filing year:** `{ch.get('filing_year', '—')}`")
                                st.markdown(f"**Section title:** {ch.get('section_title') or '—'}")
                                st.markdown(f"**Chunk index:** `{ch.get('chunk_index', '—')}`")
                                st.markdown(f"**Chunk strategy:** `{ch.get('chunk_strategy') or '—'}`")
                                if ch.get("rerank_score") is not None:
                                    st.markdown(f"**Rerank score:** `{ch.get('rerank_score')}`")
                                if ch.get("vector_rank_before_rerank") is not None:
                                    st.markdown(
                                        f"**Vector rank before rerank:** `{ch.get('vector_rank_before_rerank')}`"
                                    )
                                st.markdown("**Text preview:**")
                                st.text(ch.get("text_preview") or "")
                    elif show_retrieved_chunks:
                        st.caption("No chunks were returned for this question (see answer above).")

                except Exception as e:
                    st.error(f"Error calling LLM: {e}")

    # --- Tab 2: Investment Score ---
    with tab2:
        render_investment_score_tab(shared_company_id=st.session_state.get("shared_company_id"))

    # --- Tab 3: Fraud Detection ---
    with tab3:
        st.header("Fraud Analysis")
        
        st.markdown(
        "Select a preset case study or enter a custom ticker."
        )
        
        # Presets
        presets = {
            "JAMN – classic pump-and-dump example": {
                "ticker": "JAMN",
                "start": "2010-01-01",
                "end": "2012-12-31",
                "pump_start": "2011-01-01",
                "pump_end": "2011-09-30"
            },
            "OST – Chinese tech pump-and-dump example": {
                "ticker": "OST",
                "start": "2025-04-01",
                "end": "2025-09-30",
                "pump_start": "2025-05-15",
                "pump_end": "2025-07-15"
            },
            "SMLP – normal small-cap baseline": {
                "ticker": "SMLP",
                "start": "2023-01-01",
                "end": "2025-10-31",
                "pump_start": None,
                "pump_end": None
            },
            "SNDL – normal small-cap baseline": {
                "ticker": "SNDL",
                "start": "2023-01-01",
                "end": "2025-10-31",
                "pump_start": None,
                "pump_end": None
            }
        }
        
        selected_preset = st.selectbox("Choose a Case Study:", list(presets.keys()))
        case_data = presets[selected_preset]
        
        col1, col2 = st.columns(2)
        with col1:
            fraud_ticker = st.text_input("Ticker:", value=case_data["ticker"], key="fraud_ticker")
        with col2:
            st.text(f"Date Range: {case_data['start']} to {case_data['end']}")
        method_label = st.selectbox(
            "Detection Method",
            options=["Isolation Forest", "DBSCAN", "Autoregressive", "Transformer Autoencoder"],
            index=0,
            key="fraud_detection_method",
            help="Choose anomaly detector to apply on the same engineered feature matrix.",
        )
        method_map = {
            "Isolation Forest": "isolation_forest",
            "DBSCAN": "dbscan",
            "Autoregressive": "autoregressive",
            "Transformer Autoencoder": "transformer_autoencoder",
        }
        selected_method = method_map.get(method_label, "isolation_forest")
        show_method_compare = st.checkbox(
            "Show quick method comparison (Isolation Forest vs DBSCAN)",
            value=False,
            key="fraud_show_method_compare",
        )
            
        if st.button("Run Fraud Analysis"):
            try:
                with st.spinner(f"Analyzing {fraud_ticker}..."):
                    start_date = case_data["start"]
                    end_date = case_data["end"]
                    p_start = case_data["pump_start"]
                    p_end = case_data["pump_end"]
                    
                    result = run_fraud_analysis_for_ticker(
                        ticker=fraud_ticker,
                        start=start_date,
                        end=end_date,
                        method=selected_method,
                        pump_start=p_start,
                        pump_end=p_end,
                        use_cache=True 
                    )
                
                if result.total_points == 0:
                    st.warning(f"No data found for {fraud_ticker}.")
                else:
                    st.caption(
                        f"Method: `{str(getattr(result, 'detection_method', selected_method))}`"
                    )
                    # Metrics
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Data Points", result.total_points)
                    m2.metric("Total Anomalies", result.total_anomalies)
                    m3.metric("Anomaly Ratio", f"{result.anomaly_ratio:.1%}")

                    summary_obj = getattr(result, "summary", None)
                    if summary_obj is not None:
                        st.divider()
                        st.markdown("### Anomaly Risk Summary")
                        r1, r2 = st.columns(2)
                        r1.metric("Anomaly Risk", str(getattr(summary_obj, "anomaly_risk_label", "unknown")).title())
                        r2.metric("Confidence", str(getattr(summary_obj, "anomaly_confidence", "unknown")).title())
                        st.caption(
                            f"Summary method: `{str(getattr(summary_obj, 'detection_method', selected_method))}`"
                        )
                        st.info(str(getattr(summary_obj, "interpretation_text", "Summary unavailable.")))
                        top_reasons = getattr(summary_obj, "top_warning_reasons", []) or []
                        if top_reasons:
                            st.markdown("**Top warning reasons**")
                            for reason in top_reasons:
                                st.markdown(f"- {reason}")
                    if selected_method == "dbscan" and result.total_anomalies == 0:
                        st.info(
                            "DBSCAN found no anomaly points for this case under current parameters "
                            "(all points may belong to regular clusters)."
                        )
                    if show_method_compare:
                        compare_rows: list[dict[str, Any]] = []
                        for meth in ("isolation_forest", "dbscan", "autoregressive"):
                            if meth == selected_method:
                                rr = result
                            else:
                                rr = run_fraud_analysis_for_ticker(
                                    ticker=fraud_ticker,
                                    start=start_date,
                                    end=end_date,
                                    method=meth,
                                    pump_start=p_start,
                                    pump_end=p_end,
                                    use_cache=True,
                                )
                            s = getattr(rr, "summary", None)
                            compare_rows.append(
                                {
                                    "method": meth,
                                    "total_anomalies": rr.total_anomalies,
                                    "anomaly_ratio": rr.anomaly_ratio,
                                    "rule_based_flag_count": getattr(s, "rule_based_flag_count", None),
                                    "risk_label": getattr(s, "anomaly_risk_label", None),
                                    "confidence": getattr(s, "anomaly_confidence", None),
                                }
                            )
                        st.markdown("### Method Comparison")
                        st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)
                    else:
                        st.caption("Summary unavailable.")
                    
                    if result.in_pump_window_count is not None:
                        st.divider()
                        st.markdown("### Evaluation vs Known Pump Window")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Anomalies in Window", result.in_pump_window_count)
                        
                        prec_str = f"{result.precision_window:.1%}" if result.precision_window is not None else "N/A"
                        rec_str = f"{result.recall_window:.1%}" if result.recall_window is not None else "N/A"
                        
                        c2.metric("Precision (vs Window)", prec_str)
                        c3.metric("Recall (vs Window)", rec_str)
                        
                        if result.in_pump_window_count > 5:
                            st.warning("⚠️ High number of anomalies detected during known pump window.")
                    
                    # Chart
                    st.subheader("Price & Anomalies")
                    
                    # Altair Chart
                    base = alt.Chart(result.anomalies_df.reset_index()).encode(
                        x=alt.X('Date:T', axis=alt.Axis(title='Date'))
                    ).properties(
                        width='container',
                        height=400
                    )
                    
                    # Line for Price
                    line = base.mark_line(color='blue', opacity=0.6).encode(
                        y=alt.Y('Close:Q', axis=alt.Axis(title='Close Price')),
                        tooltip=['Date', 'Close']
                    )
                    
                    # Red dots for Model Anomalies
                    anomalies = base.mark_circle(color='red', size=60, opacity=0.8).encode(
                        y='Close:Q',
                        tooltip=['Date', 'Close', 'anomaly_score']
                    ).transform_filter(
                        alt.datum.is_anomaly == 1
                    )
                    
                    # Orange/Yellow points for Rule-Based Flags
                    rule_flags = base.mark_point(shape='triangle-up', color='orange', size=100, fill='orange').encode(
                        y='Close:Q',
                        tooltip=['Date', 'Close', 'return', 'vol_zscore_20d']
                    ).transform_filter(
                        alt.datum.is_rule_pump == 1
                    )
                    
                    # Legends (Hack via creating dummy points or just text description)
                    st.altair_chart(line + anomalies + rule_flags, use_container_width=True)
                    
                    st.markdown("""
                    **Legend:**
                    - 🔵 **Blue Line**: Close Price
                    - 🔴 **Red Dot**: Model Anomaly (selected method)
                    - 🔶 **Orange Triangle**: Rule-Based Pump Flag (Return > 40% & Vol Z > 3.0)
                    """)

            except Exception as e:
                st.error(f"Analysis failed: {e}")

if __name__ == "__main__":
    main()
