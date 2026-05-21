from __future__ import annotations

import json
import os
import ast
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.models.investment_scoring import investment_scoring_config_summary
from src.rag.pipeline import (
    TOP_K_INITIAL,
    chroma_collection_name_for_strategy,
    default_rag_chroma_directory,
    read_rag_manifest,
)

# Keep chunking values explicit and report-friendly; these are the defaults used by
# scripts/build_rag_index.py when creating chunked filing corpora.
DEFAULT_RAG_CHUNK_SIZE = 1500
DEFAULT_RAG_CHUNK_OVERLAP = 200
DEFAULT_ASK_FILINGS_TOP_K = 4
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
DEFAULT_AR_LAGS = 10
DEFAULT_TRAIN_WINDOW = 120
DEFAULT_RESIDUAL_STD_WINDOW = 30
DEFAULT_AR_Z_THRESHOLD = 3.0
TR_DEFAULT_WINDOW = 20
TR_DEFAULT_D_MODEL = 32
TR_DEFAULT_NHEAD = 4
TR_DEFAULT_N_ENCODER_LAYERS = 2
TR_DEFAULT_DIM_FEEDFORWARD = 128
TR_DEFAULT_STD_WINDOW = 30
TR_DEFAULT_Z_THRESHOLD = 2.5
TR_DEFAULT_EPOCHS = 30
TR_DEFAULT_BATCH_SIZE = 64
TR_DEFAULT_LR = 1e-3


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_fraud_method_sets_from_benchmark() -> Dict[str, Any]:
    """
    Parse BASE_METHODS/OPTIONAL_METHODS from scripts/eval_fraud_benchmark.py without importing.
    """
    script_path = _project_root() / "scripts" / "eval_fraud_benchmark.py"
    if not script_path.exists():
        return {"base_methods": ["isolation_forest", "dbscan"], "optional_methods": []}
    try:
        text = script_path.read_text(encoding="utf-8")
        module = ast.parse(text)
        values: Dict[str, Any] = {}
        for node in module.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"BASE_METHODS", "OPTIONAL_METHODS"}:
                    values[target.id] = ast.literal_eval(node.value)
        base_methods = list(values.get("BASE_METHODS", ("isolation_forest", "dbscan")))
        optional_methods = list(values.get("OPTIONAL_METHODS", ()))
        return {"base_methods": base_methods, "optional_methods": optional_methods}
    except Exception as ex:
        return {
            "base_methods": ["isolation_forest", "dbscan"],
            "optional_methods": [],
            "load_warning": str(ex),
        }


def _fundamentals_canonical_mapping_summary() -> Dict[str, Any]:
    """
    Best-effort read of fundamentals canonical aliases/score-input mappings.
    """
    try:
        from data.fundamentals_processing import (  # type: ignore
            CANONICAL_FEATURE_ALIASES,
            REVENUE_INDICATOR_PRIORITY,
            SCORE_INPUT_CLIP_SPECS,
        )

        alias_counts = {k: len(v) for k, v in CANONICAL_FEATURE_ALIASES.items()}
        return {
            "canonical_alias_feature_count": len(CANONICAL_FEATURE_ALIASES),
            "canonical_alias_counts_by_feature": alias_counts,
            "revenue_indicator_priority": list(REVENUE_INDICATOR_PRIORITY),
            "score_input_clip_spec_count": len(SCORE_INPUT_CLIP_SPECS),
            "score_input_clip_specs": [
                {
                    "source_column": src,
                    "score_input_column": out,
                    "clip_range": [float(bounds[0]), float(bounds[1])],
                }
                for src, out, bounds in SCORE_INPUT_CLIP_SPECS
            ],
        }
    except Exception as ex:
        return {
            "canonical_alias_feature_count": None,
            "canonical_alias_counts_by_feature": {},
            "revenue_indicator_priority": [],
            "score_input_clip_spec_count": 0,
            "score_input_clip_specs": [],
            "load_warning": str(ex),
        }


def _ask_filings_config(strategy: str, top_k: int) -> Dict[str, Any]:
    persist_dir = os.path.abspath(default_rag_chroma_directory())
    collection_name = chroma_collection_name_for_strategy(strategy)
    manifest = read_rag_manifest(persist_dir, strategy) or {}

    embedding_model_effective = manifest.get("embedding_model", "text-embedding-3-small")
    chunk_strategy = manifest.get("chunking_strategy", strategy)

    return {
        "llm_grounded_answer_model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "embedding_model": embedding_model_effective,
        "vector_store_type": "Chroma",
        "persist_directory": persist_dir,
        "collection_name": collection_name,
        "chunking_strategy": chunk_strategy,
        "chunk_size_chars": DEFAULT_RAG_CHUNK_SIZE,
        "chunk_overlap_chars": DEFAULT_RAG_CHUNK_OVERLAP,
        "default_top_k_retrieval": int(top_k),
        "initial_retrieval_pool_before_rerank": int(TOP_K_INITIAL),
        "reranking_enabled": True,
        "reranking_method": (
            "heuristic rerank (vector rank + keyword overlap + section bonus) "
            "with diversity-aware greedy selection"
        ),
        "ticker_constrained_retrieval_enabled": True,
        "fallback_rule_based_available": True,
        "manifest_snapshot": {
            "total_chunks": manifest.get("total_chunks"),
            "max_chunks_per_ticker": manifest.get("max_chunks_per_ticker"),
            "raw_chunks_before_balance": manifest.get("raw_chunks_before_balance"),
        },
    }


def _fraud_config() -> Dict[str, Any]:
    method_sets = _load_fraud_method_sets_from_benchmark()
    return {
        "enabled_methods": {
            "default_method": "isolation_forest",
            "supported_methods": [
                "isolation_forest",
                "dbscan",
                "autoregressive",
                "transformer_autoencoder",
            ],
            "benchmark_base_methods": method_sets.get("base_methods", []),
            "benchmark_optional_methods": method_sets.get("optional_methods", []),
        },
        "feature_engineering": {
            "computed_feature_columns": [
                "return",
                "vol_zscore_5d",
                "vol_zscore_20d",
                "ret_zscore_5d",
                "ret_zscore_20d",
                "hl_range_norm",
            ],
            "model_feature_selection_rule": (
                "train_detect_anomalies selects columns containing 'zscore' or 'hl_range', "
                "plus column named exactly 'return'"
            ),
        },
        "isolation_forest": {
            "contamination": 0.02,
            "random_state": 42,
            "anomaly_labeling": "zscore threshold on inverted decision_function",
            "anomaly_z_threshold": 2.5,
        },
        "dbscan": {
            "eps": 1.2,
            "min_samples": 8,
            "anomaly_label": "cluster_label == -1",
        },
        "autoregressive_detector": {
            "method_type": "rolling autoregressive residual detector",
            "predicts": "log returns (one-step-ahead)",
            "lag_order_p": DEFAULT_AR_LAGS,
            "rolling_train_window": DEFAULT_TRAIN_WINDOW,
            "residual_std_window": DEFAULT_RESIDUAL_STD_WINDOW,
            "anomaly_threshold_z": DEFAULT_AR_Z_THRESHOLD,
        },
        "transformer_autoencoder": {
            "window": TR_DEFAULT_WINDOW,
            "d_model": TR_DEFAULT_D_MODEL,
            "nhead": TR_DEFAULT_NHEAD,
            "n_encoder_layers": TR_DEFAULT_N_ENCODER_LAYERS,
            "dim_feedforward": TR_DEFAULT_DIM_FEEDFORWARD,
            "std_window": TR_DEFAULT_STD_WINDOW,
            "z_threshold": TR_DEFAULT_Z_THRESHOLD,
            "epochs": TR_DEFAULT_EPOCHS,
            "batch_size": TR_DEFAULT_BATCH_SIZE,
            "learning_rate": TR_DEFAULT_LR,
        },
    }


def _advisor_config() -> Dict[str, Any]:
    return {
        "advisor_llm_model": DEFAULT_LLM_MODEL,
        "structured_prior_enabled": True,
        "recommendation_prior_logic_summary": (
            "compute_structured_recommendation_prior combines fundamentals recommendation + "
            "fraud risk + filing stress patterns to set a default verdict."
        ),
        "missing_evidence_behavior": (
            "falls back to rule_based_advisor_fallback when LLM disabled, malformed, or fails; "
            "insufficient modules degrade recommendation/confidence conservatively."
        ),
        "evidence_source_categories": ["filings", "fundamentals", "fraud", "market_context"],
        "answer_sources": ["llm_advisor_grounded", "fallback_rule_based"],
    }


def build_run_config_summary(
    *,
    rag_strategy: str = "section_aware",
    qa_top_k: int = DEFAULT_ASK_FILINGS_TOP_K,
) -> Dict[str, Any]:
    """
    Build project-wide effective configuration snapshot for report reproducibility.
    """
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(_project_root()),
        "ask_filings": _ask_filings_config(rag_strategy, qa_top_k),
        "fundamentals_scoring": {
            **investment_scoring_config_summary(),
            "canonical_field_mapping_summary": _fundamentals_canonical_mapping_summary(),
        },
        "fraud_detection": _fraud_config(),
        "advisor_synthesis": _advisor_config(),
    }


def write_run_config_summary(
    *,
    output_path: Path,
    rag_strategy: str = "section_aware",
    qa_top_k: int = DEFAULT_ASK_FILINGS_TOP_K,
) -> Dict[str, Any]:
    summary = build_run_config_summary(rag_strategy=rag_strategy, qa_top_k=qa_top_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
