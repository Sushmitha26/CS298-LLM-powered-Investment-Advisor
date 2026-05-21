import json
from typing import Any, Dict, List

from src.llm.client import call_llm_text


def _json_from_text(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    if not txt:
        return {}
    try:
        return json.loads(txt)
    except Exception:
        try:
            start = txt.find("{")
            end = txt.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(txt[start : end + 1])
        except Exception:
            return {}
    return {}


def grounded_unified_summary(
    *,
    shared_context: Dict[str, Any],
    fundamentals_snapshot: Dict[str, Any],
    anomaly_snapshot: Dict[str, Any],
    filing_evidence_snippets: List[Dict[str, Any]],
    fallback_rule_based_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate strict grounded unified summary JSON using only provided inputs.
    """
    payload = {
        "shared_context": shared_context,
        "fundamentals_snapshot": fundamentals_snapshot,
        "anomaly_snapshot": anomaly_snapshot,
        "filing_evidence_snippets": filing_evidence_snippets,
        "fallback_rule_based_summary": fallback_rule_based_summary,
        "required_output_json_schema": {
            "overall_stance": "string",
            "strengths": ["string"],
            "risks": ["string"],
            "anomaly_watch": "string",
            "suggested_next_questions": ["string"],
            "suggested_next_action": "string",
            "evidence_sources": ["string"],
            "evidence_basis_note": "string",
        },
    }
    system_prompt = (
        "You are a strict grounded financial synthesis assistant. "
        "Use only provided inputs. "
        "Do not invent facts or numbers. "
        "If filing evidence snippets are missing/empty, state filing evidence was unavailable. "
        "Return JSON only."
    )
    raw = call_llm_text(json.dumps(payload), system_prompt=system_prompt, temperature=0.0)
    parsed = _json_from_text(raw)
    return {
        "overall_stance": parsed.get("overall_stance"),
        "strengths": parsed.get("strengths") or [],
        "risks": parsed.get("risks") or [],
        "anomaly_watch": parsed.get("anomaly_watch"),
        "suggested_next_questions": parsed.get("suggested_next_questions") or [],
        "suggested_next_action": parsed.get("suggested_next_action"),
        "evidence_sources": parsed.get("evidence_sources") or [],
        "evidence_basis_note": parsed.get("evidence_basis_note"),
    }
