import json
import os
from typing import Any, Dict, List

from src.llm.client import call_llm_text


def _json_from_text(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    if not txt:
        return {}
    # Fast path: strict JSON object.
    try:
        return json.loads(txt)
    except Exception:
        pass

    # Common model behavior: JSON wrapped in markdown fences.
    if "```" in txt:
        fence_start = txt.find("```")
        while fence_start != -1:
            fence_end = txt.find("```", fence_start + 3)
            if fence_end == -1:
                break
            body = txt[fence_start + 3 : fence_end].strip()
            if body.lower().startswith("json"):
                body = body[4:].strip()
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            fence_start = txt.find("```", fence_end + 3)

    # Last resort: take outermost JSON object substring.
    try:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(txt[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return {}


def grounded_qa_synthesis(
    *,
    ticker: str,
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Filing-grounded QA synthesis.
    Uses only provided retrieved chunks from the existing retrieval pipeline.
    """
    payload = {
        "ticker": (ticker or "").strip().upper() or "UNKNOWN",
        "question": question,
        "retrieved_chunks": retrieved_chunks,
        "required_output_json_schema": {
            "answer": "string",
            "evidence_used": ["string"],
            "evidence_note": "string",
        },
    }
    system_prompt = (
        "You are a strict filing-grounded reasoning assistant. "
        "Use only the supplied evidence chunks. "
        "Do not invent facts. "
        "If evidence is insufficient, explicitly say so. "
        "Return JSON only."
    )
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    if not str(os.getenv("OPENAI_API_KEY", "")).strip():
        return {
            "answer": "Insufficient filing evidence to answer confidently.",
            "evidence_used": [],
            "evidence_note": "Answer is grounded only in the provided filing chunks.",
            "_ok": False,
            "_reason": "missing API key",
            "_provider_error": "",
            "_model": model_name,
        }

    raw = ""
    try:
        raw = call_llm_text(json.dumps(payload), system_prompt=system_prompt, temperature=0.0)
    except Exception as e:
        return {
            "answer": "Insufficient filing evidence to answer confidently.",
            "evidence_used": [],
            "evidence_note": "Answer is grounded only in the provided filing chunks.",
            "_ok": False,
            "_reason": "LLM exception",
            "_provider_error": str(e),
            "_model": model_name,
        }

    if not str(raw or "").strip():
        return {
            "answer": "Insufficient filing evidence to answer confidently.",
            "evidence_used": [],
            "evidence_note": "Answer is grounded only in the provided filing chunks.",
            "_ok": False,
            "_reason": "empty response",
            "_provider_error": "",
            "_model": model_name,
        }

    parsed = _json_from_text(raw)
    if not parsed:
        return {
            "answer": "Insufficient filing evidence to answer confidently.",
            "evidence_used": [],
            "evidence_note": "Answer is grounded only in the provided filing chunks.",
            "_ok": False,
            "_reason": "invalid JSON from LLM",
            "_provider_error": "",
            "_model": model_name,
        }

    answer = str(parsed.get("answer") or "").strip()
    if not answer:
        return {
            "answer": "Insufficient filing evidence to answer confidently.",
            "evidence_used": [],
            "evidence_note": "Answer is grounded only in the provided filing chunks.",
            "_ok": False,
            "_reason": "schema validation failure",
            "_provider_error": "",
            "_model": model_name,
        }

    return {
        "answer": answer,
        "evidence_used": [
            str(x) for x in (parsed.get("evidence_used") or []) if str(x).strip()
        ],
        "evidence_note": str(
            parsed.get("evidence_note")
            or "Answer is grounded only in the provided filing chunks."
        ),
        "_ok": True,
        "_reason": "",
        "_provider_error": "",
        "_model": model_name,
    }
