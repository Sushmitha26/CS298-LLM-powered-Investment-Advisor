import json
import re
from typing import Any, Dict, List, Optional

from src.llm.client import call_llm_text


ADVISOR_VERDICTS = {
    "favorable",
    "cautious",
    "avoid_for_now",
    "insufficient_evidence",
}
TIME_HORIZONS = {"short_term", "long_term", "general", "unclear"}
CONFIDENCE_LEVELS = {"low", "medium", "high"}

# Phrases in filing snippets that indicate serious / company-specific stress (bear-case relevant).
_MATERIAL_NEGATIVE_FILING_PATTERNS: tuple[str, ...] = (
    r"going concern",
    r"substantial doubt",
    r"material weakness",
    r"internal control",
    r"liquidity risk",
    r"liquidity constraint",
    r"debt covenant",
    r"covenant violation",
    r"default",
    r"bankruptcy",
    r"bankrupt",
    r"insolvency",
    r"restructuring",
    r"impairment charge",
    r"goodwill impairment",
    r"persistent loss",
    r"net loss",
    r"negative cash flow",
    r"unable to continue",
    r"severe operational",
    r"litigation outcome.*material",
)

def route_question_intent(question: str) -> str:
    """Route user question into 'advisor' or 'filing' intent."""
    q = (question or "").strip().lower()
    if not q:
        return "filing"
    advisor_patterns = [
        r"\bshould i buy\b",
        r"\bgood (long[- ]term )?investment\b",
        r"\bshould i avoid\b",
        r"\btoo risky\b",
        r"\bis .* risky\b",
        r"\blong[- ]term\b",
        r"\bshort[- ]term\b",
        r"\bthis week\b",
        r"\bnear[- ]term\b",
        r"\binvest(ing|ment)?\b",
    ]
    for pat in advisor_patterns:
        if re.search(pat, q):
            return "advisor"
    return "filing"


def infer_time_horizon(question: str) -> str:
    q = (question or "").lower()
    if any(k in q for k in ("this week", "near-term", "near term", "short-term", "short term", "swing", "buy now", "trade now")):
        return "short_term"
    if any(k in q for k in ("long-term", "long term", "multi-year", "multi year", "5 years", "hold", "investment")):
        return "long_term"
    if "?" in q:
        return "general"
    return "unclear"


def _is_short_term_timing_question(question: str) -> bool:
    q = (question or "").lower()
    timing_signals = (
        "this week",
        "buy now",
        "short-term",
        "short term",
        "near-term",
        "near term",
        "swing",
        "trade",
    )
    return any(s in q for s in timing_signals)


def _confidence_from_modules(module_availability: Dict[str, Any]) -> str:
    present = sum(
        1
        for k in ("filings", "fundamentals", "fraud")
        if bool(module_availability.get(k))
    )
    if present >= 3:
        return "high"
    if present == 2:
        return "medium"
    return "low"


def _normalize_fundamentals_recommendation(rec: str) -> str:
    """Returns lowercased label: strong|good|moderate|weak|unrated|unavailable"""
    r = (rec or "").strip().lower()
    if r in {"", "unavailable", "unrated"}:
        return "unavailable"
    if r in {"strong", "good", "moderate", "weak"}:
        return r
    return "unavailable"


def _snippet_joined_text(evidence_payload: Dict[str, Any]) -> str:
    snippets = (evidence_payload.get("filing_evidence") or {}).get("snippets") or []
    parts: List[str] = []
    for s in snippets:
        if isinstance(s, dict):
            parts.append(str(s.get("text_preview") or s.get("section_title") or ""))
    return " ".join(parts).lower()


def has_material_negative_filing_evidence(evidence_payload: Dict[str, Any]) -> bool:
    """True if filing text suggests serious stress — not ordinary risk-factor boilerplate."""
    blob = _snippet_joined_text(evidence_payload)
    if not blob.strip():
        return False
    for pat in _MATERIAL_NEGATIVE_FILING_PATTERNS:
        if re.search(pat, blob, re.IGNORECASE):
            return True
    return False


def compute_structured_recommendation_prior(
    question: str,
    evidence_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Structured prior anchored on fundamentals + fraud + evidence completeness.

    Maps to UI verdicts: favorable | cautious | avoid_for_now | insufficient_evidence
    """
    modules = evidence_payload.get("module_availability") or {}
    fundamentals_available = bool(modules.get("fundamentals"))
    fraud_available = bool(modules.get("fraud"))
    filings_available = bool(modules.get("filings"))

    fund = evidence_payload.get("fundamentals_snapshot") or {}
    anom = evidence_payload.get("anomaly_snapshot") or {}

    rec = _normalize_fundamentals_recommendation(str(fund.get("recommendation") or ""))
    risk = str(anom.get("overall_risk") or "unavailable").strip().lower()
    if not fraud_available or not anom.get("available"):
        risk = "unavailable"

    short_term_timing = _is_short_term_timing_question(question)
    material_negative_filing = has_material_negative_filing_evidence(evidence_payload)

    # Cannot anchor without core modules
    if not fundamentals_available and not fraud_available:
        return {
            "recommendation": "insufficient_evidence",
            "confidence": "low",
            "prior_summary": "Insufficient structural evidence (fundamentals and anomaly unavailable).",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": short_term_timing,
        }

    # Short-term timing: never infer price direction; stay cautious unless nothing to lean on
    if short_term_timing:
        if fundamentals_available or fraud_available:
            return {
                "recommendation": "cautious",
                "confidence": "medium" if (fundamentals_available and fraud_available) else "low",
                "prior_summary": "Near-term timing cannot be inferred; posture is cautious pending more context.",
                "material_negative_filing": material_negative_filing,
                "short_term_timing": True,
            }
        return {
            "recommendation": "insufficient_evidence",
            "confidence": "low",
            "prior_summary": "Insufficient evidence for timing-style question.",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": True,
        }

    # Fundamentals missing but fraud says something nontrivial — lean defensive
    if not fundamentals_available and fraud_available and risk in {"medium", "high"}:
        return {
            "recommendation": "avoid_for_now",
            "confidence": "low",
            "prior_summary": "Fundamentals unavailable while anomaly/fraud risk is nontrivial.",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": False,
        }

    # High anomaly / pump-like concern
    if risk == "high":
        return {
            "recommendation": "avoid_for_now",
            "confidence": "medium" if fraud_available else "low",
            "prior_summary": "Elevated anomaly/fraud risk label.",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": False,
        }

    # Weak fundamentals → cautious (per policy)
    if rec == "weak":
        return {
            "recommendation": "cautious",
            "confidence": "medium" if fundamentals_available else "low",
            "prior_summary": "Weak fundamentals recommendation.",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": False,
        }

    # Medium anomaly → cautious (genuinely mixed behavioral evidence)
    if risk == "medium":
        return {
            "recommendation": "cautious",
            "confidence": "medium",
            "prior_summary": "Medium anomaly/fraud risk — mixed behavioral signals.",
            "material_negative_filing": material_negative_filing,
            "short_term_timing": False,
        }

    # Fundamentals available but fraud/anomaly snapshot missing — anchor on fundamentals only
    if not fraud_available and fundamentals_available:
        if material_negative_filing:
            return {
                "recommendation": "cautious",
                "confidence": "medium",
                "prior_summary": "Material stress signals in filings; anomaly snapshot not available.",
                "material_negative_filing": True,
                "short_term_timing": False,
            }
        if rec in {"good", "strong"}:
            return {
                "recommendation": "favorable",
                "confidence": "medium",
                "prior_summary": "Good/strong fundamentals profile; anomaly snapshot not run — confirm in Fraud tab.",
                "material_negative_filing": False,
                "short_term_timing": False,
            }
        if rec == "moderate":
            return {
                "recommendation": "favorable",
                "confidence": "medium",
                "prior_summary": "Moderate fundamentals; anomaly snapshot not run.",
                "material_negative_filing": False,
                "short_term_timing": False,
            }
        if rec == "weak":
            return {
                "recommendation": "cautious",
                "confidence": "medium",
                "prior_summary": "Weak fundamentals with no anomaly cross-check.",
                "material_negative_filing": material_negative_filing,
                "short_term_timing": False,
            }

    # Low / benign anomaly with usable fundamentals (both modules when fraud exists)
    if risk in {"low", "unavailable"}:
        if material_negative_filing:
            return {
                "recommendation": "cautious",
                "confidence": "medium",
                "prior_summary": "Filing excerpts suggest material financial/operational stress.",
                "material_negative_filing": True,
                "short_term_timing": False,
            }
        if rec in {"good", "strong"} and fundamentals_available and fraud_available:
            conf = "high" if filings_available else "medium"
            return {
                "recommendation": "favorable",
                "confidence": conf,
                "prior_summary": "Strong/good fundamentals with low anomaly concern.",
                "material_negative_filing": False,
                "short_term_timing": False,
            }
        if rec == "moderate" and fundamentals_available and fraud_available:
            return {
                "recommendation": "favorable",
                "confidence": "medium",
                "prior_summary": "Moderate fundamentals with low anomaly concern — balanced, not defensive by default.",
                "material_negative_filing": False,
                "short_term_timing": False,
            }

    # Fallback: incomplete picture
    return {
        "recommendation": "insufficient_evidence",
        "confidence": "low",
        "prior_summary": "Evidence mix does not support a firm structured prior.",
        "material_negative_filing": material_negative_filing,
        "short_term_timing": False,
    }


def _guardrail_llm_recommendation(
    llm_rec: str,
    prior: Dict[str, Any],
    evidence_payload: Dict[str, Any],
) -> str:
    """
    Keep LLM from downgrading a favorable prior to cautious based only on generic filing language.
    Allow downgrade only when material filing negatives or elevated fraud risk justify it.
    """
    pr = prior.get("recommendation") or "insufficient_evidence"
    if pr not in ADVISOR_VERDICTS:
        pr = "insufficient_evidence"
    lr = str(llm_rec or "").strip().lower()
    if lr not in ADVISOR_VERDICTS:
        lr = pr

    risk = str((evidence_payload.get("anomaly_snapshot") or {}).get("overall_risk") or "").strip().lower()
    material = bool(prior.get("material_negative_filing")) or has_material_negative_filing_evidence(evidence_payload)

    # Safety: never let LLM soften avoid / insufficient
    if pr in {"avoid_for_now", "insufficient_evidence"}:
        return pr

    if pr == "favorable":
        if lr in {"cautious", "avoid_for_now"}:
            if risk == "high" or material or lr == "avoid_for_now":
                return lr
            return "favorable"
        return lr if lr in ADVISOR_VERDICTS else pr

    if pr == "cautious":
        # Do not upgrade to favorable without explicit strong signals — keep cautious or allow insufficient
        if lr == "favorable":
            return "cautious"
        return lr if lr in ADVISOR_VERDICTS else pr

    return lr if lr in ADVISOR_VERDICTS else pr


def _json_from_text(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    if not txt:
        return {}
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass

    if "```" in txt:
        start = txt.find("```")
        while start != -1:
            end = txt.find("```", start + 3)
            if end == -1:
                break
            body = txt[start + 3 : end].strip()
            if body.lower().startswith("json"):
                body = body[4:].strip()
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            start = txt.find("```", end + 3)

    try:
        s = txt.find("{")
        e = txt.rfind("}")
        if s != -1 and e > s:
            parsed = json.loads(txt[s : e + 1])
            return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    return {}


def build_advisor_evidence_payload(
    *,
    shared_context: Dict[str, Any],
    fundamentals_snapshot: Dict[str, Any],
    anomaly_snapshot: Dict[str, Any],
    filing_evidence_snippets: List[Dict[str, Any]],
    market_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a single grounded evidence object for advisor reasoning."""
    filings_available = bool(filing_evidence_snippets)
    fundamentals_available = bool(fundamentals_snapshot.get("available"))
    fraud_available = bool(anomaly_snapshot.get("available"))
    market_available = bool(market_context)
    return {
        "shared_context": shared_context,
        "fundamentals_snapshot": fundamentals_snapshot,
        "anomaly_snapshot": anomaly_snapshot,
        "filing_evidence": {
            "available": filings_available,
            "snippets": filing_evidence_snippets[:6],
            "note": (
                "Filing snippets available from indexed evidence."
                if filings_available
                else "Filing snippets unavailable for current strategy/ticker."
            ),
        },
        "market_context": market_context or {"available": False, "note": "No market context module attached."},
        "module_availability": {
            "fundamentals": fundamentals_available,
            "fraud": fraud_available,
            "filings": filings_available,
            "market_context": market_available,
        },
    }


def _normalize_advisor_output(raw: Dict[str, Any], default_horizon: str, answer_source: str) -> Dict[str, Any]:
    verdict = str(raw.get("verdict") or raw.get("recommendation") or "insufficient_evidence").strip().lower()
    if verdict not in ADVISOR_VERDICTS:
        verdict = "insufficient_evidence"

    horizon = str(raw.get("time_horizon") or default_horizon).strip().lower()
    if horizon not in TIME_HORIZONS:
        horizon = "unclear"

    bull_case = [str(x).strip() for x in (raw.get("bull_case") or raw.get("key_reasons") or []) if str(x).strip()]
    bear_case = [str(x).strip() for x in (raw.get("bear_case") or raw.get("key_risks") or []) if str(x).strip()]
    evidence_used = [
        str(x).strip()
        for x in (raw.get("evidence_sources") or raw.get("evidence_used") or [])
        if str(x).strip() in {"filings", "fundamentals", "fraud", "market_context"}
    ]
    confidence = str(raw.get("confidence") or "").strip().lower()
    if confidence not in CONFIDENCE_LEVELS:
        confidence = "low"
    missing_evidence = [str(x).strip() for x in (raw.get("missing_evidence") or []) if str(x).strip()]

    return {
        "answer": str(raw.get("answer") or "").strip(),
        "recommendation": verdict,
        "confidence": confidence,
        "time_horizon": horizon,
        "bull_case": bull_case,
        "bear_case": bear_case,
        "fraud_caution": str(raw.get("fraud_caution") or "").strip(),
        "evidence_used": evidence_used,
        "missing_evidence": missing_evidence,
        "suggested_next_step": str(raw.get("suggested_next_step") or raw.get("next_step") or "").strip(),
        "answer_source": answer_source,
    }


def rule_based_advisor_fallback(question: str, evidence_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based fallback: structured recommendation prior + balanced bull/bear (no generic-risk overload)."""
    horizon = infer_time_horizon(question)
    fund = evidence_payload.get("fundamentals_snapshot") or {}
    anom = evidence_payload.get("anomaly_snapshot") or {}
    filing_block = evidence_payload.get("filing_evidence") or {}
    filing_available = bool(filing_block.get("available"))
    modules = evidence_payload.get("module_availability") or {}
    fundamentals_available = bool(modules.get("fundamentals"))
    fraud_available = bool(modules.get("fraud"))
    short_term_timing = _is_short_term_timing_question(question)

    rec = str(fund.get("recommendation") or "Unavailable").strip()
    conf = str(fund.get("confidence") or "Unavailable").strip()
    risk = str(anom.get("overall_risk") or "unavailable").strip().lower()
    if not fraud_available or not anom.get("available"):
        risk = "unavailable"

    prior = compute_structured_recommendation_prior(question, evidence_payload)
    verdict = str(prior.get("recommendation") or "insufficient_evidence")
    confidence = str(prior.get("confidence") or "low")
    if confidence not in CONFIDENCE_LEVELS:
        confidence = _confidence_from_modules(modules)
    prior_summary = str(prior.get("prior_summary") or "").strip()
    material_negative = bool(prior.get("material_negative_filing"))

    # Bull case — strengths + structured signals
    bull_case: List[str] = []
    for r in (fund.get("strengths") or [])[:2]:
        if str(r).strip():
            bull_case.append(str(r).strip())
    if rec and rec.lower() not in {"", "unavailable"}:
        bull_case.append(f"Fundamentals recommendation: {rec} ({conf} scoring confidence).")
    if filing_available:
        bull_case.append("Indexed filing snippets available for verification (Ask Filings).")
    if fraud_available and risk == "low":
        bull_case.append("Anomaly/fraud snapshot labeled lower concern.")
    elif fraud_available and risk in {"medium", "high"}:
        bull_case.append("Behavioral anomaly module ran — interpret alongside fundamentals.")

    # Bear case — avoid treating ordinary risk-factor language as distress unless material or weak fundamentals
    bear_case: List[str] = []
    rec_l = rec.strip().lower()
    if verdict in {"cautious", "avoid_for_now"} or rec_l == "weak" or risk in {"medium", "high"}:
        for r in (fund.get("risks") or [])[:2]:
            if str(r).strip():
                bear_case.append(str(r).strip())
        anom_note = str(anom.get("analyst_summary") or "").strip()
        if anom_note and risk in {"medium", "high"}:
            bear_case.append(anom_note)
    elif verdict == "favorable" and filing_available:
        bear_case.append(
            "Filings include standard public-company risks (competition, regulation, macroeconomic conditions, climate-related "
            "disclosures where applicable) — routine context, not by itself a bear thesis."
        )
        if rec_l == "moderate":
            risks_list = fund.get("risks") or []
            if isinstance(risks_list, list) and risks_list:
                top_r = str(risks_list[0]).strip()
                if top_r:
                    bear_case.append(f"Fundamentals watch item to monitor: {top_r}.")

    if material_negative:
        bear_case.append("Retrieved filing excerpts contain signals consistent with material stress — verify details in Ask Filings.")

    if short_term_timing:
        bear_case.append("Near-term price direction / catalyst timing cannot be inferred from current evidence.")

    if not bear_case:
        bear_case.append("No elevated bear-case evidence versus the structured prior.")

    fraud_caution = (
        "Elevated anomaly/fraud concern — prioritize behavioral risk review."
        if risk in {"high", "medium"}
        else (
            "No strong anomaly/fraud warning in the current snapshot."
            if fraud_available
            else "Anomaly/fraud snapshot not available — run Fraud Detection for this ticker if relevant."
        )
    )

    answer = (
        "This is not investment advice. "
        f"Structured prior: **{verdict}** ({confidence} confidence, {horizon} horizon). "
        + (prior_summary + " " if prior_summary else "")
    ).strip()
    if short_term_timing:
        answer += " Near-term market timing is not inferred here."

    next_step = (
        "Use Ask Filings for company-specific risk language; run Fraud Detection if anomaly context is missing."
        if filing_available or not fraud_available
        else "Cross-check disclosure themes in Ask Filings and monitor anomaly signals over time."
    )

    missing_evidence: List[str] = []
    if not filing_available:
        missing_evidence.append("Filing evidence unavailable")
    if not fundamentals_available:
        missing_evidence.append("Fundamentals unavailable")
    if not fraud_available:
        missing_evidence.append("Fraud/anomaly snapshot unavailable")
    missing_evidence.append("No live market/news catalyst data")
    if short_term_timing:
        missing_evidence.append("Short-term price direction cannot be inferred from current evidence")

    return _normalize_advisor_output(
        {
            "answer": answer,
            "verdict": verdict,
            "confidence": confidence,
            "time_horizon": horizon,
            "bull_case": bull_case or ["Limited positive evidence available."],
            "bear_case": bear_case,
            "fraud_caution": fraud_caution,
            "suggested_next_step": next_step,
            "evidence_sources": [
                x
                for x in [
                    "fundamentals" if fundamentals_available else "",
                    "fraud" if fraud_available else "",
                    "filings" if filing_available else "",
                ]
                if x
            ],
            "missing_evidence": missing_evidence,
        },
        default_horizon=horizon,
        answer_source="fallback_rule_based",
    )


def generate_advisor_answer(
    *,
    question: str,
    evidence_payload: Dict[str, Any],
    use_llm: bool,
) -> Dict[str, Any]:
    """Generate advisor-style grounded answer with fallback."""
    horizon = infer_time_horizon(question)
    structured_prior = compute_structured_recommendation_prior(question, evidence_payload)
    fallback = rule_based_advisor_fallback(question, evidence_payload)
    if not use_llm:
        return fallback

    prompt_payload = {
        "question": question,
        "time_horizon_hint": horizon,
        "structured_recommendation_prior": structured_prior,
        "evidence_payload": evidence_payload,
        "policy_notes": {
            "respect_prior": (
                "Your recommendation and confidence MUST match structured_recommendation_prior unless filing snippets "
                "contain clear material financial stress (liquidity, going concern, covenant/default, severe losses) "
                "that contradicts it, or anomaly/fraud risk is medium/high."
            ),
            "generic_filings": (
                "Treat ordinary 10-K risk-factor language (competition, regulation, macroeconomy, climate-related "
                "disclosures, FX, generic cybersecurity) as normal large-public-company context — NOT automatic bear case."
            ),
            "bear_case": (
                "Bear case should emphasize fundamentals weaknesses, elevated anomaly/fraud risk, or material filing "
                "stress — not boilerplate risk headings alone."
            ),
        },
        "required_output_json_schema": {
            "answer": "string",
            "recommendation": "favorable|cautious|avoid_for_now|insufficient_evidence",
            "confidence": "low|medium|high",
            "time_horizon": "short_term|long_term|general|unclear",
            "bull_case": ["string"],
            "bear_case": ["string"],
            "fraud_caution": "string",
            "evidence_used": ["filings|fundamentals|fraud|market_context"],
            "missing_evidence": ["string"],
            "suggested_next_step": "string",
        },
    }
    system_prompt = (
        "You are a grounded investment analysis assistant. "
        "Use only provided evidence_payload; structured_recommendation_prior is computed from the same evidence — "
        "treat it as the default stance unless strongly contradicted by material evidence in the payload. "
        "Never guarantee returns. Never invent facts. Never output price targets, upside %, or near-term return forecasts. "
        "Distinguish ordinary public-company risk disclosures from materially negative company-specific evidence. "
        "Produce balanced investor-style reasoning: clear bull_case and bear_case lists. "
        "Avoid overly defensive language when structured_recommendation_prior is favorable and anomaly risk is low. "
        "For short-term / timing questions, state that near-term direction cannot be inferred; stay aligned with the prior. "
        "Return JSON only."
    )
    try:
        raw = call_llm_text(json.dumps(prompt_payload), system_prompt=system_prompt, temperature=0.0)
        parsed = _json_from_text(raw)
        parsed["verdict"] = parsed.get("recommendation") or parsed.get("verdict")
        if "evidence_sources" not in parsed:
            parsed["evidence_sources"] = parsed.get("evidence_used") or []
        if "next_step" not in parsed:
            parsed["next_step"] = parsed.get("suggested_next_step")
        if "confidence" not in parsed:
            parsed["confidence"] = structured_prior.get("confidence") or _confidence_from_modules(
                evidence_payload.get("module_availability") or {}
            )
        normalized = _normalize_advisor_output(
            parsed,
            default_horizon=horizon,
            answer_source="llm_advisor_grounded",
        )
        final_rec = _guardrail_llm_recommendation(
            normalized["recommendation"],
            structured_prior,
            evidence_payload,
        )
        normalized["recommendation"] = final_rec
        if final_rec == structured_prior.get("recommendation"):
            pc = structured_prior.get("confidence")
            if str(pc).strip().lower() in CONFIDENCE_LEVELS:
                normalized["confidence"] = str(pc).strip().lower()
        if not normalized["answer"] or (
            normalized["recommendation"] == "insufficient_evidence" and not normalized["bull_case"]
        ):
            return fallback
        return normalized
    except Exception:
        return fallback
