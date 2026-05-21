"""
Phase 2: Interpretable rule-based investment scoring engine.

Inputs:
  - data/processed/fundamentals/fundamentals_scoring_ready.csv

Outputs:
  - data/processed/fundamentals/investment_scores.csv
  - data/processed/fundamentals/investment_score_summary.txt
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Paths / IO
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ScorePaths:
    input_scoring_ready: Path
    output_scores: Path
    output_summary: Path


def get_score_paths(project_root: Path) -> ScorePaths:
    base = project_root / "data" / "processed" / "fundamentals"
    return ScorePaths(
        input_scoring_ready=base / "fundamentals_scoring_ready.csv",
        output_scores=base / "investment_scores.csv",
        output_summary=base / "investment_score_summary.txt",
    )


def load_scoring_ready(path: Path) -> pd.DataFrame:
    """Load fundamentals_scoring_ready.csv (empty DF if missing)."""
    if not path.exists():
        print(f"File not found: {path}")
        logger.error("Missing scoring-ready input: %s", path)
        return pd.DataFrame()
    return pd.read_csv(path)


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# -----------------------------------------------------------------------------
# Scoring transforms (interpretable 0-100)
# -----------------------------------------------------------------------------


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def linear_map_0_100(x: pd.Series, x_min: float, x_max: float) -> pd.Series:
    """Map x from [x_min, x_max] to [0, 100], clipping outside the range."""
    v = _to_num(x)
    if x_max == x_min:
        return pd.Series(np.nan, index=v.index)
    z = (v - x_min) / (x_max - x_min)
    return (z.clip(0.0, 1.0) * 100.0).astype("float64")


def reverse_map_0_100(x: pd.Series, x_min_good: float, x_max_bad: float) -> pd.Series:
    """
    Lower is better. x<=x_min_good -> 100, x>=x_max_bad -> 0, linear in between.
    """
    v = _to_num(x)
    if x_max_bad == x_min_good:
        return pd.Series(np.nan, index=v.index)
    z = 1.0 - ((v - x_min_good) / (x_max_bad - x_min_good))
    return (z.clip(0.0, 1.0) * 100.0).astype("float64")


def binary_boost_score(flag: pd.Series, off: float = 30.0, on: float = 70.0) -> pd.Series:
    """Map 0/1 style helper flags to a mild 0-100 contribution."""
    f = _to_num(flag)
    return np.where(f >= 1.0, on, off).astype("float64")


def current_ratio_score(x: pd.Series) -> pd.Series:
    """Interpretation: higher is better up to ~3, capped above."""
    return linear_map_0_100(x, 0.0, 3.0)


def debt_to_assets_score(x: pd.Series) -> pd.Series:
    """Interpretation: lower is better; treat >1.5 as very weak."""
    return reverse_map_0_100(x, 0.0, 1.5)


def debt_to_equity_score(x: pd.Series) -> pd.Series:
    """
    Interpretation: lower positive leverage is better.
    Negative (often indicates negative equity) is penalized strongly.
    """
    v = _to_num(x)
    base = reverse_map_0_100(v, 0.0, 3.0)
    return base.mask(v < 0.0, 0.0)


def cash_to_assets_score(x: pd.Series) -> pd.Series:
    """Interpretation: modestly higher is better up to ~0.5."""
    return linear_map_0_100(x, 0.0, 0.5)


def operating_cf_to_income_score(x: pd.Series) -> pd.Series:
    """
    Interpretation: cash flow covering earnings is good.
    Map [-1, 2] to [0, 100], cap beyond.
    """
    return linear_map_0_100(x, -1.0, 2.0)


def operating_cf_to_liabilities_score(x: pd.Series) -> pd.Series:
    """Interpretation: higher is better; map [-0.5, 0.5] to [0, 100]."""
    return linear_map_0_100(x, -0.5, 0.5)


def growth_bounded_score(x: pd.Series) -> pd.Series:
    """
    Bounded rule: 0%..20% growth is best; moderate declines hurt; extreme positives are capped.

    Piecewise (x is growth rate, e.g. 0.10 = +10%):
    - x <= -0.5 : 0
    - -0.5..0  : 0..60
    - 0..0.2   : 60..100
    - 0.2..1.0 : 100..70 (cap domination)
    - >=1.0    : 70
    """
    v = _to_num(x)
    out = pd.Series(np.nan, index=v.index, dtype="float64")

    out = out.mask(v <= -0.5, 0.0)

    m = (v > -0.5) & (v < 0.0)
    out.loc[m] = ((v.loc[m] + 0.5) / 0.5) * 60.0

    m = (v >= 0.0) & (v <= 0.2)
    out.loc[m] = 60.0 + (v.loc[m] / 0.2) * 40.0

    m = (v > 0.2) & (v < 1.0)
    out.loc[m] = 100.0 - ((v.loc[m] - 0.2) / 0.8) * 30.0

    out = out.mask(v >= 1.0, 70.0)

    return out.astype("float64")


# -----------------------------------------------------------------------------
# Sub-score computation
# -----------------------------------------------------------------------------


def mean_of_available(score_parts: dict[str, pd.Series]) -> tuple[pd.Series, pd.Series]:
    """
    Equal-weight average over available (non-null) inputs.

    Returns:
      (mean_score_0_100, input_count_available)
    """
    keys = list(score_parts.keys())
    if not keys:
        idx = next(iter(score_parts.values())).index if score_parts else None
        return pd.Series(np.nan, index=idx), pd.Series(0, index=idx, dtype=np.int64)

    mat = pd.concat(score_parts.values(), axis=1)
    mat.columns = keys
    cnt = mat.notna().sum(axis=1).astype(np.int64)
    mean = mat.mean(axis=1, skipna=True)
    return mean, cnt


def require_min_inputs(score: pd.Series, count: pd.Series, min_inputs: int = 2) -> pd.Series:
    """Set score to NaN if fewer than min_inputs were available."""
    return score.mask(count < min_inputs, np.nan)


def profitability_score(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    parts: dict[str, pd.Series] = {}
    if "net_margin_score_input" in df.columns:
        parts["net_margin"] = linear_map_0_100(df["net_margin_score_input"], -1.0, 1.0)
    if "operating_margin_score_input" in df.columns:
        parts["operating_margin"] = linear_map_0_100(df["operating_margin_score_input"], -1.0, 1.0)
    if "positive_net_income" in df.columns:
        parts["positive_net_income"] = pd.Series(binary_boost_score(df["positive_net_income"]), index=df.index)

    score, cnt = mean_of_available(parts)
    return require_min_inputs(score, cnt, 2), cnt


def leverage_score(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    parts: dict[str, pd.Series] = {}
    if "current_ratio_score_input" in df.columns:
        parts["current_ratio"] = current_ratio_score(df["current_ratio_score_input"])
    if "debt_to_assets_score_input" in df.columns:
        parts["debt_to_assets"] = debt_to_assets_score(df["debt_to_assets_score_input"])
    if "debt_to_equity_score_input" in df.columns:
        parts["debt_to_equity"] = debt_to_equity_score(df["debt_to_equity_score_input"])
    if "positive_equity" in df.columns:
        parts["positive_equity"] = pd.Series(binary_boost_score(df["positive_equity"]), index=df.index)

    score, cnt = mean_of_available(parts)
    return require_min_inputs(score, cnt, 2), cnt


def cashflow_score(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    parts: dict[str, pd.Series] = {}
    if "cash_to_assets_score_input" in df.columns:
        parts["cash_to_assets"] = cash_to_assets_score(df["cash_to_assets_score_input"])
    if "operating_cf_to_income_score_input" in df.columns:
        parts["operating_cf_to_income"] = operating_cf_to_income_score(df["operating_cf_to_income_score_input"])
    if "operating_cf_to_liabilities_score_input" in df.columns:
        parts["operating_cf_to_liabilities"] = operating_cf_to_liabilities_score(
            df["operating_cf_to_liabilities_score_input"]
        )
    if "positive_operating_cash_flow" in df.columns:
        parts["positive_operating_cash_flow"] = pd.Series(
            binary_boost_score(df["positive_operating_cash_flow"]), index=df.index
        )

    score, cnt = mean_of_available(parts)
    return require_min_inputs(score, cnt, 2), cnt


def growth_score(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    parts: dict[str, pd.Series] = {}
    for col, name in [
        ("revenue_growth_score_input", "revenue_growth"),
        ("net_income_growth_score_input", "net_income_growth"),
        ("operating_income_growth_score_input", "operating_income_growth"),
        ("assets_growth_score_input", "assets_growth"),
    ]:
        if col in df.columns:
            parts[name] = growth_bounded_score(df[col])

    score, cnt = mean_of_available(parts)
    return require_min_inputs(score, cnt, 2), cnt


# -----------------------------------------------------------------------------
# Overall score, confidence, labels, explanations
# -----------------------------------------------------------------------------


SUBSCORE_LABELS: dict[str, str] = {
    "profitability_score": "Profitability",
    "leverage_score": "Balance Sheet",
    "cashflow_score": "Cash Flow Quality",
    "growth_score": "Growth",
}

SUBSCORE_WEIGHTS: dict[str, float] = {
    "profitability_score": 0.30,
    "leverage_score": 0.25,
    "cashflow_score": 0.25,
    "growth_score": 0.20,
}

RECOMMENDATION_THRESHOLDS: tuple[tuple[float, Optional[float], str], ...] = (
    (float("-inf"), 45.0, "Weak"),
    (45.0, 60.0, "Moderate"),
    (60.0, 75.0, "Good"),
    (75.0, None, "Strong"),
)


def weighted_average_subscores(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Weighted average over available sub-scores with renormalization.
    Requires at least 2 available sub-scores else NaN.
    """
    subs = []
    w = []
    for k, wk in SUBSCORE_WEIGHTS.items():
        if k in df.columns:
            subs.append(_to_num(df[k]))
            w.append(wk)
        else:
            subs.append(pd.Series(np.nan, index=df.index))
            w.append(wk)

    mat = pd.concat(subs, axis=1)
    mat.columns = list(SUBSCORE_WEIGHTS.keys())

    avail = mat.notna()
    count = avail.sum(axis=1).astype(np.int64)

    w_arr = np.array(list(SUBSCORE_WEIGHTS.values()), dtype="float64")
    w_df = pd.DataFrame(np.tile(w_arr, (len(df), 1)), index=df.index, columns=mat.columns)
    w_df = w_df.where(avail, 0.0)
    denom = w_df.sum(axis=1)

    num = (mat.fillna(0.0) * w_df).sum(axis=1)
    overall = num / denom
    overall = overall.mask(count < 2, np.nan)

    return overall.astype("float64"), count


def scoring_confidence_label(row_quality_label: pd.Series, subscore_count: pd.Series) -> pd.Series:
    out = pd.Series(np.where(subscore_count >= 3, "medium", "low"), index=subscore_count.index, dtype="object")
    out = out.mask((subscore_count == 4) & (row_quality_label == "high"), "high")
    return out


def recommendation_label(overall: pd.Series) -> pd.Series:
    v = _to_num(overall)
    out = pd.Series(pd.NA, index=v.index, dtype="object")
    out = out.mask(v < 45.0, "Weak")
    out = out.mask((v >= 45.0) & (v < 60.0), "Moderate")
    out = out.mask((v >= 60.0) & (v < 75.0), "Good")
    out = out.mask(v >= 75.0, "Strong")
    out = out.mask(v.isna(), pd.NA)
    return out


def investment_scoring_config_summary() -> Dict[str, Any]:
    """
    Expose stable scoring config for reproducibility/export scripts.
    """
    return {
        "major_scoring_dimensions": list(SUBSCORE_LABELS.values()),
        "dimension_keys": list(SUBSCORE_LABELS.keys()),
        "overall_score_scale": "0-100",
        "recommendation_thresholds": [
            {
                "min_inclusive": (None if lo == float("-inf") else lo),
                "max_exclusive": hi,
                "label": label,
            }
            for lo, hi, label in RECOMMENDATION_THRESHOLDS
        ],
        "subscore_weights": dict(SUBSCORE_WEIGHTS),
        "combination_method": (
            "weighted-score based with renormalization over available dimensions; "
            "recommendation/confidence labels are rule-based thresholds on top."
        ),
        "missing_value_strategy": (
            "each subscore averages available inputs; overall score requires >=2 available "
            "subscores; missing inputs are ignored via weight renormalization."
        ),
        "confidence_logic": (
            "high when 4 subscores available and row_quality_label=high; "
            "medium when >=3 available; otherwise low."
        ),
    }


def top_strengths_and_risks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pick top 2 strengths and top 2 risks from available sub-scores.

    The two sets are kept disjoint whenever possible so the same label is not
    shown as both a strength and a risk for the same row.
    """
    cols = list(SUBSCORE_LABELS.keys())
    mat = df[cols].copy()
    mat = mat.apply(pd.to_numeric, errors="coerce")

    def pick_row(row: pd.Series) -> tuple[list[Any], list[Any]]:
        s = row.dropna()
        if s.empty:
            return [pd.NA, pd.NA], [pd.NA, pd.NA]

        desc = list(s.sort_values(ascending=False).index)
        asc = list(s.sort_values(ascending=True).index)

        strengths: list[Any] = []
        for col in desc:
            strengths.append(col)
            if len(strengths) >= 2:
                break

        risks: list[Any] = []
        for col in asc:
            if col not in strengths:
                risks.append(col)
            if len(risks) >= 2:
                break

        # If we have too few unique dimensions (e.g. only one non-null score),
        # allow overlap as a last resort to keep output stable.
        if len(risks) < 2:
            for col in asc:
                if col not in risks:
                    risks.append(col)
                if len(risks) >= 2:
                    break

        while len(strengths) < 2:
            strengths.append(pd.NA)
        while len(risks) < 2:
            risks.append(pd.NA)

        strength_labels = [SUBSCORE_LABELS.get(x, x) if x is not pd.NA else pd.NA for x in strengths]
        risk_labels = [SUBSCORE_LABELS.get(x, x) if x is not pd.NA else pd.NA for x in risks]
        return strength_labels, risk_labels

    strengths_data: list[list[Any]] = []
    risks_data: list[list[Any]] = []
    for _, row in mat.iterrows():
        s_labels, r_labels = pick_row(row)
        strengths_data.append(s_labels)
        risks_data.append(r_labels)

    out = pd.DataFrame(index=df.index)
    out["top_strength_1"] = [x[0] for x in strengths_data]
    out["top_strength_2"] = [x[1] for x in strengths_data]
    out["top_risk_1"] = [x[0] for x in risks_data]
    out["top_risk_2"] = [x[1] for x in risks_data]
    return out


# -----------------------------------------------------------------------------
# Public engine
# -----------------------------------------------------------------------------


class InvestmentScoringModel:
    """
    Interpretable rule-based scoring engine for Phase 2.
    Operates on scoring-ready per-company per-year rows.
    """

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute sub-scores, overall score, confidence, recommendation, and explanation helpers.
        Keeps existing columns and appends new scoring columns.
        """
        out = df.copy()

        # Subscores (0-100)
        out["profitability_score"], out["profitability_input_count"] = profitability_score(out)
        out["leverage_score"], out["leverage_input_count"] = leverage_score(out)
        out["cashflow_score"], out["cashflow_input_count"] = cashflow_score(out)
        out["growth_score"], out["growth_input_count"] = growth_score(out)

        out["overall_investment_score"], out["subscore_count_available"] = weighted_average_subscores(out)
        out["scoring_confidence"] = scoring_confidence_label(
            out.get("row_quality_label", pd.Series("low", index=out.index)),
            out["subscore_count_available"],
        )
        out["recommendation_label"] = recommendation_label(out["overall_investment_score"])

        expl = top_strengths_and_risks(out)
        out = pd.concat([out, expl], axis=1)

        return out


def build_investment_score_summary(scored: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("INVESTMENT SCORE SUMMARY (Phase 2)")
    lines.append("=" * 72)

    lines.append("\n--- Output shape ---")
    lines.append(f"  rows: {scored.shape[0]}, cols: {scored.shape[1]}")

    lines.append("\n--- Number of rows scored ---")
    lines.append(f"  {len(scored)}")

    score_cols = ["profitability_score", "leverage_score", "cashflow_score", "growth_score", "overall_investment_score"]
    lines.append("\n--- Missingness (fraction) ---")
    for c in score_cols:
        if c not in scored.columns:
            lines.append(f"  {c}: (missing)")
            continue
        lines.append(f"  {c}: {float(scored[c].isna().mean()):.4f}")

    lines.append("\n--- Descriptive stats ---")
    present = [c for c in score_cols if c in scored.columns]
    if present:
        lines.append(scored[present].describe().to_string())
    else:
        lines.append("  (none)")

    lines.append("\n--- recommendation_label distribution ---")
    if "recommendation_label" in scored.columns:
        vc = scored["recommendation_label"].value_counts(dropna=False)
        for k, v in vc.items():
            label = "<NA>" if pd.isna(k) else str(k)
            lines.append(f"  {label}: {int(v)}")

    lines.append("\n--- scoring_confidence distribution ---")
    if "scoring_confidence" in scored.columns:
        vc = scored["scoring_confidence"].value_counts(dropna=False)
        for k, v in vc.items():
            label = "<NA>" if pd.isna(k) else str(k)
            lines.append(f"  {label}: {int(v)}")

    cols = [
        "company_id",
        "name_latest",
        "year",
        "profitability_score",
        "leverage_score",
        "cashflow_score",
        "growth_score",
        "overall_investment_score",
        "recommendation_label",
        "scoring_confidence",
        "top_strength_1",
        "top_risk_1",
    ]
    keep = [c for c in cols if c in scored.columns]
    lines.append("\n--- Sample rows ---")
    lines.append(scored[keep].head(15).to_string(index=False))

    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


def run_batch_scoring() -> None:
    """Run scoring over fundamentals_scoring_ready.csv and write outputs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    project_root = Path(__file__).resolve().parent.parent.parent
    paths = get_score_paths(project_root)

    print("=== Phase 2: Rule-based investment scoring ===")
    logger.info("Loading %s", paths.input_scoring_ready)
    df = load_scoring_ready(paths.input_scoring_ready)
    if df.empty:
        print("No input rows. Exiting.")
        return

    if "scoreable" in df.columns:
        df = df[df["scoreable"].astype(float) == 1.0].copy()
    else:
        logger.warning("Column scoreable missing; scoring all rows.")

    model = InvestmentScoringModel()
    scored = model.score_frame(df)

    paths.output_scores.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(paths.output_scores, index=False)
    logger.info("Wrote %s", paths.output_scores)
    print(f"Saved scores CSV to {paths.output_scores}")

    summary = build_investment_score_summary(scored)
    save_text(summary, paths.output_summary)
    logger.info("Wrote %s", paths.output_summary)
    print(f"Saved summary to {paths.output_summary}")

    print(f"\nRows scored: {len(scored)}")
    print("Done.")


# -----------------------------------------------------------------------------
# Reusable lookup helpers for app / CLI
# -----------------------------------------------------------------------------


def load_investment_scores(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the precomputed investment_scores.csv into a DataFrame.

    Args:
        path: Optional explicit path. If omitted, inferred from project root.
    """
    if path is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        scores_path = get_score_paths(project_root).output_scores
    else:
        scores_path = path

    if not scores_path.exists():
        logger.error("Scores file not found: %s", scores_path)
        return pd.DataFrame()

    return pd.read_csv(scores_path)


def _normalize_company_search_text(text: str) -> str:
    """
    Lowercase, replace punctuation with spaces, collapse repeated whitespace.

    Used for a final, forgiving name match (step 4). Deterministic and ASCII/Unicode
    friendly via \\w (letters, digits, underscore).
    """
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _compact_alnum_lower(text: str) -> str:
    """Letters and digits only, lowercase — joins tokens so \"A.B.\" and \"ab\" align."""
    return re.sub(r"[^a-z0-9]+", "", str(text).lower(), flags=re.UNICODE)


def _candidate_table(subset: pd.DataFrame) -> pd.DataFrame:
    """Distinct (company_id, name_latest), sorted for stable UI / CLI output."""
    if subset.empty or "company_id" not in subset.columns or "name_latest" not in subset.columns:
        return pd.DataFrame(columns=["company_id", "name_latest"])
    out = subset[["company_id", "name_latest"]].drop_duplicates()
    return out.sort_values(["company_id", "name_latest"], kind="mergesort").reset_index(drop=True)


def _resolve_name_hits(df: pd.DataFrame, subset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    If subset refers to exactly one company_id, return all scored rows for that id.
    Otherwise return subset rows and a small candidate table (multiple matches).
    """
    candidates = _candidate_table(subset)
    if candidates.empty:
        return df.iloc[0:0].copy(), candidates
    if candidates["company_id"].nunique() == 1:
        cid = int(candidates["company_id"].iloc[0])
        matched = df[df["company_id"] == cid].copy()
        return matched.sort_values("year", kind="mergesort"), candidates
    return subset.sort_values("year", kind="mergesort"), candidates


def _match_company_rows(df: pd.DataFrame, company_query: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match rows by company_id or company name using a fixed four-step order:

    1. company_id — exact match (query is all digits, e.g. \"1750\").
    2. name_latest — exact match, case-insensitive.
    3. name_latest — substring match on the raw name, case-insensitive (literal string,
       not a regex, so dots and parentheses in the query are safe).
    4. name_latest — substring match on (a) normalized text (punctuation → spaces,
       whitespace collapsed) and/or (b) a compact alphanumeric form (e.g. \"A.B. Corp\"
       vs query \"ab cor\"). Step 4 runs only if step 3 finds no rows.

    Earlier steps win: step 4 runs only if step 3 finds no rows.

    Returns:
        (matched_rows, candidate_companies)
        - matched_rows: resolved company history, or ambiguous rows from the hit step
        - candidate_companies: distinct (company_id, name_latest) for disambiguation
    """
    if df.empty:
        return df, df

    q = str(company_query).strip()
    if not q:
        return df.iloc[0:0], df.iloc[0:0]

    # --- Step 1: company_id (exact) ---
    if q.isdigit():
        cid = int(q)
        matched = df[df["company_id"] == cid].copy()
        candidates = _candidate_table(matched)
        return matched.sort_values("year", kind="mergesort"), candidates

    names = df.get("name_latest")
    if names is None:
        return df.iloc[0:0], pd.DataFrame(columns=["company_id", "name_latest"])

    lower = names.astype(str).str.lower()
    q_low = q.lower()

    # --- Step 2: exact name (case-insensitive) ---
    exact_mask = lower == q_low
    if exact_mask.any():
        return _resolve_name_hits(df, df[exact_mask].copy())

    # --- Step 3: partial name on raw lowercased name (literal substring) ---
    partial_mask = lower.str.contains(q_low, regex=False, na=False)
    if partial_mask.any():
        return _resolve_name_hits(df, df[partial_mask].copy())

    # --- Step 4: partial match on normalized + compact alphanumeric name ---
    q_norm = _normalize_company_search_text(q)
    q_compact = _compact_alnum_lower(q)
    name_norm = names.astype(str).map(_normalize_company_search_text)
    name_compact = names.astype(str).map(_compact_alnum_lower)

    norm_mask = (
        name_norm.str.contains(q_norm, regex=False, na=False) if q_norm else pd.Series(False, index=df.index)
    )
    # Avoid single-character compact matches (too many false positives).
    compact_mask = (
        name_compact.str.contains(q_compact, regex=False, na=False)
        if len(q_compact) >= 2
        else pd.Series(False, index=df.index)
    )
    combined = norm_mask | compact_mask
    if combined.any():
        return _resolve_name_hits(df, df[combined].copy())

    return df.iloc[0:0].copy(), _candidate_table(df.iloc[0:0])


def get_company_score_history(
    company_query: str,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return all scored years for a company, plus any candidate matches if ambiguous.

    Matching order: company_id, exact name, partial name, then normalized partial name
    (see _match_company_rows).

    Args:
        company_query: Numeric company_id or company name / search string.
        df: Optional pre-loaded scores DataFrame.

    Returns:
        (history_df, candidates_df)
        - history_df: rows for the resolved company_id, sorted by year.
        - candidates_df: distinct (company_id, name_latest) for ambiguous matches.
    """
    if df is None:
        df = load_investment_scores()
    if df.empty:
        return df, df

    matched, candidates = _match_company_rows(df, company_query)

    cols = [
        "company_id",
        "name_latest",
        "year",
        "profitability_score",
        "leverage_score",
        "cashflow_score",
        "growth_score",
        "overall_investment_score",
        "recommendation_label",
        "scoring_confidence",
        "top_strength_1",
        "top_strength_2",
        "top_risk_1",
        "top_risk_2",
    ]
    keep_cols = [c for c in cols if c in matched.columns]
    history = matched[keep_cols].sort_values("year") if not matched.empty else matched
    return history, candidates


def get_latest_company_score(
    company_query: str,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.Series], pd.DataFrame]:
    """
    Return the most recent scored row for a company, or candidates if ambiguous.

    Args:
        company_query: Numeric company_id or company name / search string.
        df: Optional pre-loaded scores DataFrame.

    Returns:
        (row_or_none, candidates_df)
        - row_or_none: latest scored row (Series) if company resolved; otherwise None.
        - candidates_df: distinct candidate companies when ambiguous or not found.
    """
    history, candidates = get_company_score_history(company_query, df=df)
    if history.empty:
        return None, candidates

    # If ambiguous (more than one company_id), don't guess.
    if history["company_id"].nunique() > 1:
        return None, candidates

    latest = history.sort_values("year").iloc[-1]
    return latest, candidates.iloc[0:0]


def format_company_score_summary(row: pd.Series) -> Dict[str, Any]:
    """
    Turn a scored row into a UI-friendly dictionary.

    Expects columns such as:
      company_id, name_latest, year,
      profitability_score, leverage_score, cashflow_score, growth_score,
      overall_investment_score, recommendation_label, scoring_confidence,
      top_strength_1, top_strength_2, top_risk_1, top_risk_2
    """
    if row is None or row.empty:
        return {}

    def _get(col: str, default: Any = None) -> Any:
        return row[col] if col in row and pd.notna(row[col]) else default

    strengths = [s for s in (_get("top_strength_1"), _get("top_strength_2")) if s]
    risks = [r for r in (_get("top_risk_1"), _get("top_risk_2")) if r]

    return {
        "company_name": _get("name_latest"),
        "company_id": int(_get("company_id")) if pd.notna(_get("company_id")) else None,
        "year": int(_get("year")) if pd.notna(_get("year")) else None,
        "overall_score": float(_get("overall_investment_score")) if pd.notna(_get("overall_investment_score")) else None,
        "recommendation": _get("recommendation_label"),
        "confidence": _get("scoring_confidence"),
        "profitability_score": float(_get("profitability_score")) if pd.notna(_get("profitability_score")) else None,
        "leverage_score": float(_get("leverage_score")) if pd.notna(_get("leverage_score")) else None,
        "cashflow_score": float(_get("cashflow_score")) if pd.notna(_get("cashflow_score")) else None,
        "growth_score": float(_get("growth_score")) if pd.notna(_get("growth_score")) else None,
        "top_strengths": strengths,
        "top_risks": risks,
    }


@dataclass(frozen=True)
class CompanyScoreSummary:
    """Reusable company-level score package for app rendering and downstream integrations."""

    company_id: Optional[int]
    ticker: Optional[str]
    company_name: str
    latest_year: Optional[int]
    overall_investment_score: Optional[float]
    recommendation_label: str
    scoring_confidence: str
    profitability_score: Optional[float]
    leverage_score: Optional[float]
    cashflow_score: Optional[float]
    growth_score: Optional[float]
    top_strength_1: str
    top_strength_2: str
    top_risk_1: str
    top_risk_2: str
    row_quality_label: str
    explanation_text: str
    interpretation_summary: str
    score_history: List[Dict[str, Any]]

    @property
    def history_year_count(self) -> int:
        return len(self.score_history)


def _to_optional_float(value: Any) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_optional_int(value: Any) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _pick_ticker_from_history(history_df: pd.DataFrame) -> Optional[str]:
    if history_df.empty:
        return None
    for col in ("ticker", "symbol"):
        if col in history_df.columns:
            s = history_df[col].dropna()
            if not s.empty:
                return str(s.iloc[-1]).strip().upper()
    return None


def _history_records_for_summary(history_df: pd.DataFrame) -> List[Dict[str, Any]]:
    cols_order = [
        "year",
        "overall_investment_score",
        "profitability_score",
        "leverage_score",
        "cashflow_score",
        "growth_score",
        "recommendation_label",
        "scoring_confidence",
    ]
    cols = [c for c in cols_order if c in history_df.columns]
    if "year" not in cols:
        return []
    out: List[Dict[str, Any]] = []
    for rec in history_df[cols].sort_values("year", kind="mergesort").to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean[k] = None
            elif k == "year":
                clean[k] = _to_optional_int(v)
            elif isinstance(v, (np.floating, float, np.integer, int)):
                clean[k] = float(v) if "score" in k else v
            else:
                clean[k] = v
        out.append(clean)
    return out


def _interpretation_one_liner(
    strengths: List[str],
    risks: List[str],
    confidence: str,
) -> str:
    strengths_clean = [s for s in strengths if s and s not in risks]
    risk_clean = [r for r in risks if r and r not in strengths_clean]

    strength_text = strengths_clean[0] if strengths_clean else (strengths[0] if strengths else "mixed fundamentals")
    risk_text = risk_clean[0] if risk_clean else (risks[0] if risks else "execution consistency")
    base = f"Strongest area: {strength_text}. Biggest watch item: {risk_text}."
    conf = confidence.strip().lower()
    if conf == "low":
        return base + " Confidence is low due to limited input coverage."
    if conf == "medium":
        return base + " Confidence is medium with partial input coverage."
    return base


def _derive_strengths_risks_from_latest(latest_row: pd.Series) -> tuple[List[str], List[str]]:
    """Compute strengths/risks directly from sub-score values to keep labels consistent."""
    vals: list[tuple[str, float]] = []
    for col, label in SUBSCORE_LABELS.items():
        v = latest_row.get(col)
        if pd.notna(v):
            try:
                vals.append((label, float(v)))
            except (TypeError, ValueError):
                continue

    if not vals:
        return [], []

    desc = [name for name, _ in sorted(vals, key=lambda x: x[1], reverse=True)]
    asc = [name for name, _ in sorted(vals, key=lambda x: x[1])]

    strengths: List[str] = []
    for n in desc:
        if n not in strengths:
            strengths.append(n)
        if len(strengths) >= 2:
            break

    risks: List[str] = []
    for n in asc:
        if n not in strengths:
            risks.append(n)
        if len(risks) >= 2:
            break
    if len(risks) < 2:
        for n in asc:
            if n not in risks:
                risks.append(n)
            if len(risks) >= 2:
                break

    return strengths[:2], risks[:2]


def build_company_score_summary(
    company_query: str,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[CompanyScoreSummary], pd.DataFrame]:
    """
    Resolve a company, then return a full UI-ready summary object.

    Returns:
      (summary_or_none, candidates_df)
      - summary_or_none is None when company is not found or ambiguous
      - candidates_df contains candidate matches for disambiguation
    """
    if df is None:
        df = load_investment_scores()
    if df.empty:
        return None, pd.DataFrame(columns=["company_id", "name_latest"])

    latest, candidates = get_latest_company_score(company_query, df=df)
    if latest is None:
        return None, candidates

    cid = _to_optional_int(latest.get("company_id"))
    history_df, _ = get_company_score_history(str(cid), df=df) if cid is not None else (pd.DataFrame(), pd.DataFrame())
    strengths, risks = _derive_strengths_risks_from_latest(latest)
    top_strength_1 = strengths[0] if len(strengths) > 0 else ""
    top_strength_2 = strengths[1] if len(strengths) > 1 else ""
    top_risk_1 = risks[0] if len(risks) > 0 else ""
    top_risk_2 = risks[1] if len(risks) > 1 else ""
    explanation = generate_company_explanation(latest, history_df, strengths=strengths, risks=risks)
    confidence = str(latest.get("scoring_confidence") or "unknown")

    summary = CompanyScoreSummary(
        company_id=cid,
        ticker=_pick_ticker_from_history(history_df),
        company_name=str(latest.get("name_latest") or "Unknown company"),
        latest_year=_to_optional_int(latest.get("year")),
        overall_investment_score=_to_optional_float(latest.get("overall_investment_score")),
        recommendation_label=str(latest.get("recommendation_label") or "Unrated"),
        scoring_confidence=confidence,
        profitability_score=_to_optional_float(latest.get("profitability_score")),
        leverage_score=_to_optional_float(latest.get("leverage_score")),
        cashflow_score=_to_optional_float(latest.get("cashflow_score")),
        growth_score=_to_optional_float(latest.get("growth_score")),
        top_strength_1=top_strength_1,
        top_strength_2=top_strength_2,
        top_risk_1=top_risk_1,
        top_risk_2=top_risk_2,
        row_quality_label=str(latest.get("row_quality_label") or "unknown"),
        explanation_text=explanation,
        interpretation_summary=_interpretation_one_liner(strengths, risks, confidence),
        score_history=_history_records_for_summary(history_df),
    )
    return summary, candidates.iloc[0:0]


def generate_company_explanation(
    latest_row: pd.Series,
    history_df: Optional[pd.DataFrame] = None,
    strengths: Optional[List[str]] = None,
    risks: Optional[List[str]] = None,
) -> str:
    """Deterministic natural-language explanation for one company's latest scoring row."""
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

    if strengths is None:
        strengths = [latest_row.get("top_strength_1"), latest_row.get("top_strength_2")]
        strengths = [str(s) for s in strengths if pd.notna(s) and str(s).strip()]
    if risks is None:
        risks = [latest_row.get("top_risk_1"), latest_row.get("top_risk_2")]
        risks = [str(r) for r in risks if pd.notna(r) and str(r).strip()]

    # Keep phrasing consistent: avoid describing the same label as both strength and risk.
    strengths_clean = [s for s in strengths if s and s not in risks]
    risks_clean = [r for r in risks if r and r not in strengths_clean]
    strengths = strengths_clean if strengths_clean else strengths
    risks = risks_clean if risks_clean else risks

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
        s2 = f"Key strengths: {', '.join(strengths)}."
    elif high_area is not None:
        s2 = f"{high_area} stands out as a relative strength in the current scoring profile."
    else:
        s2 = "The current profile shows mixed strengths across the available sub-scores."

    if risks:
        s3 = f"Main watch areas: {', '.join(risks)}."
    elif low_area is not None:
        s3 = f"{low_area} appears to be the main limiting factor for the overall score."
    else:
        s3 = "No clear single risk driver is identified from the available fields."

    if score_spread is not None and score_spread >= 18 and high_area and low_area:
        s3 += f" {low_area} is meaningfully below {high_area}, making it the main drag."
        s2 += f" {high_area} stands out relative to the rest of the profile."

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


def _cli_demo() -> None:
    """
    Simple CLI test harness.

    Examples:
        python src/models/investment_scoring.py
        python src/models/investment_scoring.py Acme
        python src/models/investment_scoring.py 1750
    """
    import sys

    project_root = Path(__file__).resolve().parent.parent.parent
    paths = get_score_paths(project_root)
    df = load_scoring_ready(paths.input_scoring_ready)
    if df.empty or "scoreable" not in df.columns:
        print("No scoring-ready data available. Run fundamentals pipeline first.")
        return

    # Use only scoreable rows, consistent with batch scoring.
    df = df[df["scoreable"].astype(float) == 1.0].copy()

    scores_df = pd.read_csv(paths.output_scores) if paths.output_scores.exists() else None
    if scores_df is None or scores_df.empty:
        print("Scores CSV not found; running batch scoring first...")
        run_batch_scoring()
        scores_df = pd.read_csv(paths.output_scores)

    query = sys.argv[1] if len(sys.argv) > 1 else "AAR Corp"
    print(f"\nLooking up scores for query: {query!r}")
    latest, candidates = get_latest_company_score(query, df=scores_df)

    if latest is None:
        if candidates.empty:
            print("No matches found.")
        else:
            print("Ambiguous query; candidate companies:")
            print(candidates.to_string(index=False))
        return

    summary = format_company_score_summary(latest)
    print("\nLatest score summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    hist, _ = get_company_score_history(query, df=scores_df)
    if not hist.empty:
        print("\nFull score history (year, overall score, recommendation):")
        print(
            hist[["year", "overall_investment_score", "recommendation_label", "scoring_confidence"]]
            .sort_values("year")
            .to_string(index=False)
        )


if __name__ == "__main__":
    # Default behavior: CLI query demo.
    _cli_demo()
