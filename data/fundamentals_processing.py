"""
Fundamentals processing for the Investment Advisor project.

- Step 1: Profile companies.csv and indicators_by_company.csv.
- Step 2: Preprocess to a clean company-year table with canonical features.
- Step 3: Build scoring-ready derived features from clean_fundamentals.csv.
- Step 4: Clip and flag fundamentals_features for rule-based scoring input.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Step 2: Constants (easy to extend)
# -----------------------------------------------------------------------------
SELECTED_YEARS: list[str] = ["2011", "2012", "2013", "2014", "2015"]

CANONICAL_FEATURE_ALIASES: dict[str, list[str]] = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities", "LiabilitiesAndStockholdersEquity"],
    "equity": ["StockholdersEquity"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "Cash"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "shares_outstanding": [
        "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
    ],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "eps_basic": ["EarningsPerShareBasic"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}

# Revenue: multiple indicators kept wide; canonical `revenue` is coalesced per row (priority order).
REVENUE_INDICATOR_PRIORITY: list[str] = [
    "SalesRevenueNet",
    "Revenues",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
]

# Step 3: derived columns from build_derived_features().
DERIVED_RATIO_FEATURES: tuple[str, ...] = (
    "net_margin",
    "operating_margin",
    "current_ratio",
    "debt_to_assets",
    "debt_to_equity",
    "cash_to_assets",
    "operating_cf_to_income",
    "operating_cf_to_liabilities",
    "earnings_per_share",
)
DERIVED_GROWTH_FEATURES: tuple[str, ...] = (
    "revenue_growth",
    "net_income_growth",
    "operating_income_growth",
    "assets_growth",
)
DERIVED_QUALITY_FEATURES: tuple[str, ...] = (
    "positive_net_income",
    "positive_operating_cash_flow",
    "positive_equity",
)
ALL_DERIVED_FEATURES: tuple[str, ...] = (
    DERIVED_RATIO_FEATURES + DERIVED_GROWTH_FEATURES + DERIVED_QUALITY_FEATURES
)

# Step 4: score_input columns = clipped copies of selected derived features for the scoring engine.
# Each entry: (source_column, score_input_column, (low, high)).
SCORE_INPUT_CLIP_SPECS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    ("net_margin", "net_margin_score_input", (-1.0, 1.0)),
    ("operating_margin", "operating_margin_score_input", (-1.0, 1.0)),
    ("current_ratio", "current_ratio_score_input", (0.0, 10.0)),
    ("debt_to_assets", "debt_to_assets_score_input", (0.0, 3.0)),
    ("debt_to_equity", "debt_to_equity_score_input", (-5.0, 10.0)),
    ("cash_to_assets", "cash_to_assets_score_input", (0.0, 2.0)),
    ("operating_cf_to_income", "operating_cf_to_income_score_input", (-5.0, 5.0)),
    ("operating_cf_to_liabilities", "operating_cf_to_liabilities_score_input", (-2.0, 2.0)),
    ("revenue_growth", "revenue_growth_score_input", (-1.0, 2.0)),
    ("net_income_growth", "net_income_growth_score_input", (-2.0, 3.0)),
    ("operating_income_growth", "operating_income_growth_score_input", (-2.0, 3.0)),
    ("assets_growth", "assets_growth_score_input", (-1.0, 2.0)),
)

SCORE_INPUT_COLUMN_NAMES: tuple[str, ...] = tuple(s[1] for s in SCORE_INPUT_CLIP_SPECS)

CORE_RAW_FIELDS_FOR_SCORING: tuple[str, ...] = (
    "revenue",
    "net_income",
    "operating_income",
    "assets",
    "liabilities",
    "equity",
    "current_assets",
    "current_liabilities",
    "cash",
    "operating_cash_flow",
)


def revenue_indicators_present(
    available_indicators: set,
    priority: list[str] | None = None,
) -> list[str]:
    """
    Return revenue indicator_ids that exist in the dataset, in priority order.

    `available_indicators` entries should be comparable as strings (e.g. normalized set).
    """
    if priority is None:
        priority = REVENUE_INDICATOR_PRIORITY
    avail = {str(x) for x in available_indicators}
    return [str(p) for p in priority if str(p) in avail]


def unique_indicator_ids_ordered(
    matched_map: dict[str, str],
    extra_ids: list[str],
) -> list[str]:
    """Union of indicator_ids from `matched_map` and `extra_ids`, first-seen order preserved."""
    seen: set[str] = set()
    out: list[str] = []
    for x in list(matched_map.values()) + list(extra_ids):
        s = str(x)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def build_indicator_to_output_column(
    matched_map: dict[str, str],
    revenue_ids: list[str],
) -> dict[str, str]:
    """
    Map raw indicator_id string -> wide output column name.
    Non-revenue features use canonical names; revenue sources keep their indicator_id as the column name.
    """
    m: dict[str, str] = {str(ind): can for can, ind in matched_map.items()}
    for rid in revenue_ids:
        s = str(rid)
        m[s] = s
    return m


def get_data_paths(project_root: Path) -> "DataPaths":
    """Return Path objects for companies CSV, indicators CSV, and output directory."""
    out = project_root / "data" / "processed" / "fundamentals"
    return DataPaths(
        companies=project_root / "data" / "raw" / "companies.csv",
        indicators=project_root / "data" / "raw" / "indicators_by_company.csv",
        output_dir=out,
        clean_fundamentals=out / "clean_fundamentals.csv",
        clean_fundamentals_summary=out / "clean_fundamentals_summary.txt",
        fundamentals_profile=out / "fundamentals_profile.txt",
        fundamentals_features=out / "fundamentals_features.csv",
        feature_summary=out / "feature_summary.txt",
        fundamentals_scoring_ready=out / "fundamentals_scoring_ready.csv",
        scoring_ready_summary=out / "scoring_ready_summary.txt",
    )


class DataPaths(NamedTuple):
    """Paths for fundamentals data files and processing outputs."""

    companies: Path
    indicators: Path
    output_dir: Path
    clean_fundamentals: Path
    clean_fundamentals_summary: Path
    fundamentals_profile: Path
    fundamentals_features: Path
    feature_summary: Path
    fundamentals_scoring_ready: Path
    scoring_ready_summary: Path


def load_companies(path: Path) -> pd.DataFrame:
    """Load companies CSV. Returns empty DataFrame if file is missing."""
    if not path.exists():
        logger.warning("File not found: %s. Skipping companies load.", path)
        print(f"File not found: {path}. Skipping companies load.")
        return pd.DataFrame()

    df = pd.read_csv(path)
    return df


def load_indicators(path: Path) -> pd.DataFrame:
    """Load indicators CSV. Returns empty DataFrame if file is missing."""
    if not path.exists():
        logger.warning("File not found: %s. Skipping indicators load.", path)
        print(f"File not found: {path}. Skipping indicators load.")
        return pd.DataFrame()

    df = pd.read_csv(path)
    return df


def peek_csv_columns(path: Path) -> list:
    """Read header row only (memory-conscious)."""
    if not path.exists():
        return []
    return list(pd.read_csv(path, nrows=0).columns)


def column_year_token(col) -> str | None:
    """If column name is a calendar year in [1900, 2100], return 'YYYY' string else None."""
    try:
        y = int(col)
        if 1900 <= y <= 2100:
            return str(y)
    except (ValueError, TypeError):
        pass
    return None


def resolve_selected_year_columns(
    columns: pd.Index | list,
    selected_years: list[str],
) -> tuple[list, list[str], list[str]]:
    """
    Map requested year strings to actual DataFrame column labels.

    Returns:
        (resolved_column_labels, normalized_years_in_order, missing_requested_years)
    """
    want = [str(y) for y in selected_years]
    norm_to_actual: dict[str, object] = {}
    for col in columns:
        tok = column_year_token(col)
        if tok is not None:
            norm_to_actual[tok] = col

    resolved_labels: list = []
    missing: list[str] = []
    for w in want:
        if w in norm_to_actual:
            resolved_labels.append(norm_to_actual[w])
        else:
            missing.append(w)
    return resolved_labels, want, missing


def match_canonical_indicators(
    available_indicators: set,
    alias_map: dict[str, list[str]] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """
    For each canonical feature, pick the first alias present in available_indicators.

    Returns:
        (matched canonical_name -> indicator_id, list of unmatched canonical names)
    """
    if alias_map is None:
        alias_map = CANONICAL_FEATURE_ALIASES

    # Normalize to strings for reliable matching across CSV dtypes.
    avail = {str(x) for x in available_indicators}

    matched: dict[str, str] = {}
    unmatched: list[str] = []

    for canonical, aliases in alias_map.items():
        found: str | None = None
        for alias in aliases:
            if str(alias) in avail:
                found = str(alias)
                break
        if found is not None:
            matched[canonical] = found
            logger.info("Matched canonical %r -> indicator_id %r", canonical, found)
            print(f"  Matched '{canonical}' -> indicator_id '{found}'")
        else:
            unmatched.append(canonical)
            logger.warning(
                "No alias matched for canonical %r (tried %s).",
                canonical,
                aliases,
            )
            print(f"  UNMATCHED canonical '{canonical}' (tried: {aliases})")

    return matched, unmatched


def filter_to_selected_indicators(
    df: pd.DataFrame,
    indicator_ids: list[str],
    year_col_labels: list,
) -> pd.DataFrame:
    """Keep company_id, indicator_id, and year columns; only rows whose indicator_id is in `indicator_ids`."""
    ids = [str(x) for x in indicator_ids]
    sub = df[df["indicator_id"].astype(str).isin(ids)]
    base = ["company_id", "indicator_id"]
    cols = base + list(year_col_labels)
    return sub.loc[:, cols].copy()


def reshape_wide_to_long(df: pd.DataFrame, year_col_labels: list) -> pd.DataFrame:
    """Wide -> long with columns company_id, indicator_id, year, value."""
    long_df = pd.melt(
        df,
        id_vars=["company_id", "indicator_id"],
        value_vars=year_col_labels,
        var_name="year",
        value_name="value",
    )
    long_df["year"] = pd.to_numeric(long_df["year"], errors="coerce").astype("Int64")
    return long_df


def pivot_to_company_year(
    long_df: pd.DataFrame,
    indicator_to_column: dict[str, str],
) -> pd.DataFrame:
    """
    One row per company_id and year.
    Column names come from `indicator_to_column` values (canonical names or revenue source tags).
    """
    long_df = long_df.copy()
    long_df["feature"] = long_df["indicator_id"].astype(str).map(indicator_to_column)
    long_df = long_df.dropna(subset=["feature"])

    wide = long_df.pivot_table(
        index=["company_id", "year"],
        columns="feature",
        values="value",
        aggfunc="first",
    )
    wide = wide.reset_index()
    wide.columns.name = None
    return wide


def merge_company_names(company_year_df: pd.DataFrame, companies_df: pd.DataFrame) -> pd.DataFrame:
    """Left-merge name_latest from companies_df on company_id."""
    names = companies_df[["company_id", "name_latest"]].drop_duplicates(subset=["company_id"])
    out = company_year_df.merge(names, on="company_id", how="left")
    return out


def add_canonical_revenue(
    df: pd.DataFrame,
    priority: list[str] | None = None,
) -> pd.DataFrame:
    """
    Add `revenue` and `revenue_source` using first non-null among source columns in priority order.

    Does not sum goods and services; only coalesces. Missing rows get revenue_source NA.
    """
    if priority is None:
        priority = REVENUE_INDICATOR_PRIORITY

    out = df.copy()
    revenue = pd.Series(float("nan"), index=out.index, dtype="float64")
    sources = pd.Series(pd.NA, index=out.index, dtype=pd.StringDtype())

    for col in priority:
        if col not in out.columns:
            continue
        need = revenue.isna() & out[col].notna()
        if not need.any():
            continue
        revenue.loc[need] = pd.to_numeric(out.loc[need, col], errors="coerce")
        sources.loc[need] = col

    out["revenue"] = revenue
    out["revenue_source"] = sources
    return out


def order_columns(
    df: pd.DataFrame,
    matched_map: dict[str, str],
    revenue_priority: list[str] | None = None,
) -> pd.DataFrame:
    """
    Order: company_id, name_latest, year; non-revenue canonical features; revenue source columns;
    revenue; revenue_source; then any other columns.
    """
    if revenue_priority is None:
        revenue_priority = REVENUE_INDICATOR_PRIORITY

    meta = ["company_id", "name_latest", "year"]
    feats = [c for c in matched_map if c in df.columns]
    rev_src = [c for c in revenue_priority if c in df.columns]
    tail = [c for c in ["revenue", "revenue_source"] if c in df.columns]

    ordered = (
        [c for c in meta if c in df.columns]
        + feats
        + rev_src
        + tail
    )
    rest = [c for c in df.columns if c not in ordered]
    return df.loc[:, ordered + rest]


def drop_all_feature_missing(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Drop rows where every feature column is null."""
    present = [c for c in feature_cols if c in df.columns]
    if not present:
        return df
    return df.dropna(how="all", subset=present)


def sort_output(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by company_id and year."""
    return df.sort_values(["company_id", "year"], kind="mergesort").reset_index(drop=True)


def col_series(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric column as float Series, or all-NaN if the column is missing."""
    if name not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[name], errors="coerce")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division. Denominator 0 and non-finite results become NaN."""
    n = pd.to_numeric(numerator, errors="coerce")
    d = pd.to_numeric(denominator, errors="coerce")
    out = n / d
    out = out.mask(d == 0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def load_clean_fundamentals(path: Path) -> pd.DataFrame:
    """Load clean_fundamentals.csv. Empty DataFrame if file is missing."""
    if not path.exists():
        logger.warning("Clean fundamentals not found: %s", path)
        print(f"File not found: {path}. Run preprocess first.")
        return pd.DataFrame()
    return pd.read_csv(path)


def sort_company_year(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure rows are sorted by company_id and year."""
    if df.empty:
        return df
    if "company_id" not in df.columns or "year" not in df.columns:
        return df
    return df.sort_values(["company_id", "year"], kind="mergesort").reset_index(drop=True)


def compute_eps_preferred(df: pd.DataFrame) -> pd.Series:
    """Use diluted EPS when present, otherwise basic EPS."""
    dil = col_series(df, "eps_diluted")
    bas = col_series(df, "eps_basic")
    return dil.where(dil.notna(), bas)


def compute_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratio-based derived columns using canonical revenue and balance sheet fields."""
    out = df
    rev = col_series(out, "revenue")

    out["net_margin"] = safe_divide(col_series(out, "net_income"), rev)
    out["operating_margin"] = safe_divide(col_series(out, "operating_income"), rev)

    out["current_ratio"] = safe_divide(
        col_series(out, "current_assets"),
        col_series(out, "current_liabilities"),
    )
    out["debt_to_assets"] = safe_divide(col_series(out, "liabilities"), col_series(out, "assets"))
    out["debt_to_equity"] = safe_divide(col_series(out, "liabilities"), col_series(out, "equity"))
    out["cash_to_assets"] = safe_divide(col_series(out, "cash"), col_series(out, "assets"))

    out["operating_cf_to_income"] = safe_divide(
        col_series(out, "operating_cash_flow"),
        col_series(out, "net_income"),
    )
    out["operating_cf_to_liabilities"] = safe_divide(
        col_series(out, "operating_cash_flow"),
        col_series(out, "liabilities"),
    )

    out["earnings_per_share"] = compute_eps_preferred(out)
    return out


def compute_yoy_growth_features(df: pd.DataFrame) -> pd.DataFrame:
    """YoY growth per company: (value - lag1_r) / lag1. First fiscal year per company is NaN."""
    out = df
    if "company_id" not in out.columns or "year" not in out.columns:
        for name in DERIVED_GROWTH_FEATURES:
            out[name] = np.nan
        return out

    pairs = [
        ("revenue", "revenue_growth"),
        ("net_income", "net_income_growth"),
        ("operating_income", "operating_income_growth"),
        ("assets", "assets_growth"),
    ]

    grp = out.groupby("company_id", sort=False)
    for base_col, out_col in pairs:
        if base_col not in out.columns:
            out[out_col] = np.nan
            continue
        curr = pd.to_numeric(out[base_col], errors="coerce")
        prev = grp[base_col].transform(lambda s: pd.to_numeric(s, errors="coerce").shift(1))
        out[out_col] = safe_divide(curr - prev, prev)

    return out


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """1 if strictly positive, else 0; missing base values count as 0."""
    out = df
    idx = out.index

    def flag_col(col_name: str) -> pd.Series:
        if col_name not in out.columns:
            return pd.Series(0, index=idx, dtype=np.int64)
        s = pd.to_numeric(out[col_name], errors="coerce")
        return s.gt(0).fillna(False).astype(np.int64)

    out["positive_net_income"] = flag_col("net_income")
    out["positive_operating_cash_flow"] = flag_col("operating_cash_flow")
    out["positive_equity"] = flag_col("equity")
    return out


def sanitize_derived_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Replace inf with NaN on float-derived columns."""
    out = df
    for c in ALL_DERIVED_FEATURES:
        if c not in out.columns or c in DERIVED_QUALITY_FEATURES:
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


def build_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full Step-3 pipeline on a clean fundamentals dataframe (copy)."""
    out = sort_company_year(df.copy())
    out = compute_ratio_features(out)
    out = compute_yoy_growth_features(out)
    out = add_quality_flags(out)
    out = sanitize_derived_numeric(out)
    return out


def build_feature_summary(feat_df: pd.DataFrame) -> str:
    """Text report for fundamentals_features output."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("FUNDAMENTALS FEATURE SUMMARY (Step 3)")
    lines.append("=" * 72)

    lines.append("\n--- Output shape ---")
    lines.append(f"  rows: {feat_df.shape[0]}, cols: {feat_df.shape[1]}")

    n_companies = feat_df["company_id"].nunique() if "company_id" in feat_df.columns else 0
    lines.append("\n--- Number of companies ---")
    lines.append(f"  {n_companies}")

    lines.append("\n--- Year range ---")
    if "year" in feat_df.columns and len(feat_df) > 0:
        lines.append(f"  {int(feat_df['year'].min())} .. {int(feat_df['year'].max())}")
    else:
        lines.append("  (n/a)")

    present_derived = [c for c in ALL_DERIVED_FEATURES if c in feat_df.columns]
    lines.append("\n--- Derived columns created ---")
    for c in present_derived:
        lines.append(f"  {c}")

    lines.append("\n--- Missingness (% of rows) per derived feature ---")
    n = len(feat_df)
    for c in present_derived:
        pct = 100.0 * float(feat_df[c].isna().mean()) if n else 0.0
        lines.append(f"  {c}: {pct:.2f}%")

    lines.append("\n--- Descriptive stats (ratio + growth features) ---")
    key_stats = [c for c in DERIVED_RATIO_FEATURES + DERIVED_GROWTH_FEATURES if c in feat_df.columns]
    if key_stats:
        lines.append(feat_df[key_stats].describe().to_string())
    else:
        lines.append("  (none)")

    lines.append("\n--- Sample rows ---")
    lines.append(feat_df.head(12).to_string())
    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Step 4: Scoring-ready dataset (clipped score_input + quality flags)
# -----------------------------------------------------------------------------


def load_fundamentals_features(path: Path) -> pd.DataFrame:
    """Load fundamentals_features.csv. Empty DataFrame if missing."""
    if not path.exists():
        logger.warning("fundamentals_features not found: %s", path)
        print(f"File not found: {path}. Run: python data/fundamentals_processing.py features")
        return pd.DataFrame()
    return pd.read_csv(path)


def replace_infs_with_nan(series: pd.Series) -> pd.Series:
    """Replace inf and -inf with NaN."""
    s = pd.to_numeric(series, errors="coerce")
    return s.replace([np.inf, -np.inf], np.nan)


def build_score_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each SCORE_INPUT_CLIP_SPEC: copy source column, drop infs, clip to [low, high].

    Missing source columns yield all-NaN score_input columns.
    """
    out = df
    for source, target, (lo, hi) in SCORE_INPUT_CLIP_SPECS:
        if source not in out.columns:
            out[target] = np.nan
            continue
        s = replace_infs_with_nan(out[source])
        out[target] = s.clip(lower=lo, upper=hi)
    return out


def count_non_null_rowwise(df: pd.DataFrame, columns: tuple[str, ...] | list[str]) -> pd.Series:
    """Per row: count how many of the listed columns are non-null (existing columns only)."""
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.Series(0, index=df.index, dtype=np.int64)
    sub = df[present].notna()
    return sub.sum(axis=1).astype(np.int64)


def at_least_k_signals(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    k: int = 2,
) -> pd.Series:
    """
    Per row: 1 if at least k of the columns are non-null; else 0.
    Missing column names contribute 0 toward the count.
    """
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.Series(0, index=df.index, dtype=np.int64)
    cnt = df[present].notna().sum(axis=1)
    return (cnt >= k).astype(np.int64)


def assign_row_quality_label(derived_feature_count: pd.Series) -> pd.Series:
    """high / medium / low from derived (score_input) non-null counts."""
    labels = np.full(len(derived_feature_count), "low", dtype=object)
    d = derived_feature_count.to_numpy()
    labels[(d >= 5) & (d <= 7)] = "medium"
    labels[d >= 8] = "high"
    return pd.Series(labels, index=derived_feature_count.index, dtype="object")


def build_scoring_ready_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add *_score_input columns, coverage counts, scoreable flags, and row_quality_label.
    Keeps all original columns from fundamentals_features.
    """
    out = df.copy()
    out = build_score_input_columns(out)

    out["core_feature_count"] = count_non_null_rowwise(out, CORE_RAW_FIELDS_FOR_SCORING)
    out["derived_feature_count"] = count_non_null_rowwise(out, SCORE_INPUT_COLUMN_NAMES)
    out["scoreable"] = (
        (out["core_feature_count"] >= 5) & (out["derived_feature_count"] >= 4)
    ).astype(np.int64)

    out["profitability_ready"] = at_least_k_signals(
        out,
        ("net_margin_score_input", "operating_margin_score_input", "positive_net_income"),
        k=2,
    )
    out["leverage_ready"] = at_least_k_signals(
        out,
        (
            "debt_to_assets_score_input",
            "debt_to_equity_score_input",
            "current_ratio_score_input",
            "positive_equity",
        ),
        k=2,
    )
    out["cashflow_ready"] = at_least_k_signals(
        out,
        (
            "cash_to_assets_score_input",
            "operating_cf_to_income_score_input",
            "operating_cf_to_liabilities_score_input",
            "positive_operating_cash_flow",
        ),
        k=2,
    )
    out["growth_ready"] = at_least_k_signals(
        out,
        (
            "revenue_growth_score_input",
            "net_income_growth_score_input",
            "operating_income_growth_score_input",
            "assets_growth_score_input",
        ),
        k=2,
    )

    out["row_quality_label"] = assign_row_quality_label(out["derived_feature_count"])

    return out


def build_scoring_ready_summary(sdf: pd.DataFrame) -> str:
    """Text report for fundamentals_scoring_ready.csv."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("SCORING-READY FUNDAMENTALS SUMMARY (Step 4)")
    lines.append("=" * 72)

    lines.append("\n--- Output shape ---")
    lines.append(f"  rows: {sdf.shape[0]}, cols: {sdf.shape[1]}")

    n = len(sdf)
    if "scoreable" in sdf.columns and n:
        n_ok = int(sdf["scoreable"].sum())
        pct = 100.0 * n_ok / n
        lines.append("\n--- Scoreable rows ---")
        lines.append(f"  count: {n_ok}")
        lines.append(f"  percentage: {pct:.2f}%")
    else:
        lines.append("\n--- Scoreable rows ---")
        lines.append("  (n/a)")

    lines.append("\n--- Missingness (% rows) per *_score_input ---")
    for col in SCORE_INPUT_COLUMN_NAMES:
        if col not in sdf.columns:
            lines.append(f"  {col}: (column missing)")
            continue
        pct = 100.0 * float(sdf[col].isna().mean()) if n else 0.0
        lines.append(f"  {col}: {pct:.2f}%")

    lines.append("\n--- Descriptive stats (*_score_input after clip) ---")
    present = [c for c in SCORE_INPUT_COLUMN_NAMES if c in sdf.columns]
    if present:
        lines.append(sdf[present].describe().to_string())
    else:
        lines.append("  (none)")

    lines.append("\n--- row_quality_label distribution ---")
    if "row_quality_label" in sdf.columns:
        vc = sdf["row_quality_label"].value_counts(dropna=False)
        for k, v in vc.items():
            lines.append(f"  {k}: {int(v)}")
    else:
        lines.append("  (column missing)")

    lines.append("\n--- Sub-score readiness (row counts where flag == 1) ---")
    for col in (
        "profitability_ready",
        "leverage_ready",
        "cashflow_ready",
        "growth_ready",
    ):
        if col not in sdf.columns:
            lines.append(f"  {col}: (missing)")
            continue
        lines.append(f"  {col}: {int(sdf[col].sum())}")

    lines.append("\n--- Sample rows (first 10) ---")
    lines.append(sdf.head(10).to_string())
    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


def main_scoring_ready() -> None:
    """Step 4: Build fundamentals_scoring_ready.csv from fundamentals_features.csv."""
    project_root = Path(__file__).resolve().parent.parent
    paths = get_data_paths(project_root)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    print("=== Fundamentals Processing Step 4: Scoring-ready dataset ===")
    logger.info("Loading %s", paths.fundamentals_features)

    base = load_fundamentals_features(paths.fundamentals_features)
    if base.empty:
        print("No input data. Exiting.")
        return

    out = build_scoring_ready_frame(base)

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(paths.fundamentals_scoring_ready, index=False)
    logger.info("Wrote %s", paths.fundamentals_scoring_ready)
    print(f"Saved scoring-ready CSV to {paths.fundamentals_scoring_ready}")

    summary = build_scoring_ready_summary(out)
    save_text(summary, paths.scoring_ready_summary)
    logger.info("Wrote %s", paths.scoring_ready_summary)
    print(f"Saved summary to {paths.scoring_ready_summary}")

    if "scoreable" in out.columns:
        pct = 100.0 * float(out["scoreable"].mean()) if len(out) else 0.0
        print(f"\nScoreable rows: {int(out['scoreable'].sum())} ({pct:.2f}%)")
    print(f"Output shape: {out.shape}")
    print("Done.")


def main_features() -> None:
    """Step 3: Score-ready derived features from clean_fundamentals.csv."""
    project_root = Path(__file__).resolve().parent.parent
    paths = get_data_paths(project_root)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    print("=== Fundamentals Processing Step 3: Derived features ===")
    logger.info("Building derived features from %s", paths.clean_fundamentals)

    base = load_clean_fundamentals(paths.clean_fundamentals)
    if base.empty:
        print("No input data. Exiting.")
        return

    feat = build_derived_features(base)

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    feat.to_csv(paths.fundamentals_features, index=False)
    logger.info("Wrote %s", paths.fundamentals_features)
    print(f"Saved features CSV to {paths.fundamentals_features}")

    summary = build_feature_summary(feat)
    save_text(summary, paths.feature_summary)
    logger.info("Wrote %s", paths.feature_summary)
    print(f"Saved feature summary to {paths.feature_summary}")

    print(f"\nOutput shape: {feat.shape}")
    print("Done.")
def build_clean_summary(
    clean_df: pd.DataFrame,
    matched_map: dict[str, str],
    unmatched: list[str],
    year_labels_used: list,
    normalized_years: list[str],
    revenue_ids_loaded: list[str],
) -> str:
    """Build the clean_fundamentals_summary.txt content."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("CLEAN FUNDAMENTALS SUMMARY")
    lines.append("=" * 72)

    lines.append("\n--- Selected year columns (used) ---")
    for y in normalized_years:
        lines.append(f"  {y}")
    lines.append("\n(Underlying CSV column labels: %s)" % year_labels_used)

    lines.append("\n--- Matched indicators (canonical -> indicator_id) ---")
    for k, v in matched_map.items():
        lines.append(f"  {k} -> {v}")

    lines.append("\n--- Revenue indicators (loaded in wide table) ---")
    lines.append("  Priority order (coalesce):")
    for p in REVENUE_INDICATOR_PRIORITY:
        mark = "yes" if p in revenue_ids_loaded else "not in dataset"
        lines.append(f"    {p} [{mark}]")
    lines.append("  Loaded for this run:")
    if revenue_ids_loaded:
        for p in revenue_ids_loaded:
            lines.append(f"    {p}")
    else:
        lines.append("    (none)")

    lines.append("\n--- Unmatched canonical features ---")
    if unmatched:
        for u in unmatched:
            lines.append(f"  {u}")
    else:
        lines.append("  (none)")

    lines.append("\n--- Output shape ---")
    lines.append(f"  rows: {clean_df.shape[0]}, cols: {clean_df.shape[1]}")

    n_companies = clean_df["company_id"].nunique() if "company_id" in clean_df.columns else 0
    lines.append("\n--- Number of companies in output ---")
    lines.append(f"  {n_companies}")

    lines.append("\n--- Year range ---")
    if "year" in clean_df.columns and len(clean_df) > 0:
        ymn = int(clean_df["year"].min())
        ymx = int(clean_df["year"].max())
        lines.append(f"  {ymn} .. {ymx}")
    else:
        lines.append("  (no rows)")

    n = len(clean_df)
    feat_cols = [c for c in matched_map if c in clean_df.columns]
    lines.append("\n--- Missingness per final feature column (non-revenue) ---")
    for col in feat_cols:
        nulls = int(clean_df[col].isna().sum())
        pct = 100.0 * nulls / n if n else 0.0
        lines.append(f"  {col}: null={nulls}, pct_null={pct:.2f}%")

    lines.append("\n--- Missingness revenue source columns (raw) ---")
    for col in REVENUE_INDICATOR_PRIORITY:
        if col not in clean_df.columns:
            continue
        nulls = int(clean_df[col].isna().sum())
        pct = 100.0 * nulls / n if n else 0.0
        lines.append(f"  {col}: null={nulls}, pct_null={pct:.2f}%")

    lines.append("\n--- Missingness canonical revenue ---")
    for col in ["revenue", "revenue_source"]:
        if col not in clean_df.columns:
            continue
        nulls = int(clean_df[col].isna().sum())
        pct = 100.0 * nulls / n if n else 0.0
        lines.append(f"  {col}: null={nulls}, pct_null={pct:.2f}%")

    lines.append("\n--- Revenue source usage (row counts) ---")
    if "revenue_source" in clean_df.columns:
        vc = clean_df["revenue_source"].value_counts(dropna=False)
        for k, v in vc.items():
            label = "<NA>" if pd.isna(k) else str(k)
            lines.append(f"  {label}: {int(v)}")
    else:
        lines.append("  (column revenue_source missing)")

    lines.append("\n--- First 10 rows ---")
    lines.append(clean_df.head(10).to_string())
    lines.append("\n" + "=" * 72)
    return "\n".join(lines)


def save_text(text: str, output_path: Path) -> None:
    """Write UTF-8 text; create parent directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def detect_year_columns(df: pd.DataFrame) -> list[str]:
    """
    Detect which columns are year columns (4-digit years in 1900-2100).
    Returns sorted list of column names.
    """
    year_cols: list = []
    for col in df.columns:
        tok = column_year_token(col)
        if tok is not None:
            year_cols.append(col)
    return sorted(year_cols, key=lambda c: int(column_year_token(c) or 0))


def compute_profile(
    companies_df: pd.DataFrame,
    indicators_df: pd.DataFrame,
    year_cols: list[str],
) -> str:
    """Build full profiling report as a string."""
    lines = []

    lines.append("=" * 60)
    lines.append("FUNDAMENTALS DATA PROFILE")
    lines.append("=" * 60)

    lines.append("\n--- Dataset Shapes ---")
    lines.append(f"Companies:  {companies_df.shape[0]} rows, {companies_df.shape[1]} columns")
    lines.append(f"Indicators: {indicators_df.shape[0]} rows, {indicators_df.shape[1]} columns")

    lines.append("\n--- Companies: Columns and dtypes ---")
    for col in companies_df.columns:
        lines.append(f"  {col}: {companies_df[col].dtype}")
    lines.append("\nSample rows (first 5):")
    lines.append(companies_df.head(5).to_string())

    lines.append("\n--- Indicators: Columns and dtypes ---")
    for col in indicators_df.columns:
        lines.append(f"  {col}: {indicators_df[col].dtype}")
    lines.append("\nSample rows (first 5):")
    lines.append(indicators_df.head(5).to_string())

    lines.append("\n--- Summary Statistics ---")
    num_companies = companies_df["company_id"].nunique() if "company_id" in companies_df.columns else 0
    num_indicators = indicators_df["indicator_id"].nunique() if "indicator_id" in indicators_df.columns else 0
    lines.append(f"Number of companies: {num_companies}")
    lines.append(f"Number of unique indicators: {num_indicators}")
    lines.append(f"Number of year columns: {len(year_cols)}")

    lines.append("\n--- Top 50 Most Frequent Indicators ---")
    if "indicator_id" in indicators_df.columns:
        top50 = indicators_df["indicator_id"].value_counts().head(50)
        for ind, count in top50.items():
            lines.append(f"  {ind}: {count}")
    else:
        lines.append("  (no indicator_id column)")

    lines.append("\n--- Missingness Summary (Year Columns) ---")
    if not year_cols:
        lines.append("  (no year columns detected)")
    else:
        total_rows = len(indicators_df)
        for col in year_cols:
            if col not in indicators_df.columns:
                continue
            null_count = indicators_df[col].isna().sum()
            non_null_count = total_rows - null_count
            pct_null = 100.0 * null_count / total_rows if total_rows > 0 else 0.0
            lines.append(f"  {col}: non_null={non_null_count}, null={null_count}, pct_null={pct_null:.2f}%")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


def save_profile(report: str, output_path: Path) -> None:
    """Ensure output directory exists and write the report to file."""
    save_text(report, output_path)


def load_indicators_subset(path: Path, usecols: list) -> pd.DataFrame:
    """Load indicators with only required columns."""
    return pd.read_csv(path, usecols=usecols)


def main_profile() -> None:
    """Step 1: Orchestrate profiling."""
    project_root = Path(__file__).resolve().parent.parent
    paths = get_data_paths(project_root)

    print("=== Fundamentals Processing Step 1: Profiling ===")
    print()

    print("Loading companies.csv...")
    companies_df = load_companies(paths.companies)
    if companies_df.empty:
        print("No companies data loaded. Exiting.")
        return

    print("Loading indicators_by_company.csv...")
    indicators_df = load_indicators(paths.indicators)
    if indicators_df.empty:
        print("No indicators data loaded. Exiting.")
        return

    print("\n=== Companies Dataset ===")
    print(f"Shape: {companies_df.shape}")
    print(f"Columns: {list(companies_df.columns)}")
    print(f"Dtypes:\n{companies_df.dtypes}")
    print("\nSample rows:")
    print(companies_df.head(5).to_string())

    print("\n=== Indicators Dataset ===")
    print(f"Shape: {indicators_df.shape}")
    print(f"Columns: {list(indicators_df.columns)}")
    print(f"Dtypes:\n{indicators_df.dtypes}")
    print("\nSample rows:")
    print(indicators_df.head(5).to_string())

    year_cols = detect_year_columns(indicators_df)
    print(f"\nDetected {len(year_cols)} year columns: {year_cols[:10]}{'...' if len(year_cols) > 10 else ''}")

    print("\n=== Summary Statistics ===")
    print(f"Number of companies: {companies_df['company_id'].nunique()}")
    print(f"Number of unique indicators: {indicators_df['indicator_id'].nunique()}")
    print(f"Number of year columns: {len(year_cols)}")

    print("\nTop 50 most frequent indicators:")
    top50 = indicators_df["indicator_id"].value_counts().head(50)
    for ind, count in top50.items():
        print(f"  {ind}: {count}")

    print("\nMissingness summary (year columns):")
    total_rows = len(indicators_df)
    for col in year_cols:
        null_count = indicators_df[col].isna().sum()
        pct_null = 100.0 * null_count / total_rows if total_rows > 0 else 0.0
        print(f"  {col}: pct_null={pct_null:.2f}%")

    report = compute_profile(companies_df, indicators_df, year_cols)
    output_path = paths.fundamentals_profile
    print(f"\nSaving profile to {output_path}")
    save_profile(report, output_path)
    print("Done.")


def main_preprocess() -> None:
    """Step 2: Build clean company-year fundamentals table."""
    project_root = Path(__file__).resolve().parent.parent
    paths = get_data_paths(project_root)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    print("=== Fundamentals Processing Step 2: Preprocess ===")
    logger.info("Starting preprocess (company-year table).")

    if not paths.companies.exists():
        print(f"File not found: {paths.companies}. Exiting.")
        logger.error("Companies file missing.")
        return
    if not paths.indicators.exists():
        print(f"File not found: {paths.indicators}. Exiting.")
        logger.error("Indicators file missing.")
        return

    header = peek_csv_columns(paths.indicators)
    if not header:
        print("Could not read indicators header. Exiting.")
        return

    year_labels, normalized_years, missing_years = resolve_selected_year_columns(
        header, SELECTED_YEARS
    )
    if missing_years:
        logger.warning("Requested years not found in CSV: %s", missing_years)
        print(f"WARNING: Requested years not in file: {missing_years}")
    if not year_labels:
        print("No selected year columns resolved from file. Exiting.")
        return

    print("\n--- Resolved year columns in file ---")
    print(f"  Using labels: {year_labels}")
    print(f"  Normalized: {normalized_years}")

    print("\nLoading company_id and indicator_id for alias matching...")
    id_df = pd.read_csv(paths.indicators, usecols=["company_id", "indicator_id"])
    available = {str(x) for x in id_df["indicator_id"].dropna().unique()}
    del id_df
    logger.info("Unique indicators in dataset: %d", len(available))

    print("\n--- Canonical feature -> indicator_id matching ---")
    matched_map, unmatched = match_canonical_indicators(available)
    if not matched_map:
        print("No indicators matched. Exiting.")
        logger.error("match_canonical_indicators returned empty.")
        return

    revenue_ids = revenue_indicators_present(available)
    print("\n--- Revenue indicators to load (present in dataset, priority order) ---")
    if revenue_ids:
        for rid in revenue_ids:
            print(f"  {rid}")
            logger.info("Revenue indicator present: %s", rid)
    else:
        print("  (none of the priority revenue tags found in dataset)")
        logger.warning("No revenue priority indicators found in dataset.")

    indicator_ids = unique_indicator_ids_ordered(matched_map, revenue_ids)
    indicator_to_column = build_indicator_to_output_column(matched_map, revenue_ids)

    usecols = ["company_id", "indicator_id"] + year_labels
    header_set = set(header)
    usecols = [c for c in usecols if c in header_set]
    logger.info("Loading indicators with usecols count=%d", len(usecols))
    print(f"\nLoading indicators subset ({len(usecols)} columns)...")
    indicators_df = load_indicators_subset(paths.indicators, usecols=usecols)

    filtered = filter_to_selected_indicators(indicators_df, indicator_ids, year_labels)
    del indicators_df
    logger.info("Filtered wide rows: %d", len(filtered))

    long_df = reshape_wide_to_long(filtered, year_labels)
    del filtered

    wide_cy = pivot_to_company_year(long_df, indicator_to_column)
    del long_df

    wide_cy = add_canonical_revenue(wide_cy, priority=REVENUE_INDICATOR_PRIORITY)

    out = merge_company_names(wide_cy, load_companies(paths.companies))
    out = order_columns(out, matched_map, revenue_priority=REVENUE_INDICATOR_PRIORITY)

    base_feats = [c for c in matched_map if c in out.columns]
    rev_src_present = [c for c in REVENUE_INDICATOR_PRIORITY if c in out.columns]
    drop_subset = base_feats + rev_src_present + ["revenue"]
    out = drop_all_feature_missing(out, drop_subset)
    out = sort_output(out)

    print(f"\nOutput shape: {out.shape}")
    print(f"Companies in output: {out['company_id'].nunique()}")
    if len(out) > 0 and "year" in out.columns:
        print(f"Year range: {int(out['year'].min())} .. {int(out['year'].max())}")

    if "revenue_source" in out.columns:
        print("\n--- Revenue source counts (rows) ---")
        vc = out["revenue_source"].value_counts(dropna=False)
        print(vc.to_string())
        logger.info("Revenue source counts:\n%s", vc.to_string())

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(paths.clean_fundamentals, index=False)
    logger.info("Wrote %s", paths.clean_fundamentals)
    print(f"\nSaved clean fundamentals CSV to {paths.clean_fundamentals}")

    summary = build_clean_summary(
        out,
        matched_map,
        unmatched,
        year_labels_used=[str(y) for y in year_labels],
        normalized_years=normalized_years,
        revenue_ids_loaded=revenue_ids,
    )
    save_text(summary, paths.clean_fundamentals_summary)
    logger.info("Wrote %s", paths.clean_fundamentals_summary)
    print(f"Saved summary to {paths.clean_fundamentals_summary}")
    print("Done.")


def main() -> None:
    """CLI entry: profile or preprocess."""
    parser = argparse.ArgumentParser(description="Fundamentals data processing.")
    parser.add_argument(
        "command",
        nargs="?",
        default="preprocess",
        choices=["profile", "preprocess", "features", "scoring-ready"],
        help="profile | preprocess | features | scoring-ready (Step 4). Default: preprocess.",
    )
    args = parser.parse_args()
    if args.command == "profile":
        main_profile()
    elif args.command == "features":
        main_features()
    elif args.command == "scoring-ready":
        main_scoring_ready()
    else:
        main_preprocess()


if __name__ == "__main__":
    main()
