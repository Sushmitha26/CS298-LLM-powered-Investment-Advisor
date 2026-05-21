## Fraud Module Benchmark (Final Baseline)

### Benchmark Setup
- Evaluation set: 6-case benchmark (3 suspicious/abnormal windows, 3 baseline windows).
- Cases used: `JAMN`, `OST`, `TSLA`, `SNDL`, `AAPL`, `NVDA`.
- Output source: `data/processed/fraud_eval_results.csv` and `data/processed/fraud_eval_summary.csv`.
- Scoring focus: risk-label agreement, case-type agreement, usable vs skipped rows, and anomaly/pump-flag profile by case type.

### Methods Compared
- `isolation_forest` (primary candidate)
- `dbscan` (secondary comparator)

### Final Metrics

| Method | Total Cases | Usable Rows | Skipped Rows | Risk Label Agreement | Case Type Agreement | Avg Anomaly Ratio (Suspicious) | Avg Anomaly Ratio (Normal) | Avg Rule Flags (Suspicious) | Avg Rule Flags (Normal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| isolation_forest | 6 | 6 | 0 | 0.8333 | 0.8333 | 0.036453 | 0.036715 | 1.3333 | 0.0 |
| dbscan | 6 | 3 | 3 | 0.3333 | 0.6667 | 0.147809 | 0.082609 | 2.0 | 0.0 |

### Interpretation
- Isolation Forest provides the strongest stability profile: all benchmark cases are usable (`6/6`) with no skips.
- Isolation Forest also leads on label consistency (`risk_label_agreement=0.8333`, `case_type_agreement=0.8333`), making it more reliable for baseline reporting.
- DBSCAN remains useful for sensitivity comparison, but current benchmark stability is lower due to skipped rows (`3/6` usable).

### Baseline Selection Decision
- **Selected baseline method: Isolation Forest**
- Rationale:
  - Full benchmark coverage (`usable_rows=6`, `skipped_rows_no_data=0`)
  - Highest agreement metrics across risk and case type
  - More consistent behavior for report reproducibility

### Scope and Limitations
- This module is an **anomaly-based suspicious trading detector** using unsupervised signals and rule-based pump cues.
- It is **not definitive proof of fraud** and should not be interpreted as legal or forensic confirmation.
- It is intended as a **screening / early-warning component** to prioritize deeper analyst review.
- Results are sensitive to data availability and market-regime context; periodic recalibration is expected.

### Report-Ready Paragraph
On the final 6-case fraud benchmark, Isolation Forest was selected as the production baseline because it achieved full usable coverage (`6/6`, `0` skipped) and the strongest agreement metrics (`risk_label_agreement=0.8333`, `case_type_agreement=0.8333`). DBSCAN remains a secondary comparison method, but in this benchmark it was less stable (`3/6` usable) despite higher anomaly sensitivity. This fraud module should be interpreted as an anomaly-based suspicious trading screen for early warning, not as definitive proof of fraudulent activity.
