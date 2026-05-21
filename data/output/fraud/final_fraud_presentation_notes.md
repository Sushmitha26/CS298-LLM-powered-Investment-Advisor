## Fraud Module - Presentation Notes

### Slide Summary (Bullets)
- Final benchmark uses 6 cases (3 suspicious/abnormal, 3 normal/baseline).
- Methods compared: Isolation Forest and DBSCAN.
- Isolation Forest selected as primary baseline:
  - `usable_rows=6`, `skipped_rows_no_data=0`
  - `risk_label_agreement=0.8333`
  - `case_type_agreement=0.8333`
- DBSCAN kept as secondary comparator:
  - `usable_rows=3`, `skipped_rows_no_data=3`
  - higher sensitivity but lower benchmark stability in this environment.

### Key Message
- The fraud module is an **anomaly-based suspicious trading detection** component.
- It is **not definitive proof of fraud**.
- It is used as a **screening / early-warning layer** before deeper analyst investigation.

### Report-Ready Short Paragraph
Isolation Forest was frozen as the fraud-module baseline after final benchmark validation because it delivered full coverage (`6/6` usable cases) and the strongest agreement metrics (`risk_label_agreement=0.8333`, `case_type_agreement=0.8333`). DBSCAN is retained as a secondary sensitivity check, but showed lower stability in this benchmark. The module is positioned as an anomaly-based early-warning screen, not definitive evidence of fraud.
