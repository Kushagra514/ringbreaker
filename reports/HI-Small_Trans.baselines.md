### Baselines on `HI-Small_Trans.csv`

Rows train/val/test: 3,046,861 / 1,015,602 / 1,015,882  ·  test laundering rate 0.177%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.006 | 0.018 | 0.009 | 0.167 | 0.012 | 0.770 | 31,793 |
| B1_lgbm_velocity | 0.493 | 0.488 | 0.756 | 0.360 | 0.487 | 0.983 | 856 |
| B2_lgbm_graph | 0.662 | 0.664 | 0.857 | 0.542 | 0.636 | 0.986 | 1,137 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
