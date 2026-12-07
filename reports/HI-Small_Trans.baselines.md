### Baselines on `HI-Small_Trans.csv`

Rows train/val/test: 3,046,861 / 1,015,602 / 1,015,882  ·  test laundering rate 0.177%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.006 | 0.018 | 0.009 | 0.167 | 0.012 | 0.770 | 31,793 |
| B1_lgbm_velocity | 0.496 | 0.501 | 0.648 | 0.409 | 0.487 | 0.983 | 1,134 |
| B2_lgbm_graph | 0.674 | 0.681 | 0.854 | 0.566 | 0.648 | 0.986 | 1,192 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
