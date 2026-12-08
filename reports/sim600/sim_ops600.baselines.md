### Baselines on `sim_ops600.csv`

Rows train/val/test: 591,408 / 197,131 / 197,142  ·  test laundering rate 0.609%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.305 | 0.341 | 0.864 | 0.212 | 0.311 | 0.913 | 295 |
| B1_lgbm_velocity | 0.987 | 0.956 | 0.961 | 0.951 | 0.956 | 1.000 | 1,187 |
| B2_lgbm_graph | 0.996 | 0.986 | 0.993 | 0.979 | 0.983 | 1.000 | 1,183 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
