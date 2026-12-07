### Baselines on `sim_upi.csv`

Rows train/val/test: 588,557 / 196,195 / 196,189  ·  test laundering rate 0.099%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.233 | 0.316 | 0.678 | 0.206 | 0.253 | 0.926 | 59 |
| B1_lgbm_velocity | 0.951 | 0.896 | 0.881 | 0.912 | 0.897 | 1.000 | 201 |
| B2_lgbm_graph | 0.976 | 0.947 | 0.983 | 0.912 | 0.943 | 1.000 | 180 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
