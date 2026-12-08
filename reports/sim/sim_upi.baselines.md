### Baselines on `sim_upi.csv`

Rows train/val/test: 588,546 / 196,184 / 196,183  ·  test laundering rate 0.099%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.234 | 0.249 | 0.242 | 0.256 | 0.256 | 0.926 | 207 |
| B1_lgbm_velocity | 0.951 | 0.877 | 0.840 | 0.918 | 0.892 | 1.000 | 213 |
| B2_lgbm_graph | 0.975 | 0.941 | 0.989 | 0.897 | 0.938 | 1.000 | 177 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
