### Baselines on `LI-Small_Trans.csv`

Rows train/val/test: 4,154,408 / 1,384,589 / 1,385,052  ·  test laundering rate 0.067%

| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_rules | 0.002 | 0.004 | 0.004 | 0.003 | 0.003 | 0.717 | 697 |
| B1_lgbm_velocity | 0.137 | 0.190 | 0.318 | 0.135 | 0.189 | 0.970 | 393 |
| B2_lgbm_graph | 0.266 | 0.314 | 0.766 | 0.198 | 0.277 | 0.975 | 239 |

Threshold for F1/precision/recall chosen on validation, applied unchanged to test. k = number of test positives.
