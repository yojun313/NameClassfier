# 실험 비교

| run | status | dataset | epochs | seed | val_mae | val_middle_mae | val_macro_mae | evaluation | test_mae | test_middle_mae | test_high_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v001_baseline_20261008 | completed | names-v001 | 3 | 42 | 0.007992 | 0.191282 | 0.076081 | test-001 | 0.008180 | 0.193881 | 0.032214 |
| v002_balanced_try01 | completed | names-v001 | 5 | 42 | 0.012188 | 0.120126 | 0.057105 | test-001 | 0.011975 | 0.118973 | 0.040540 |
| v002_epoch5_try01 | superseded | names-v001 | 5 | 42 | — | — | — |  | — | — | — |

낮을수록 좋은 오차 지표입니다. 전체 MAE와 중간 구간 MAE를 함께 봅니다.

실험 선택은 validation을 사용하고 test 반복 관찰에 따른 선택 편향을 주의합니다.
