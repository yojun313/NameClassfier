# v002_balanced_try01 — 완료 결과

5 epoch 학습·test-001 평가를 완료했다. final은 validation macro MAE 기준 epoch 4 / checkpoint-15688이다.

- [실행 당시 고정 설정](EXPERIMENT.md)
- [v1·v2 분석 보고서](analysis/test-001/V1_V2_COMPARISON.md)
- [비교 분석 JSON](analysis/test-001/COMPARISON_ANALYSIS.json)
- [PPT, 15장](presentations/NameClassifier_V1_V2_Comparison.pptx)
- [PDF](presentations/NameClassifier_V1_V2_Comparison.pdf)

중간 test MAE는 38.6% 개선했지만 전체 MAE는 46.4% 악화했다. 중간·macro 목표는 달성했으나 전체·낮음·높음의 사전 상한은 미달이다. v1을 대체할 최종 모델 목표는 충족하지 못했다. 원래 실험 설정과 학습 코드 사본은 수정하지 않았다.

이번 분석에서는 새 학습·GPU 평가를 실행하지 않고 기존 test 예측과 학습 로그를 사용했다.
