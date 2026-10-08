# v1 실험 설정 — 전체 데이터 기준 모델

작성: 2026-10-08, 완료한 실행을 사후 정리한 문서.

## 실행 식별

- 실행 ID: `v001_baseline_20261008`
- 상태: 학습 및 별도 test 평가 완료.
- 설정: `configs/experiments/v001_baseline.json`은 재현용으로 실제로 사용된 기본 모델 revision과 BF16을 명시한다.
- 실제 실행 인자: 실행 폴더 `config.json`과 `model_metadata.json`에는 원래 요청한 `revision=main`, `precision=auto`를 보관했다. 실제 모델 revision은 아래 SHA이고 정밀도는 BF16이었다.
- 데이터: `names-v001`, 사용자가 직접 주석한 이름 문자열의 한국어 작명·표기 패턴 점수.
- 기존 별도 주석은 사용하지 않았다. 숫자 라벨을 재계산하지 않았다.

## 데이터

| 항목 | 값 |
|---|---:|
| 원본 | 628,570건 |
| 최종 고유 문자열 | 627,517건 |
| train | 502,015건 |
| validation | 62,751건 |
| test | 62,751건 |
| train 낮음 / 중간 / 높음 | 472,616 / 9,258 / 20,141건 |

구간: 낮음 q≤0.1, 중간 0.1<q<0.9, 높음 q≥0.9. 결측 87건, 충돌 218건, 추가 중복 748건을 제외했다. 정규화 그룹이 분할 사이에 겹치지 않도록 처리했고 seed 42의 무작위 분할을 사용했다. 해시는 `dataset.json`과 `dataset_manifest.json`에 기록했다.

## 모델과 학습

| 설정 | v1 |
|---|---|
| 기본 모델 | Qwen/Qwen3-0.6B-Base |
| resolved revision | da87bfb608c14b7cf20ba1ce41287e8de496c0cd |
| 초기화 | 기본 Qwen3에서 새 LoRA·scalar head 학습 |
| LoRA | q/k/v/o, rank 16, alpha 32, dropout 0.05 |
| head | hidden state → logit 1개 → sigmoid 점수 |
| 손실 | 모든 샘플의 비가중 soft BCE |
| 학습률 | 0.0002 |
| optimizer | AdamW, weight decay 0.01 |
| scheduler | warmup 3%, cosine decay |
| gradient clipping | 1.0 |
| GPU | A100 80GB 2장, DDP |
| 정밀도 | BF16, 손실 FP32 |
| GPU당 batch / accumulation | 64 / 1; 전역 batch 128 |
| 최대 길이 | 64 tokens; 자료 관측 최대 19 |
| epoch | 3, 총 11,766 steps |
| 평가·저장 | 매 epoch, checkpoint 최대 2개 |
| best 선택 | validation soft BCE 최소 |
| early stopping | 개선 없는 평가 2회 연속 |
| seed / workers | 42 / GPU 프로세스당 2 |

목표 손실: `L = mean(BCE(sigmoid(z), q))`. soft label은 0/1로 바꾸지 않는다. 출력은 사용자 패턴 점수의 재현값이며 확률 보정은 하지 않았다.

## 결과와 v2 설계의 근거

| validation epoch | 전체 MAE | 중간 MAE | soft BCE |
|---:|---:|---:|---:|
| 1 | 0.010328 | 0.215378 | 0.029248 |
| 2 | 0.008939 | 0.187942 | 0.026926 |
| 3, 선택됨 | 0.007992 | 0.191282 | 0.026869 |

| 최종 test 구간 | MAE |
|---|---:|
| 전체 | 0.008180 |
| 낮음 | 0.003359 |
| 중간 | 0.193881 |
| 높음 | 0.032214 |

전체 test RMSE 0.042663, soft BCE 0.027641. 중간 구간은 test의 1.92%인데 총 절대오차의 45.48%를 차지하고 평균 예측−라벨 차이는 −0.102537이다. 전체 평균으로 선택한 checkpoint가 중간 구간 최적 checkpoint와 같지 않았다. 이 결과를 바탕으로 v2에서 학습 비중과 선택 지표를 바꾼다. 단순히 epoch를 늘리는 것으로 개선을 보장하지 않는다.

## 자원 실측

- Trainer 학습 시간: 31.85분.
- rank 0 peak allocated VRAM: 4.124GiB. CUDA context·reserved memory·다른 프로세스·rank 1 peak를 포함한 전체 VRAM이 아니다.
- 저장한 adapter+head: 4,588,544 parameters, 파일 17.53MiB.

## 산출물과 기록 한계

실행 폴더: `experiments/runs/v001_baseline_20261008/`.

- 모델: `model/final/`
- 실제 인자와 학습 수치: `model_metadata.json`, `training_metrics.json`
- test: `evaluation/test-001/metrics.json`
- 상세 보고서: `analysis/FINETUNING_RESULTS.md`
- 발표: `presentations/NameClassifier_Finetuning_Overview.pptx`

이 실행의 코드 사본은 결과 등록 시점에 만들어졌으므로 원래 학습 당시 코드와 정확히 동일하다고 보장하지 않는다. 모델·trainer_state·기존 run_config는 변경하지 않았다. 설정 문서를 사후에 추가한 사실도 남긴다. v1은 재학습하지 않는다.
