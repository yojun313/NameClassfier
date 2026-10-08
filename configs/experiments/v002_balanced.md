# v2 실험 설정 — 중간 패턴 점수 개선

작성: 2026-10-08. 실행 준비만 수행하며 GPU 학습은 사용자가 시작한다.

## 1. 식별과 목표

- 실험: `v002_balanced`
- 실행: `v002_balanced_try01`
- 설정: `configs/experiments/v002_balanced.json`
- 기준: 완료된 `v001_baseline_20261008`.
- 데이터: `names-v001`; v1과 같은 train/validation/test, 같은 사용자 숫자 라벨.
- 원래 준비만 했던 `v002_epoch5_try01`은 `superseded`로 표시한다. 이번 v2 명령에는 사용하지 않는다.

**목표는 중간 점수 구간의 오차를 크게 줄이면서 낮음·높음 구간의 성능을 유지하는 것이다.** v1 전체 MAE는 이미 낮아 개선 폭을 전체 평균 하나로 판단하기 어렵다. 실제 성능 향상은 보장할 수 없으며 아래 사전 목표로 확인한다.

## 2. v1 결과에서 발견한 문제

- v1 최종 validation 중간 MAE: 0.191282. epoch 2에서는 0.187942로 더 낮았다.
- v1 test 중간 MAE: 0.193881, 중간 평균 편향 −0.102537.
- train 중간 구간 비중: 약 1.84%. test 중간 구간은 약 1.92%지만 총 절대오차의 45.48%를 차지했다.
- v1 전체 BCE 중심의 학습·선택은 낮은 점수의 대다수 샘플에 크게 영향을 받는다.

불균형이 오차의 원인이라는 것은 검토할 가설이다. 가중 학습과 기존 학습을 실제로 비교해야 한다. 사용자 라벨을 수정하거나 test를 학습에 넣지 않는다.

## 3. v1 대비 변경점

| 항목 | v1 | 이번 v2 | 의도 |
|---|---|---|---|
| train 구간 손실 가중치 | 낮음/중간/높음 = 1/1/1 | 1/20/3 | 적은 중간·높음 구간의 gradient 비중 확대 |
| 손실 | soft BCE | 가중 (soft BCE + 1.0 × MSE) | 이진 양끝뿐 아니라 사용자 연속 점수 차이를 줄임 |
| checkpoint 선택 | validation soft BCE | validation macro MAE | 세 점수 구간을 동등하게 평가 |
| 시작 학습률 | 0.0002 | 0.0001 | 가중 gradient에서 업데이트를 완만하게 함 |
| 최대 epoch | 3 | 5 | 바뀐 목적함수에 추가 학습 기회 제공 |
| early stopping | patience 2 | patience 2, 지표는 macro MAE | 구간 평균 개선이 멈추면 조기 종료 |

여러 변경을 함께 적용하는 개선 후보 실험이다. 성공하더라도 어떤 변경이 주효했는지 단독으로 입증하지는 않는다. 이후 가중치만/MSE만/선택 지표만 바꾸는 ablation으로 확인할 수 있다.

## 4. 손실의 정확한 정의

입력의 사용자 점수 q, 모델 logit z, 예측 p=sigmoid(z)라 하자.

```text
w(q) = 1   if q <= 0.1
       20  if 0.1 < q < 0.9
       3   if q >= 0.9

BCE(z,q) = softplus(z) - q*z
MSE(p,q) = (p-q)^2

L_train = mean_batch[ w(q) * (BCE(z,q) + 1.0*MSE(p,q)) ] / mean_train[w(q)]
```

`mean_train[w] = (472616×1 + 9258×20 + 20141×3) / 502015 = 1.43063255`。

정규화 분모는 train 전체의 고정 평균이다. 미니배치마다 바뀌는 가중치 합으로 나누지 않아 DDP와 accumulation에서 같은 목적함수를 유지한다. BCE는 FP32의 안정적인 logits 연산을 사용한다. MSE도 FP32 점수로 계산한다.

가중치에 따른 train 목적함수의 구간 비중은 낮음 약 65.81%, 중간 25.78%, 높음 8.41%다. 이는 표본 수×가중치의 비중이며 실제 gradient 크기·오차 기여도와 같은 것은 아니다. 데이터 자체를 복제하거나 양쪽 라벨을 변경하지 않는다.

**validation/test 손실은 가중치와 MSE를 적용하지 않은 원래 soft BCE다.** MAE·RMSE·구간별 MAE도 원래 분포로 계산하므로 v1과 비교할 수 있다. 다만 출력된 train loss는 v1과 다른 목적함수라 숫자를 직접 비교하지 않는다.

## 5. checkpoint 선택

```text
validation macro MAE = (low_mae + middle_mae + high_mae) / 3
```

세 구간이 모두 존재하는 같은 validation 자료를 사용한다. test 성능으로 모델이나 가중치를 선택하지 않는다. 매 epoch 평가·저장하고 macro MAE가 가장 낮은 checkpoint를 `model/final/`에 저장한다. patience 2라 실제 학습은 5 epoch보다 일찍 끝날 수 있다. 가장 낮은 macro MAE가 전체 MAE의 최적점을 보장하지 않으므로 아래 전체 오차 기준도 보고 채택 여부를 결정한다.

## 6. 고정하는 설정

| 설정 | v2 |
|---|---|
| 기본 모델 | Qwen/Qwen3-0.6B-Base |
| revision | da87bfb608c14b7cf20ba1ce41287e8de496c0cd |
| 초기화 | 같은 기본 모델에서 새 LoRA·head 학습; v1 adapter를 이어 학습하지 않음 |
| LoRA | q/k/v/o, rank 16, alpha 32, dropout 0.05 |
| 출력 | scalar head → sigmoid, 패턴 점수 |
| GPU / DDP | 물리 GPU 0,1 / 프로세스 2개 |
| 정밀도 | BF16, 손실 FP32 |
| batch | GPU당 64, accumulation 1, 전역 128 |
| optimizer / clipping | AdamW, weight decay 0.01, max grad norm 1.0 |
| scheduler | warmup 3%, cosine |
| max length | 64 tokens |
| seed / workers | 42 / 프로세스당 2 |
| 최대 실행량 | epoch당 약 3,922 steps, 5 epoch면 19,610 steps |
| checkpoint 보관 | 최대 2개 + final |

동일 기본 모델·자료·seed를 유지하지만 목적함수·scheduler 길이 등 변경에 따라 학습 경로는 달라진다. 단일 seed의 결과이며 통계적으로 확증된 여러 회 반복 실험은 아니다.

## 7. 사전 성공 목표와 채택 판단

다음 숫자는 예상 실측 결과가 아닌 **실행 전에 정한 목표**다.

| validation 기준 | v1 최종값 | v2 목표 |
|---|---:|---:|
| 중간 MAE | 0.191282 | ≤ 0.140000, 약 26.8% 이상 감소 |
| macro MAE | 약 0.076081 | ≤ 0.060000 |
| 전체 MAE | 0.007992 | ≤ 0.009000 |
| 낮음 MAE | 0.003345 | ≤ 0.004500 |
| 높음 MAE | 0.033615 | ≤ 0.035000 |

중간 점수를 개선하면서 전체 오차를 크게 악화시키지 않는 것을 목표로 한다. 전체 MAE 0.009 목표는 v1보다 약간의 악화를 허용하는 상한이며, **모든 지표에서 v1을 능가하겠다는 약속이 아니다.** 엄격하게 전체 MAE까지 개선해야 한다면 v1의 0.007992 이하 여부를 별도로 확인한다.

validation 목표를 만족하는지 먼저 판단한다. 최종 test에서도 중간 MAE가 v1의 0.193881 대비 적어도 약 25% 낮아진 ≤0.145 수준이고 전체 MAE가 ≤0.009인지 확인한다. 목표 미달이면 “크게 개선됐다”고 결론 내리지 않는다. 이를 만족해도 test를 이미 보고 실험 방향을 정했으므로 최종 외부 확증은 새 holdout이 필요하다.

## 8. 자원 예상

- 기존 v1과 모델 크기·LoRA·batch·길이가 같아 VRAM은 비슷할 것으로 예상한다. 가중치/MSE tensor 추가는 작다.
- GPU당 여유 VRAM 8~12GB 이상을 계획한다. v1의 rank 0 peak allocated 실측 4.124GiB는 GPU 전체 사용량·최소 요구량이 아니다.
- v1 3 epoch 약 31.85분을 단순 환산하면 5 epoch는 약 53분. 다른 GPU 프로세스·가중 손실 연산·평가·조기 종료에 따라 달라진다.
- 시스템 RAM 여유 32GB, 디스크 여유 10GB 이상을 계획한다. 새 설정으로 측정한 RAM/VRAM 값은 아직 없다.

## 9. 직접 실행 명령

프로젝트 루트에서, 이미 준비된 코드·설정 사본으로 학습한다.

```bash
cd /home/yojun/NameClassfier
uv run --locked python tools/experiments.py train --run v002_balanced_try01
```

명령이 `CUDA_VISIBLE_DEVICES=0,1`과 `torchrun --nproc_per_node=2`를 설정한다. 별도로 코드 복사나 환경 활성화를 할 필요 없다. 실행 폴더의 `source/src/train_classifier.py`를 사용한다.

학습 종료 뒤 별도 test 평가:

```bash
uv run --locked python tools/experiments.py evaluate \
  --run v002_balanced_try01 --name test-001 --gpu 0 --batch-size 64

uv run --locked python tools/experiments.py compare
```

평가·보고서·PPT:

```bash
uv run --locked --group reporting python tools/analyze_finetuning_results.py \
  --run v002_balanced_try01 --evaluation test-001

uv run --locked --group reporting python tools/render_experiment_report.py \
  --run v002_balanced_try01 --evaluation test-001 --pptx
```

## 10. 산출물과 실행 상태

실행 폴더: `experiments/runs/v002_balanced_try01/`。

- `EXPERIMENT.md`: 이 문서의 고정 사본.
- `config.json`: 실제 설정.
- `source/src/train_classifier.py`: 가중 손실과 macro 선택 코드 사본.
- `input_manifest.json`: 실행 입력들의 해시.
- `logs/`: 터미널 출력 사본.
- `model/final/`: 가장 낮은 validation macro MAE의 모델.
- `model_metadata.json`: 목적함수·정규화·구간 수·선택 지표·수치.
- `evaluation/test-001/`, `analysis/test-001/`, `presentations/`: 평가 이후 생성.

이번 준비에서는 학습·평가를 실행하지 않았다. 코드 실행 테스트도 별도로 수행하지 않았다. 설정을 바꾸고 싶다면 준비된 실행 사본을 수정하지 말고 새 설정과 새 실행을 만든다.
