# 원본 이름 패턴 라벨을 사용한 소형 LLM 파인튜닝 계획과 구현 설명

최종 업데이트: 2026-10-08
프로젝트: `/home/yojun/NameClassfier`
학습 라벨 원본: `/home/yojun/NameClassfier/pcss.llm_names.json`

## 1. 현재 목표와 진행 상태

사용자가 직접 라벨링한 원본 JSON의 이름과 점수를 이용해, 새 이름 문자열에 대해 **한국어 작명·표기 패턴에 부합하는 정도**를 0~1의 점수로 출력하는 모델을 학습한다. 사용자는 원본의 `score`가 이 의미의 라벨이라고 확인했다. 원본 점수를 학습 목표로 신뢰하며 별도 주석 과정 없이 사용한다.

기본 모델은 `Qwen/Qwen3-0.6B-Base`다. 이름을 읽는 LLM에 숫자 하나를 계산하는 분류 헤드를 붙이고, LoRA와 분류 헤드를 학습한다. 출력은 `korean_name_pattern_score`이며 이름 문자열의 패턴 점수다. 현재 구현은 점수의 확률 보정을 하지 않았으므로 0.8이라는 출력이 통계적으로 검증된 확률 80%를 의미하지 않는다.

| 작업 | 현재 상태 |
| --- | --- |
| 원본 JSON의 구조·숫자 라벨 검사 | 완료 |
| `name` / `score` 필드를 학습 형식으로 연결 | 완료 |
| 결측·정규화 중복·충돌 처리 | 완료 |
| 원본 전체의 train / validation / test 분할 | 완료 |
| 전체 분할 자료의 tokenizer 길이 검사 | 완료 |
| uv 가상환경과 CUDA 패키지 설치 | 완료 |
| 두 GPU용 DDP 코드, 저장·추론·평가 코드 작성 | 완료 |
| 원본 전체 데이터 GPU 학습 | 3 epoch / 11,766 steps 완료 |
| 원본 전체 데이터 모델의 최종 test 평가 | 저장된 final 모델로 62,751건 평가 완료 |

이 문서는 위 원본 JSON으로 진행하는 현재 학습 경로를 설명한다. 이후 학습 결과는 실제 저장된 `run_config.json`과 평가 결과를 기준으로 판단한다.

## 2. 전체 흐름

```mermaid
flowchart TD
    A[pcss.llm_names.json의 name과 score] --> B[자료 검사와 정규화 그룹 생성]
    B --> C[null·라벨 충돌 제외와 중복 정리]
    C --> D[train / validation / test 분할]
    D --> E[train으로 Qwen3 + LoRA + 분류 헤드 학습]
    E --> F[epoch마다 validation 평가]
    F --> G[validation 성능이 가장 좋은 모델 저장]
    G --> H[test로 최종 평가]
    G --> I[새 이름의 패턴 점수 추론]
```

준비 스크립트는 원본에서 학습 자료를 만든다. 학습 스크립트는 준비된 train과 validation만 읽는다. test는 학습과 모델 선택이 끝난 뒤 별도 평가 스크립트에서 사용한다.

## 3. 원본 데이터와 필드 매핑

원본은 628,570개 레코드로 이루어진 JSON 배열이다. 학습에서 사용하는 필드는 다음 두 개다.

| 원본 필드 | 학습용 필드 | 역할 |
| --- | --- | --- |
| `name` | `text` | 모델이 읽는 이름 문자열 |
| `score` | `pattern_score` | 따라 학습할 0~1의 목표 점수 |

`_id`, `updated_at`, `created_at`, `second_refilter` 등의 필드는 모델 입력에 포함하지 않는다. 숫자 라벨을 0/1로 임의 변환하거나 다시 계산하지 않는다. JSONL로 변환할 때 필드명을 학습 코드의 공통 형식으로 맞춘다.

학습용 레코드는 다음 구조다. 예시 값은 형식 설명용이다.

```json
{"text": "이름 문자열", "pattern_score": 0.9, "group_id": "정규화한 문자열의 SHA-256"}
```

원본 SHA-256:

```text
4a3b1136efe394760d5154a8931ba6fc2f25f5f4e9642070ac29d5001403b8e3
```

해시는 준비 시점의 원본을 식별한다. 원본을 수정하면 같은 seed를 사용해도 분할과 결과가 달라질 수 있으므로 새 출력 경로로 다시 준비한다.

## 4. 결측, 중복과 라벨 충돌 처리

`src/common.py`가 입력을 읽고 다음 항목을 확인한다.

- 이름은 공백을 제외하고 비어 있지 않은 문자열이어야 한다.
- 점수는 유한한 0~1 숫자여야 한다. 문자열 숫자, boolean, 범위 밖 값은 오류다.
- `--skip-missing-scores` 옵션은 값이 `null`인 점수만 제외한다. 결측을 0으로 대체하지 않는다.

모델에 넣는 이름은 Unicode NFC와 공백 정리를 적용한다. 대소문자·하이픈·악센트 등은 유지한다. 중복 검사에서는 별도로 NFKC → casefold → 공백 정리를 적용하고 그 결과의 SHA-256을 그룹 ID로 쓴다.

같은 그룹에 같은 점수의 레코드가 여러 개 있으면 원본에서 먼저 나온 대표 하나를 사용한다. 같은 그룹의 점수가 다르면 이번 준비 명령의 `--conflict-policy exclude`에 따라 그룹 전체를 제외한다. 어느 쪽 점수를 임의로 정답으로 선택하거나 평균 내지 않는다. 제외한 자료는 `conflicts.jsonl`에 보관해 나중에 검수할 수 있다.

실제로 생성된 자료의 집계는 다음과 같다.

| 처리 단계 | 레코드 수 |
| --- | ---: |
| 원본 | 628,570 |
| `null` 점수 제외 | 87 |
| 정상 숫자 점수가 있는 레코드 | 628,483 |
| 라벨 충돌 109개 그룹의 레코드 제외 | 218 |
| 같은 점수의 추가 중복 제거 | 748 |
| 최종 사용 가능한 고유 그룹 | **627,517** |

합계는 `628,570 - 87 - 218 - 748 = 627,517`이다. 원본 파일을 변경하지 않고 학습용 파생 파일을 만든 결과다.

## 5. 데이터 분할과 평가 누수 방지

고유 그룹 ID를 정렬한 다음 seed 42로 섞는다. validation과 test에 각각 약 10%, 나머지 약 80%를 train에 배정한다. 현재 코드는 점수 구간별 층화를 수행하지 않는 그룹 무작위 분할이다.

| 분할 | 전체 수 | 낮음: 0~0.1 | 중간: 0.1 초과~0.9 미만 | 높음: 0.9~1 |
| --- | ---: | ---: | ---: | ---: |
| train | **502,015** | 472,616 | 9,258 | 20,141 |
| validation | **62,751** | 59,055 | 1,140 | 2,556 |
| test | **62,751** | 59,014 | 1,204 | 2,533 |

분할 전 중복을 정리하므로 같은 정규화 이름이 train과 validation/test에 동시에 들어가는 것을 막는다. 다만 서로 다른 철자나 이름 순서를 모두 같은 그룹으로 인식하는 것은 아니다. 이런 변형에 대한 완전한 평가 누수 방지를 보장하는 분할은 아니다.

train은 파라미터 업데이트에 사용한다. validation은 epoch별 성능 확인과 checkpoint 선택에 사용한다. test는 모델과 학습 설정 선택이 끝난 후 최종 결과를 측정하는 자료다. test 결과를 반복해서 보며 설정을 고르면 test도 사실상 모델 선택에 사용되므로 주의한다.

`manifest.json`에는 원본 경로와 해시, 필드 매핑, 제외 개수, seed, 분할별 개수와 파일 해시가 기록되어 있다.

## 6. 모델은 이름에서 어떻게 숫자를 계산하는가

### 6.1 Tokenizer

문자열을 tokenizer가 토큰 ID 배열로 바꾼다. 토큰은 글자·음절·단어와 반드시 일치하지 않는다. 같은 tokenizer와 옵션을 학습과 추론에 사용해야 한다.

현재는 이름 문자열만 넣고 chat template이나 설명 프롬프트를 붙이지 않는다. `add_special_tokens=False`로 처리한다. 최대 길이는 64 tokens이며 초과 입력을 조용히 자르지 않고 오류를 낸다.

전체 627,517건의 길이를 실제 tokenizer로 검사한 결과 최대 길이는 **19 tokens**였다. 64-token 초과 입력과 tokenizer 제어 토큰 입력은 없었다.

길이가 다른 입력을 한 배치로 처리하기 위해 오른쪽에 padding을 붙인다. 배치의 길이를 8의 배수로 맞추고 attention mask로 실제 입력과 padding을 구분한다.

### 6.2 Qwen3 기본 모델

`Qwen/Qwen3-0.6B-Base`는 사전학습된 약 6억 파라미터의 언어 모델이다. 처음부터 언어 모델을 새로 학습하는 것이 아니라 기존 가중치를 가져와 이 점수화 작업에 적응시킨다.

입력 토큰은 embedding과 Transformer 층들을 통과하면서 벡터 표현으로 바뀐다. decoder 구조에서 마지막 실제 토큰의 표현은 앞선 이름 토큰들의 정보를 반영할 수 있다. 분류 모델은 padding이 아닌 마지막 유효 토큰의 표현으로 이름 전체의 점수를 계산한다.

### 6.3 분류 헤드와 sigmoid

기존의 다음 토큰 생성용 출력을 사용하지 않고, 입력의 표현에서 숫자 하나를 계산하는 선형 분류 헤드를 붙인다. 코드에서는 `AutoModelForSequenceClassification(..., num_labels=1)`로 불러온다. 새 분류 헤드는 처음에는 무작위 초기화 상태다.

```text
이름 문자열
  → 토큰 ID
  → Qwen3의 벡터 표현
  → 선형 분류 헤드
  → 제한 없는 실수 z, 즉 logit
  → sigmoid(z)
  → 0~1의 패턴 점수 p
```

sigmoid는 다음 변환이다.

```text
p = 1 / (1 + exp(-z))
```

이 구조는 답변 텍스트를 생성할 필요 없이 한 번의 forward pass로 숫자를 얻는다. 분류 헤드를 사용해도 이름을 처리하는 backbone은 실제 LLM이다.

## 7. LoRA와 실제로 업데이트되는 가중치

Qwen3의 원래 가중치는 고정한다. attention의 `q_proj`, `k_proj`, `v_proj`, `o_proj`에 LoRA를 붙여 작은 보정 행렬을 학습하고, 새 분류 헤드 전체도 학습한다.

개념적으로 기존 행렬 W에 다음 보정을 더한다.

```text
W_effective = W_frozen + (alpha / rank) × B × A
```

rank가 작으면 A와 B가 큰 행렬 W보다 훨씬 적은 파라미터를 사용한다. 현재 rank는 16, alpha는 32다. LoRA dropout은 0.05다.

원래 Qwen3 전체의 optimizer 상태를 유지하지 않으므로 전체 파인튜닝보다 메모리를 줄일 수 있다. 다만 이름의 표현을 계산할 때는 Qwen3 층 전체를 통과하며, LoRA에 필요한 gradient를 계산할 때도 backbone 내부 계산이 필요하다.

분류 헤드 이름은 `score`다. PEFT의 `modules_to_save=["score"]` 설정으로 헤드를 학습하고 adapter와 함께 저장한다. LoRA만 저장하고 헤드를 누락하면 추론 시 학습 결과가 제대로 복원되지 않는다.

## 8. 목표 점수와 loss, 파라미터 업데이트

원본 `score`를 q, 모델 출력 점수를 p라고 하면 soft-label binary cross entropy를 사용한다.

```text
L = -q × log(p) - (1 - q) × log(1 - p)
```

q는 0이나 1뿐 아니라 0.4, 0.65, 0.95처럼 중간값일 수 있다. q=0.95인 이름에서 모델이 0.3을 출력하면 값을 높이는 방향으로 학습하고, q=0.05인 이름에서 0.8을 출력하면 낮추는 방향으로 학습한다.

실제 코드는 수치적으로 안정적인 `BCEWithLogitsLoss`를 사용한다. loss 계산에는 sigmoid를 따로 적용하지 않고 logit z를 넣으며 FP32로 계산한다. 평가·추론에서 보여주는 점수에 sigmoid를 적용한다.

분류 모델의 기본 단일 출력 loss는 회귀로 처리될 수 있으므로 `SoftBCETrainer`에서 목적함수를 명시적으로 바꿨다.

한 번의 업데이트 과정은 다음과 같다.

1. 배치의 이름들을 모델에 넣어 logit을 계산한다.
2. 목표 점수와 비교해 loss를 계산한다.
3. 역전파로 LoRA와 분류 헤드의 gradient를 계산한다.
4. 두 GPU의 gradient를 동기화한다.
5. AdamW optimizer가 학습 가능한 파라미터를 변경한다.
6. 다음 배치에서 같은 과정을 반복한다.

중간 목표 점수의 BCE는 예측이 목표와 일치해도 일반적으로 0이 되지 않는다. loss가 반드시 0까지 내려가야 좋은 모델인 것은 아니다. MAE와 점수 구간별 오차도 함께 확인한다.

## 9. GPU 두 장을 사용하는 DDP

`torchrun --nproc_per_node=2`가 프로세스 두 개를 띄운다. 각각 GPU 0과 GPU 1에 모델을 하나씩 올려 서로 다른 배치를 계산한다. gradient를 동기화해 같은 모델 상태를 유지한다.

```text
GPU 0: 이름 배치 A → loss와 gradient ┐
                                   ├→ gradient 동기화 → 동일한 파라미터 업데이트
GPU 1: 이름 배치 B → loss와 gradient ┘
```

DDP는 GPU 메모리를 하나로 합치는 방식이 아니다. 각 GPU에 모델이 들어가야 하며 `device_map="auto"`로 모델을 분산 배치하지 않는다. 두 GPU의 장점은 서로 다른 입력을 병렬 처리하는 것이다.

유효 배치 크기는 다음과 같다.

```text
effective batch = GPU 수 × GPU당 train batch × gradient accumulation
```

현재 전체 자료의 권장 시작 명령은 GPU당 batch 64, accumulation 1이므로 **2 × 64 × 1 = 128**이다.

accumulation을 2로 바꾸면 두 미니배치의 gradient를 모아 한 번 업데이트한다. GPU 메모리는 적게 사용하면서 큰 유효 배치를 흉내 낼 수 있지만, 한 번에 더 많은 데이터를 처리하는 것과 처리 속도가 같지는 않다.

DDP의 배치 정렬 때문에 마지막 배치에서 일부 입력이 반복될 수 있다. 데이터셋 크기가 배치 크기의 정확한 배수가 아닐 때 생기는 작은 차이이며 전체 step 수를 계산할 때 고려한다.

## 10. 현재 학습 설정

아래 표는 문서의 전체 데이터 실행 명령을 기준으로 한다. 별도 표기가 없는 항목은 코드 기본값이다.

| 항목 | 설정 |
| --- | --- |
| 기본 모델 | `Qwen/Qwen3-0.6B-Base` |
| 입력 | 이름 문자열만 사용 |
| 최대 입력 길이 | 64 tokens |
| GPU 수 | 2 |
| GPU당 train batch | 64, 실행 명령에서 지정 |
| GPU당 eval batch | 64 |
| gradient accumulation | 1, 실행 명령에서 지정 |
| 유효 배치 크기 | 128 |
| 최대 epoch | 3 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| optimizer | AdamW |
| learning rate | 0.0002 |
| warmup ratio | 전체 optimizer step의 3% |
| scheduler | cosine |
| weight decay | 0.01 |
| gradient clipping | 최대 norm 1.0 |
| 정밀도 | A100에서 auto → BF16, loss는 FP32 |
| attention | SDPA |
| gradient checkpointing | 기본 꺼짐 |
| DataLoader worker | GPU 프로세스당 2 |
| seed | 42 |
| 평가·checkpoint 저장 | epoch마다 |
| 최적 모델 선정 | validation soft BCE 최소 |
| early stopping | validation 개선 없는 평가가 2회 연속이면 중단 |

warmup은 시작 단계에서 learning rate를 서서히 올린다. 이후 cosine scheduler가 learning rate를 낮춘다. gradient clipping은 급격한 업데이트를 제한한다. 이 설정은 첫 전체 자료 실험의 시작값이며 최적 성능이 확인된 값은 아니다.

## 11. Epoch 3으로 충분한가

**3 epoch는 첫 전체 데이터 실험의 시작값으로 적절하다. 충분한지는 validation의 변화로 판단한다.** epoch는 데이터 전체를 몇 번 순회하는지를 뜻한다. 데이터가 작을 때와 클 때 같은 3 epoch는 계산량과 학습량이 크게 다르다.

train이 502,015건이고 유효 배치가 128이면 다음 규모다.

```text
epoch당 업데이트 ≈ ceil(502,015 / 128) = 3,922
3 epoch의 최대 업데이트 ≈ 11,766
데이터 노출 횟수 ≈ 502,015 × 3 = 1,506,045
```

마지막 배치 정렬과 early stopping에 따라 실제 처리 횟수는 조금 달라질 수 있다. 3 epoch만으로도 train 자료를 약 150만 번 처리하므로 단순히 epoch 숫자가 작다는 이유로 학습량이 부족하다고 볼 수 없다.

판단 기준은 다음과 같다.

| 관측 결과 | 해석과 다음 조치 |
| --- | --- |
| train과 validation 오차가 3 epoch까지 계속 감소 | 아직 개선 여지가 있다. 별도 실험에서 5~6 epoch를 비교할 수 있다. |
| train은 좋아지는데 validation은 나빠짐 | 과적합 가능성이 있다. 가장 좋은 이전 checkpoint를 쓰고 epoch를 무작정 늘리지 않는다. |
| train과 validation이 모두 거의 변하지 않음 | epoch보다 learning rate, LoRA 범위, 라벨 분포, 모델 용량 등을 먼저 점검한다. |
| 전체 MAE는 작지만 high/middle MAE가 큼 | 낮은 점수에 치우친 결과일 수 있다. 구간별 오류와 학습 전략을 검토한다. |

현재 구현은 마지막 epoch의 모델을 무조건 선택하지 않는다. validation soft BCE가 가장 낮은 checkpoint를 선택해 `final/`에 저장한다. 따라서 3 epoch를 실행해도 1 또는 2 epoch 시점의 가중치가 최종 모델일 수 있다.

epoch를 늘리는 비교는 새 출력 경로에서 처음부터 수행하면 비교가 명확하다. `--resume-from-checkpoint`는 중단된 동일 설정 학습을 재개하는 데 사용한다. 완료한 3-epoch 학습을 단순히 6-epoch로 바꿔 재개하면 기존 scheduler 상태와 새 총 step 수의 관계를 확인해야 하므로 첫 비교에서는 새 실행을 권장한다.

## 12. 평가 지표와 불균형 해석

train의 낮은 점수 구간은 472,616건으로 약 94.15%다. 높은 점수 구간은 20,141건, 중간 구간은 9,258건이다. 낮은 점수를 계속 출력하는 모델도 전체 평균 오차가 작게 보일 수 있다.

현재 코드는 자연 분포를 유지하고 가중치 없는 soft BCE로 학습한다. 양성 oversampling, class weight, focal loss는 적용하지 않았다. 원본 라벨을 따라 학습하는 첫 기준 결과를 얻은 다음, 필요할 때 validation에서 대안을 비교한다.

| 출력 지표 | 의미 |
| --- | --- |
| `loss`, `train_loss` | 학습 배치 또는 전체 학습에서 기록한 평균 BCE |
| `eval_soft_bce` | validation 예측과 라벨로 계산한 soft BCE, checkpoint 선택 기준 |
| `eval_mae` | 예측 점수와 목표 점수 차이의 절댓값 평균 |
| `eval_rmse` | 큰 점수 오차에 더 민감한 제곱평균 오차의 제곱근 |
| `eval_low_mae` | 낮은 목표 점수 구간의 MAE |
| `eval_middle_mae` | 중간 목표 점수 구간의 MAE |
| `eval_high_mae` | 높은 목표 점수 구간의 MAE |
| `grad_norm` | gradient 크기, clipping 이전 값이 출력될 수 있음 |
| `learning_rate` | 해당 step의 learning rate |
| `epoch` | 데이터 순회 진행도 |

MAE 0.04는 점수가 평균적으로 약 0.04 차이 났다는 뜻이다. 정확도 96%라는 뜻은 아니다. float32의 경계값 반올림 때문에 0.9가 중간 구간으로 들어가지 않도록 평가 마스크에 작은 허용 오차를 적용했다.

Trainer가 표시하는 `eval_loss`와 전체 예측으로 계산한 `eval_soft_bce`는 배치 평균·분산 평가 집계 방식 때문에 약간 다를 수 있다. checkpoint 선택에는 코드에서 지정한 `eval_soft_bce`를 일관되게 사용한다.

현재 결과는 원본 주석 점수를 재현하는 성능이다. 확률 보정, 명확한 이진 정답에 대한 PR-AUC·precision·recall, 임계값 선정은 별도 작업이며 구현 완료 항목에 포함하지 않는다.

## 13. uv 환경과 자원

가상환경 경로는 `/home/yojun/NameClassfier/.venv`다. 환경 구성 기준은 `pyproject.toml`과 `uv.lock`이다.

| 패키지·자원 | 확인된 구성 |
| --- | --- |
| Python | 3.11.13 |
| PyTorch | 2.8.0+cu126 |
| CUDA wheel | 12.6 |
| Transformers | 4.57.1 |
| PEFT | 0.17.1 |
| Accelerate | 1.10.1 |
| NumPy | 2.2.6 |
| safetensors | 0.6.2 |
| GPU | NVIDIA A100 80GB PCIe 두 장 |

의존성 검사와 학습 관련 클래스 import, 두 GPU의 CUDA 할당 및 BF16 지원 확인은 완료했다. GPU의 실제 여유 메모리는 다른 프로세스 사용량에 따라 변하므로 시작 시 `nvidia-smi`로 확인한다.

전체 데이터 batch 64/GPU 실행에서 rank 0 peak allocated VRAM 4.124GiB, 처리량 788.01 samples/s, 학습 시간 약 31.85분을 기록했다. VRAM 값은 PyTorch tensor 할당이며 GPU 전체 사용량이나 최소 요구량은 아니다. 자원 계획의 초기 권장치는 GPU당 여유 VRAM 8~12GB 이상, 시스템 RAM 32GB, 여유 디스크 10GB 이상이다. 이는 실측 최소 요구량이 아니다. batch·길이·worker 수·다른 프로세스에 따라 달라진다.

dataset을 GPU 프로세스마다 CPU 메모리에 보유하므로 GPU가 두 장이라고 CPU RAM 사용량이 한 프로세스와 같지는 않다. 라벨 없는 메타데이터는 tokenized dataset에 넣지 않고 토큰 ID와 mask·점수만 보관한다. 디스크에는 CUDA wheel, 기본 모델 캐시, 분할 파일, checkpoint가 저장되므로 여러 실험을 하면 여유 공간을 더 확보한다.

처리량은 GPU당 batch 64부터 측정한다. 메모리가 충분하면 128을 비교할 수 있다. batch를 바꾸면 유효 배치와 epoch당 optimizer step 수도 바뀌므로 실행 설정에 기록한다. 메모리가 부족하면 batch를 낮추거나 `--gradient-checkpointing`을 켠다. checkpointing은 activation 메모리를 줄이는 대신 계산을 반복해 속도가 느려질 수 있다.

실행 시간은 초당 학습 레코드 수를 측정한 뒤 다음으로 추정한다.

```text
시간 ≈ train_count × 실제 epoch / 초당 레코드 수
       + validation 평가 + checkpoint 저장 + 모델 로딩·전처리
```

## 14. 실행 명령

### 14.1 환경 복원

프로젝트 루트를 작업 디렉터리로 사용한다.

```bash
cd /home/yojun/NameClassfier
uv sync --locked
nvidia-smi
```

`uv run`으로 실행하면 별도 activate가 필요 없다. 일반 `python`, `torchrun`을 사용하려면 `source .venv/bin/activate`를 실행한다.

### 14.2 원본 자료 준비

아래 명령은 이미 실행되어 `data/pattern_splits_full/`이 생성되어 있다. 원본을 변경해 다시 준비할 때는 새 출력 폴더를 지정한다. 비어 있지 않은 폴더에는 덮어쓰지 않는다.

```bash
uv run python src/prepare_data.py \
  --input pcss.llm_names.json \
  --text-field name \
  --score-field score \
  --skip-missing-scores \
  --conflict-policy exclude \
  --output-dir data/pattern_splits_full
```

### 14.3 전체 데이터 학습

```bash
CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false \
uv run torchrun --standalone --nproc_per_node=2 src/train_classifier.py \
  --train-file data/pattern_splits_full/train.jsonl \
  --validation-file data/pattern_splits_full/validation.jsonl \
  --output-dir artifacts/qwen3-pattern-full \
  --batch-size 64 \
  --eval-batch-size 64 \
  --gradient-accumulation 1 \
  --epochs 3
```

이 명령은 Qwen3의 사전학습 가중치를 불러와 새 LoRA와 새 분류 헤드를 학습한다. 특정 과거 adapter를 초기값으로 사용하지 않는다.

### 14.4 중단된 실행 재개

동일한 명령에 아래 옵션을 추가한다. 숫자 N은 실제 checkpoint 폴더의 step 번호로 바꾼다.

```bash
--resume-from-checkpoint artifacts/qwen3-pattern-full/checkpoint-N
```

동일한 데이터·모델 revision·GPU 수·배치·epoch·학습 설정을 유지한다. 원본 데이터 또는 분할 파일을 바꾼 실행을 동일 checkpoint의 재개로 취급하지 않는다.

### 14.5 최종 test 평가

학습과 모델 선택이 끝난 뒤 실행한다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/evaluate.py \
  --model-dir artifacts/qwen3-pattern-full/final \
  --test-file data/pattern_splits_full/test.jsonl \
  --output-dir reports/pattern-full-test \
  --batch-size 64
```

평가 코드는 저장된 run 설정에 있는 train/validation 파일을 다시 확인한다. 해시가 바뀌지 않았는지 검사하고 test의 정규화 그룹과 겹치는지 확인한다. 따라서 모델을 저장한 뒤에도 해당 train/validation 파일을 보존하고 프로젝트 루트에서 실행한다.

### 14.6 새 이름의 점수 출력

```bash
uv run python src/predict.py \
  --model-dir artifacts/qwen3-pattern-full/final \
  --text '점수를 확인할 이름 문자열'
```

여러 문자열은 `--text`를 반복한다. CPU 추론은 `--device cpu`를 추가한다. 출력은 입력 문자열과 `korean_name_pattern_score`, `score_calibrated: false`를 포함한 JSON이다.

## 15. 저장 결과와 재현성

epoch마다 checkpoint를 저장하고 최대 2개를 유지하는 설정을 사용한다. Trainer가 best checkpoint 보존을 관리한다. 학습 종료 시 best 모델을 `artifacts/qwen3-pattern-full/final/`에 저장한다.

| 저장물 | 역할 |
| --- | --- |
| `adapter_model.safetensors` | LoRA 가중치와 학습한 분류 헤드 |
| `adapter_config.json` | LoRA 구성과 기본 모델 연결 정보 |
| tokenizer 관련 파일 | 학습과 같은 토큰화 복원 |
| `run_config.json` | 실제 base revision, 실행 옵션, 데이터 해시, 평가 결과, 메모리 정보 |
| 상위 output 폴더의 Trainer 상태와 checkpoint | 중단된 학습 재개 |

기본 Qwen3 가중치 전체를 final에 중복 저장하지 않는다. 추론 때 같은 base revision을 캐시 또는 Hugging Face에서 읽고 adapter와 분류 헤드를 결합한다. 기록된 revision을 사용할 수 없는 완전한 오프라인 환경이라면 해당 base weights도 별도로 보관해야 한다.

학습 기본 `--revision`은 `main`이며 실제 가져온 모델 commit은 저장한다. 앞으로 재학습할 때 동일한 가중치를 고정하려면 `--revision <기록된 commit SHA>`를 명시한다. seed와 버전 고정은 비교에 도움이 되지만 모든 GPU 연산의 완전한 비트 단위 재현성을 보장하는 설정은 아니다.

`peak_vram_gib_rank0`는 GPU 0의 PyTorch 최대 allocated 메모리다. 다른 프로세스, CUDA runtime, reserved 메모리까지 포함한 `nvidia-smi` 사용량과 다르다. 두 GPU 중 최대 사용량 전체를 기록한 수치도 아니다.

## 16. 필요한 파일과 정리 가능한 자료

현재 전체 데이터 흐름에서 보존할 파일은 다음과 같다.

```text
pcss.llm_names.json
pyproject.toml
uv.lock
.python-version
src/common.py
src/prepare_data.py
src/train_classifier.py
src/evaluate.py
src/predict.py
data/pattern_splits_full/train.jsonl
data/pattern_splits_full/validation.jsonl
data/pattern_splits_full/test.jsonl
data/pattern_splits_full/manifest.json
data/pattern_splits_full/conflicts.jsonl
artifacts/qwen3-pattern-full/        # 학습 후 생성
reports/pattern-full-test/          # 평가 후 생성
```

다음 세 파일은 현재 전체 원본 데이터 학습에서 읽지 않으므로 삭제해도 된다. 계획서 업데이트 과정에서 파일을 실제로 삭제하지는 않았다.

```text
data/pattern_annotation_template.jsonl
data/pattern_annotations_review.jsonl
data/pattern_labels.jsonl
```

현재 실행 명령에는 `data/pattern_splits_full/`을 지정해야 한다. 다른 분할 경로를 전달하면 그 경로의 자료를 학습한다. 위 세 파일 삭제와 전체 원본 데이터 학습 파일의 삭제는 구분해야 한다.

## 17. 전체 학습과 test 결과

2026-10-08 원본 전체 데이터로 두 A100에서 3 epoch 학습을 완료했다. validation soft BCE가 가장 낮은 epoch 3 / step 11,766을 최종 모델로 저장했다. 전체 validation MAE는 0.007992, 별도 test 62,751건의 MAE는 0.008180, RMSE는 0.042663이다.

중간 점수 구간의 test MAE는 0.193881이다. 이 구간은 test의 1.92%지만 총 절대오차의 45.48%를 차지하므로 전체 평균만으로 모델 품질을 판단하지 않는다. 중간 validation MAE는 epoch 2가 가장 낮았다. 후속 비교에서는 추가 epoch뿐 아니라 중간 구간의 가중치·sampling과 구간별 checkpoint 선택 기준을 검토한다.

학습은 재실행하지 않았으며 최종 저장물을 다시 불러와 test 평가를 수행했다. 상세 수치·오류 사례·자원 해석·재현 명령은 [결과 보고서](reports/FINETUNING_RESULTS.md)에, 시각화는 [PPT](presentations/NameClassifier_Finetuning_Overview.pptx)에 반영했다. 임계값 자동 판정, 실사용 표기 변화의 검증, 확률 보정은 후속 작업이다.

## 18. 후속 실험의 버전 관리

코드와 설정·데이터·결과는 [실험 관리 가이드](docs/EXPERIMENTS.md)에 따라 관리한다. 기존 전체 학습은 `experiments/runs/v001_baseline_20261008/`에 등록했다. 기존 파일 경로는 링크로 유지하므로 이전 실행 기록의 경로가 계속 유효하다.

새 실행은 `tools/experiments.py new --config ...`로 준비한다. 설정과 train/evaluate 코드·uv lock을 사본으로 저장하고 해시로 고정한다. `train --run ...`은 준비된 코드 사본으로 두 GPU DDP를 실행한다. 완료된 실행의 모델은 덮어쓰지 않으며, 동일 설정의 반복 실행도 새 ID를 사용한다. 평가마다 별도 ID와 출력 폴더를 사용한다.

데이터는 `data/versions/names-v001/`을 공유하고 `experiments/datasets/names-v001.json`에 분할 해시를 등록했다. 데이터가 바뀌면 새 버전으로 등록한다. 후속 결과에는 실행 ID와 데이터 버전을 포함하고 전체 MAE와 중간 MAE를 함께 비교한다. Git에는 작은 지표와 설정·코드·문서만 포함하고 데이터·가중치·checkpoint·대용량 예측·생성된 그래프와 발표 파일은 제외한다.

`v002_balanced_try01`은 v1 중간 구간 오류에 대응한 가중 BCE+MSE와 macro MAE 선택을 적용해 준비했다. 사용자가 학습·test 평가를 완료했다. v2는 중간 test MAE 0.118973으로 개선했으나 전체 MAE 0.011975로 악화했고 채택 상한은 미달했다. 실제 final은 4 epoch checkpoint다. [최신 비교 보고서](reports/FINETUNING_RESULTS.md)에 수치·목표 판정·후속 방향을 기록했다. [v1 설정](configs/experiments/v001_baseline.md)과 [v2 설정](configs/experiments/v002_balanced.md)에 상세 내용을 기록했다. 이전 epoch 비교 예시는 superseded로 보존했다. 기존 v001의 코드 사본은 등록 시점에 만든 것이므로 원래 학습 당시 코드와 정확히 같다고 보장하지 않는다. 새 실행부터는 학습 전에 기록한다.

## 참고 구현 문서

- [Qwen3 0.6B Base 모델 카드](https://huggingface.co/Qwen/Qwen3-0.6B-Base)
- [Transformers Qwen3 분류 모델 문서](https://huggingface.co/docs/transformers/en/model_doc/qwen3)
- [현재 고정 버전의 Trainer 문서](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)
- [PEFT LoRA 구성 문서](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora)
- [PyTorch torchrun 문서](https://docs.pytorch.org/docs/stable/elastic/run.html)

실제 구현과 측정 결과는 이 프로젝트의 소스 코드, `data/pattern_splits_full/manifest.json`, 저장된 `artifacts/qwen3-pattern-full/final/run_config.json`을 기준으로 한다.
