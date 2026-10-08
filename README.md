# 한국어 이름 표기 패턴 분류기

`Qwen/Qwen3-0.6B-Base`를 사용해 이름 문자열의 **한국어 작명·표기 패턴 적합도**를 학습한다. LLM의 hidden state에 단일 출력 분류 헤드를 붙이고 LoRA와 헤드를 학습한다. 출력은 sigmoid 점수이며 텍스트 생성은 수행하지 않는다. 개인의 국적·민족성을 판정하는 라벨은 이 학습 코드의 대상이 아니다.

프로젝트는 uv로 Python 3.11과 CUDA 12.6용 PyTorch 환경을 관리한다. 194건 파일럿 학습은 사용자가 실행해 완료했다. 현재는 사용자가 직접 주석한 `pcss.llm_names.json`의 `score`를 이름 문자열의 한국어 작명·표기 패턴 적합도 라벨로 사용한다.

## 실험 버전 관리 — 다음 학습부터 사용

코드·설정·데이터 버전과 결과를 실행별로 관리한다. 상세 안내는 [실험 관리 가이드](docs/EXPERIMENTS.md)를 참조한다.

- 현재 개발 코드: `src/`
- 실험 설정: `configs/experiments/v001_baseline.json`, `v002_balanced.json`
- 완료한 전체 실험: `experiments/runs/v001_baseline_20261008/`
- 다음 실행 예시: `v002_balanced_try01` (학습·test 완료; 중간 개선, 전체 오차 악화)
- 실행별 모델·test·보고서·PPT: `experiments/runs/<실행 ID>/` 아래 보관
- [실험 비교표](experiments/COMPARISON.md)

새 설정으로 실행을 준비하고, 출력된 ID로 학습한다.

```bash
uv run python tools/experiments.py new \
  --config configs/experiments/v002_balanced.json

uv run python tools/experiments.py train --run <출력된_실행_ID>
```

v2에서 사용한 학습 명령은 다음과 같다. 현재 완료된 실행이므로 재실행은 거부한다. 새 학습은 위 new 명령으로 새 ID를 만든다.

```bash
uv run python tools/experiments.py train --run v002_balanced_try01
```

`v002_balanced`는 v1의 중간 점수 오차에 대응해 낮음/중간/높음 가중치 1/20/3, BCE+MSE, macro MAE 선택을 적용한다. [v2 실험 설정](configs/experiments/v002_balanced.md)에 목적·수식·목표·실행 명령을 기록했다. 개선 폭은 실제 학습 후 판단한다. 이전 `v002_epoch5_try01`은 학습 없이 superseded로 보존했다. 수정된 코드나 설정으로 실험하려면 새 실행을 만들고, 준비한 실행의 사본을 수정하지 않는다. 기존 v001의 원본 모델과 지표는 보존했다. 예전 파일 경로는 심볼릭 링크로 연결했다.

학습 완료 후 실행별 평가와 비교:

```bash
uv run python tools/experiments.py evaluate \
  --run <실행_ID> --name test-001 --gpu 0
uv run python tools/experiments.py compare
```

`.gitignore`는 데이터·모델·checkpoint·전체 예측·로그·생성된 그림/PPT/PDF를 제외한다. 소스와 설정·lock 파일·데이터 manifest·실행 메타데이터·작은 지표 JSON·Markdown은 Git에 남긴다. 구조 변경 시 GPU 학습은 실행하지 않았다. 이후 사용자가 v2 학습·평가를 완료했다. 이번 결과 분석에서는 GPU 학습·평가를 재실행하지 않았다.

아래는 기존 직접 실행 방식과 구현 상세 기록이다. 새 실험은 위 관리 명령을 권장하며 이미 존재하는 출력 폴더에는 덮어쓰지 않는다.

## 최신 결과 — v1·v2 비교

v2는 5 epoch를 완료하고 validation macro MAE가 가장 낮은 **4 epoch checkpoint**를 final로 저장했다. 같은 test에서 중간 MAE는 0.193881→0.118973으로 약 38.6% 개선했고, 전체 MAE는 0.008180→0.011975로 약 46.4% 악화했다. 중간·macro 목표는 달성했지만 전체·낮음·높음 상한은 미달하여 v1을 대체하는 최종 모델 목표는 충족하지 못했다.

- [최신 분석 보고서](reports/FINETUNING_RESULTS.md)
- [학습 원리 + v1·v2 비교 PPT, 15장](presentations/NameClassifier_Finetuning_Overview.pptx)
- [PDF](presentations/NameClassifier_Finetuning_Overview.pdf)
- v1 자료는 `experiments/runs/v001_baseline_20261008/`에 그대로 보존했다.
- 기본 보고서·PPT 경로는 최신 비교 자료로 연결했다. 모델의 기존 v1 경로는 유지한다.
- v2 실행 당시 `EXPERIMENT.md`와 코드·설정 사본은 수정하지 않았다. 결과는 `analysis/test-001/`에 추가했다.

## 전체 원본 데이터로 학습하기

사용자가 `name`은 이름 문자열, `score`는 한국어 이름 표기 패턴의 적합도라고 확인한 원본 JSON을 사용한다. 이전 파일럿용 194건을 새로 주석할 필요 없이 다음 명령으로 원본 전체의 분할 자료를 만든다.

```bash
uv run python src/prepare_data.py \
  --input pcss.llm_names.json \
  --text-field name \
  --score-field score \
  --skip-missing-scores \
  --conflict-policy exclude \
  --output-dir data/pattern_splits_full
```

준비 결과가 이미 있는 출력 폴더에 이 명령을 다시 실행하면 덮어쓰기 방지를 위해 중단한다. 생성한 분할 파일이 있으면 바로 아래 학습 명령을 실행한다. `null` 라벨은 제외하고, 정규화한 이름 그룹의 점수가 충돌하면 해당 그룹 전체를 `conflicts.jsonl`로 격리한다. 같은 점수의 중복은 대표 표기 하나만 남긴다. 나머지 숫자 점수는 수정하지 않는다. 제외 개수, 원본 필드 매핑과 파일 해시는 `manifest.json`에 기록한다.

2026-10-08 분할 생성 완료: 원본 628,570건에서 null 87건, 충돌 109개 그룹의 218건, 같은 점수의 추가 중복 748건을 제외했다. train 502,015건, validation 62,751건, test 62,751건이다. 전체 627,517건을 파일럿의 동일 tokenizer로 점검한 최대 길이는 19 tokens이고, 64-token 초과 또는 제어 토큰 입력은 없었다. 전체 데이터 GPU 학습은 3 epoch 완료했고 최종 test 62,751건 평가도 완료했다. 전체 test MAE는 0.008180, 중간 구간 MAE는 0.193881이다. 상세 분석은 [결과 보고서](reports/FINETUNING_RESULTS.md)를 참조한다.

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

이 명령은 Qwen3 사전학습 가중치에서 새 LoRA와 분류 헤드를 학습한다. 작은 파일럿 결과를 이어서 학습하지 않는다. 두 A100 GPU의 메모리 여유가 있는 경우 GPU당 batch 64부터 시작할 수 있고, OOM이면 32로 낮춘다. 이전 파일럿은 GPU당 batch 8, GPU 0 peak allocated VRAM 약 1.62GiB였으며 전체 데이터 batch 64/GPU에서는 rank 0 peak allocated VRAM 4.124GiB와 학습 처리량 788.01 samples/s를 기록했다. 이 메모리 값은 GPU 전체 사용량이 아니다. GPU 메모리가 허용되면 batch 128도 비교할 수 있다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/evaluate.py \
  --model-dir artifacts/qwen3-pattern-full/final \
  --test-file data/pattern_splits_full/test.jsonl \
  --output-dir reports/pattern-full-test
```

전체 자료의 점수는 낮은 구간에 많이 몰려 있으므로 평균 오차와 함께 `high_mae`, `middle_mae`도 확인한다. 아래 절은 환경과 파일럿 데이터 형식에 대한 상세 설명이다.

2026-10-06 환경 설정 완료: `.venv`의 Python 3.11.13, PyTorch 2.8.0+cu126, Transformers 4.57.1, PEFT 0.17.1, Accelerate 1.10.1. `uv pip check`, 학습 관련 클래스 import, A100 80GB 두 장의 CUDA 할당 및 BF16 지원 확인을 통과했다. 이후 원본 전체 데이터로 두 GPU의 DDP 학습을 3 epoch 완료했다.

## 1. 환경 준비

Linux, NVIDIA GPU, 적절한 NVIDIA driver가 설치된 환경에서 프로젝트 루트를 기준으로 실행한다. `pyproject.toml`에서 PyTorch 2.8.0을 CUDA 12.6 전용 인덱스로 지정했고, `uv.lock`은 전체 의존성 버전을 고정한다. 드라이버에 맞는 wheel은 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 확인한다. 설치된 PyTorch가 CPU 전용이면 학습 코드가 중단된다.

```bash
uv sync --locked
source .venv/bin/activate
nvidia-smi
```

`.venv`를 활성화하면 아래 `python`, `torchrun` 명령을 그대로 실행할 수 있다. 활성화 없이 사용할 때는 `uv run python ...` 또는 `uv run torchrun ...`으로 실행한다. `requirements.txt`는 수동 설치용 목록이며 재현 가능한 uv 환경의 기준은 `pyproject.toml`과 `uv.lock`이다.

모델은 첫 실행 때 Hugging Face에서 다운로드된다. 별도의 외부 라벨링 API를 호출하지 않는다. 실제 base model revision은 학습 결과에 기록한다. 엄격하게 같은 base weights를 사용하려면 학습 시 `--revision <모델 커밋 SHA>`를 전달한다.

## 2. 데이터 계약

한국어 **이름 문자열의 언어적 패턴**을 검수한 자료를 JSON 배열 또는 JSONL로 준비한다. 레코드 형식은 다음과 같다.

```json
{"text": "주석한 이름 문자열", "pattern_score": 0.9}
```

- `text`: 비어 있지 않은 이름 문자열.
- `pattern_score`: 0~1의 숫자. 한국어 이름 패턴에 부합하는 정도를 동일한 주석 기준으로 부여한다.
- 애매해서 주석할 수 없는 레코드는 학습용 파일에서 제외하고 별도 보관한다.
- 원본 자료가 `name`, `score` 형식이면 문서 상단의 `--text-field name --score-field score` 옵션으로 준비한다. 분할 파일 내부에서는 `text`, `pattern_score` 형식으로 통일한다.

기존 파일에서 **이름 문자열만** 추출해 빈 주석 양식을 만드는 명령:

```bash
python src/export_annotation_template.py \
  --input pcss.llm_names.json \
  --output data/pattern_annotation_template.jsonl
```

생성된 `pattern_score: null`을 독립적인 이름 패턴 기준으로 주석하고, 사용할 자료를 `data/pattern_labels.jsonl`에 저장한다. 숫자 주석이 없는 레코드는 준비 단계에서 오류가 나며 조용히 0으로 바뀌지 않는다. 주석 양식 생성 명령 자체는 실행하지 않았다.

## 3. 그룹 분할

```bash
python src/prepare_data.py \
  --input data/pattern_labels.jsonl \
  --output-dir data/pattern_splits
```

출력은 `train.jsonl`, `validation.jsonl`, `test.jsonl`, `manifest.json`이다. NFKC·casefold·공백 정규화로 같은 그룹에 속하는 표기는 하나의 대표로 중복 제거한다. 라벨 충돌은 검수할 수 있도록 오류로 처리한다. 그룹을 seed 42로 섞어 기본 80/10/10 비율로 나누고 SHA-256과 구간별 개수를 기록한다. 현재 분할은 층화하지 않으므로 manifest에서 낮음·중간·높음 점수가 각 split에 충분한지 확인한다. 이 방식으로 잡히지 않는 철자 변형은 별도 검수가 필요하다.

## 4. GPU 두 장으로 학습

**환경 설치만으로 학습 파일이 생성되지는 않는다.** 2절의 숫자 라벨이 있는 자료 준비와 3절의 분할을 먼저 완료해야 한다. `data/pattern_splits/train.jsonl` 또는 `validation.jsonl`이 없으면 학습을 시작할 수 없다. `ChildFailedError`와 함께 `FileNotFoundError`가 나온다면 GPU 오류가 아니라 입력 파일 누락 여부를 먼저 확인한다.

```bash
CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false \
torchrun --standalone --nproc_per_node=2 src/train_classifier.py \
  --train-file data/pattern_splits/train.jsonl \
  --validation-file data/pattern_splits/validation.jsonl \
  --output-dir artifacts/qwen3-pattern \
  --batch-size 32 \
  --eval-batch-size 64 \
  --gradient-accumulation 2 \
  --epochs 3
```

`torchrun`은 GPU마다 프로세스 하나를 실행한다. Hugging Face Trainer가 배치를 분배하고 DDP로 gradient를 동기화한다. `device_map="auto"`를 사용하지 않으며 각 GPU에 모델을 복제한다. 실제 배치 크기는 `GPU 수 × GPU당 배치 × accumulation`이므로 위 설정은 **2 × 32 × 2 = 128**이다. 서로 다른 배치를 병렬 처리하므로 두 GPU를 사용할 수 있지만 GPU 사용률 100%나 두 배 속도를 보장하지 않는다. [PyTorch torchrun 문서](https://docs.pytorch.org/docs/stable/elastic/run.html), [Trainer 4.57.1 문서](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)

설정은 LoRA rank 16, alpha 32, dropout 0.05, attention의 q/k/v/o projection, learning rate 2e-4, warmup 3%, cosine scheduler다. 분류 헤드 `score`도 학습·저장한다. 손실 함수는 FP32 `BCEWithLogitsLoss`로 soft labels를 직접 학습한다. Trainer의 기본 단일 출력 회귀 loss를 사용하지 않는다. [PEFT LoRA 문서](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora)

모든 visible GPU가 Ampere 이상이면 기본 BF16을 사용하고 그렇지 않으면 FP16 autocast를 선택한다. `--precision bf16|fp16|fp32`로 직접 선택할 수 있다. FP16 경로는 GradScaler 호환을 위해 기본 가중치를 FP32로 불러오므로 BF16보다 메모리를 더 쓸 수 있다.

최대 길이는 64 tokens다. 입력을 조용히 자르지 않고 초과하면 오류를 내므로 필요한 경우 `--max-length 128`을 지정한다. 긴 context나 chat template은 사용하지 않는다.

### 메모리와 처리량 조정

아래는 **BF16, 이름 입력 최대 64 tokens, LoRA, SDPA**를 가정한 보수적인 시작 설정이다. 실측값이 아니며 실제 GPU·이름 길이·패키지·배치 구성에 따라 달라진다.

| GPU당 VRAM | GPU당 train batch 시작값 | accumulation | 추가 설정 |
| --- | ---: | ---: | --- |
| 6~8GB | 8~16 | 4~8 | `--gradient-checkpointing`, eval batch 16 |
| 8~12GB | 16~32 | 2~4 | OOM이면 checkpointing, eval batch 32 |
| 16~24GB | 64 | 1 | eval batch 64부터 시작 |

**권장 초기 자원은 GPU 2장 각각 8~12GB 이상, 시스템 RAM 32GB, 여유 디스크 10GB 이상**이다. 작은 데이터는 RAM 16GB에서도 가능할 수 있다. 수십만 레코드에서는 GPU 프로세스별로 tokenized dataset을 보유하고 worker 메모리도 사용하므로 32GB를 권장한다. 입력 원본, 여러 실험 결과를 보관하면 디스크를 더 확보한다.

0.6B BF16 가중치 저장량만 약 1.2GB이며 adapter·헤드·activation·CUDA runtime은 추가다. DDP는 VRAM 두 장을 합치지 않는다. PCIe로 동기화할 수 있어 NVLink는 필수가 아니다. 모델과 입력이 작은 편이라 CPU 데이터 처리나 GPU간 통신이 속도를 제한할 수 있다.

처리량을 높이려면 GPU 메모리가 허용되는 범위에서 `--batch-size`를 먼저 올리고 accumulation을 내린다. checkpointing은 메모리를 줄이는 대신 계산량을 늘리므로 기본적으로 꺼져 있다. `--workers`는 프로세스당 개수이며 기본 2, RAM 부족 시 0으로 낮춘다. 예를 들어 8GB에서 보수적으로 시작하려면 위 명령의 옵션을 다음으로 바꾼다.

```bash
--batch-size 8 --eval-batch-size 16 --gradient-accumulation 8 \
--gradient-checkpointing --workers 0
```

epoch마다 validation과 checkpoint 저장을 수행하고 validation soft BCE가 가장 작은 모델을 선택한다. 최소한 학습 시작 전에 train/validation의 정규화 그룹 중복도 검사한다. train examples가 두 GPU의 한 배치를 구성할 만큼 충분해야 한다.

### 중단 후 재개

동일한 학습 명령과 output directory를 사용하면서 다음 옵션을 추가한다. checkpoint 번호는 실제 폴더명으로 바꾼다.

```bash
--resume-from-checkpoint artifacts/qwen3-pattern/checkpoint-실제번호
```

새 학습은 비어 있지 않은 output directory를 덮어쓰지 않는다. 재개 시 데이터·모델 revision·GPU 수·배치와 기타 설정은 동일하게 유지한다.

## 5. 저장물, 추론, 최종 평가

최종 결과는 `artifacts/qwen3-pattern/final/`에 저장된다.

- LoRA adapter와 학습한 분류 헤드.
- tokenizer 파일.
- `run_config.json`: base revision, 데이터 해시, 하이퍼파라미터, validation 결과, rank 0의 peak allocated VRAM 등.

기본 모델 전체를 중복 저장하지 않는다. 추론 때 기록된 base revision을 다운로드 또는 캐시에서 불러와 adapter와 헤드를 결합한다. peak allocated VRAM은 rank 0의 PyTorch 할당량이며 `nvidia-smi`의 프로세스 메모리와 같지 않다.

한 번의 forward pass로 문자열의 이름 패턴 점수를 출력하는 명령:

```bash
python src/predict.py \
  --model-dir artifacts/qwen3-pattern/final \
  --text '평가할 이름 문자열'
```

`--text`를 반복하면 여러 문자열을 한 배치에서 처리한다. CPU 추론은 `--device cpu`로 선택한다. 출력 필드는 `korean_name_pattern_score`이고 아직 확률 보정을 하지 않았으므로 `score_calibrated`는 false다. 사람의 국적 확률을 의미하지 않는다.

모델 선택 이후에만 보관한 test split을 평가한다.

```bash
CUDA_VISIBLE_DEVICES=0 python src/evaluate.py \
  --model-dir artifacts/qwen3-pattern/final \
  --test-file data/pattern_splits/test.jsonl \
  --output-dir reports/pattern-test
```

평가 코드는 원래 train/validation 파일의 해시와 test 그룹 중복을 확인한다. 따라서 원래 split 파일을 보존하고 프로젝트 루트에서 실행한다. `reports/pattern-test/metrics.json`에 MAE, RMSE, soft BCE, 점수 구간별 오차를 기록한다. 이 지표는 주석 점수 재현 정도이며 독립적인 확률 보정 지표와 구분한다. 별도 보정은 아직 구현하지 않았다.

조사와 전체 실험 계획은 [FINETUNING_PLAN.md](FINETUNING_PLAN.md)에 정리되어 있다.
