# 실험 버전 관리와 실행 가이드

## 1. 버전의 의미

- **코드 버전**: Git commit + 실행 직전에 복사한 `source/`의 SHA256. 커밋하지 않은 수정도 해당 실행의 사본에 포함된다.
- **설정 버전**: `configs/experiments/v001_baseline.json`, `v002_epoch5.json` 등. 설명과 하이퍼파라미터를 함께 기록한다.
- **데이터 버전**: `names-v001`처럼 독립 관리한다. 같은 데이터 버전에서는 train/validation/test의 경로와 해시를 유지한다.
- **실행 ID**: `v002_epoch5_20261008_153000` 등. 같은 설정을 여러 번 돌려도 실행 ID는 다르게 한다.
- **평가 ID**: 한 실행 아래 `test-001`, `test-002` 등. 재평가는 새 폴더에 저장한다.

`train_v1.py`, `train_v2.py`를 수동으로 계속 복사하는 방식 대신 현재 코드 `src/train_classifier.py`를 관리한다. 실험을 준비하면 같은 이름의 설정 `.md`가 `EXPERIMENT.md`로 복사된다. 설정 문서가 없으면 설정 JSON과 설명·명령으로 문서를 자동 생성한다. 해당 시점의 코드가 자동으로 복사되고, 학습은 그 사본을 실행한다. 실행을 준비한 뒤 현재 코드를 고쳐도 이미 준비한 실행의 코드에는 반영되지 않는다. 수정된 코드로 학습하려면 새 실행을 만든다.

## 2. 폴더 구조

```text
NameClassfier/
├── src/                              # 현재 개발 코드
├── tools/
│   ├── experiments.py                # 실행 준비 / 학습 / 평가 / 비교
│   ├── analyze_finetuning_results.py  # 실행별 통계·차트 생성
│   └── render_experiment_report.py    # 실행별 Markdown·결과 PPT 생성
├── configs/experiments/
│   ├── v001_baseline.json
│   └── v002_balanced.json             # 중간 점수 개선 설정
├── data/
│   ├── raw/names-v001.json            # 원본, Git 제외
│   └── versions/names-v001/           # 기존 전체 분할
│       ├── manifest.json             # Git 보관
│       └── {train,validation,test}.jsonl
├── experiments/
│   ├── datasets/names-v001.json       # split 해시·행 수·위치 등록
│   ├── COMPARISON.md                  # 실험 비교표
│   ├── comparison.json
│   └── runs/<실행 ID>/
│       ├── config.json               # 해당 실행의 고정 설정
│       ├── dataset.json              # 해당 실행의 데이터 해시
│       ├── dataset_manifest.json
│       ├── run.json                  # 상태·실행 명령·평가 목록
│       ├── environment.json          # Python·패키지·GPU·Git 상태
│       ├── source_manifest.json      # 복사한 코드 파일의 해시
│       ├── input_manifest.json       # 코드·설정·데이터 메타데이터 해시
│       ├── source/{src,tools}/       # 실제 실행에 사용할 코드 사본
│       ├── source/{pyproject.toml,uv.lock,.python-version}
│       ├── model_metadata.json       # 모델 revision·설정·지표의 작은 사본
│       ├── training_metrics.json     # Git에 남는 학습·validation 수치
│       ├── logs/                     # stdout/stderr, Git 제외
│       ├── model/                    # checkpoint·final, Git 제외
│       ├── evaluation/<평가 ID>/
│       │   ├── evaluation.json
│       │   ├── metrics.json
│       │   └── predictions.jsonl     # 대용량, Git 제외
│       ├── analysis/<평가 ID>/
│       │   ├── RESULTS_ANALYSIS.json
│       │   ├── RESULTS.md
│       │   └── figures/              # 재생성 가능, Git 제외
│       └── presentations/            # PPT·PDF, Git 제외
├── pyproject.toml
└── uv.lock
```

실험마다 데이터와 기본 모델 전체를 복사하지 않는다. 데이터는 공유하고 해시로 식별하며, 모델은 기존 Hugging Face 캐시를 사용한다. 실행 폴더마다 LoRA·헤드·checkpoint를 보관한다. DDP 방식과 기존 손실·모델 구성은 유지된다.

## 3. 기존 결과는 어디에 있나?

완료된 첫 전체 실험은 `experiments/runs/v001_baseline_20261008/`로 이동해 등록했다.

- 최종 모델: `model/final/`
- 기존 test: `evaluation/test-001/`
- 상세 보고서: `analysis/FINETUNING_RESULTS.md`
- 기존 발표: `presentations/NameClassifier_Finetuning_Overview.pptx`

기존 학습 당시의 정확한 코드 사본은 기록되지 않았으므로, 이 실행의 `source/`는 **등록 시점의 코드 사본**이다. `run.json`에 이 한계를 명시했다. 기존 모델·trainer_state·run_config는 수정하지 않았다. v001을 그대로 재학습하거나 기존 모델을 덮어쓰는 명령은 허용하지 않는다. 기준 설정으로 다시 학습하려면 새 실행을 준비한다.

다음 기존 경로는 심볼릭 링크로 계속 접근할 수 있다.

```text
pcss.llm_names.json                 → data/raw/names-v001.json
 data/pattern_splits_full/          → data/versions/names-v001/
 artifacts/qwen3-pattern-full/      → experiments/runs/v001_baseline_20261008/model/
 reports/pattern-full-test/         → .../evaluation/test-001/
 reports/FINETUNING_RESULTS.md      → .../analysis/FINETUNING_RESULTS.md
 presentations/기존 파일           → .../presentations/기존 파일
```

## 4. 다음 실험 준비와 학습

프로젝트 루트에서 실행한다. 설정 파일의 `gpus`가 사용할 물리 GPU ID이고 `nproc_per_node`는 그 수다. 현재 예시는 GPU 0,1을 사용한다.

### 4-1. 새 설정 만들기

```bash
cp configs/experiments/v001_baseline.json configs/experiments/v003_lr1e4.json
```

복사한 파일에서 `experiment`, `description`, 바꿀 하이퍼파라미터를 수정한다. 학습률만 비교한다면 `learning_rate`를 0.0001로 바꾸고 다른 설정은 유지한다. `v002_balanced.json`은 v1 오류에 기반한 개선 후보이고 [설정 문서](../configs/experiments/v002_balanced.md)에 손실·목표를 설명했다. epoch 비교만 하던 이전 예시는 superseded다.

현재 설정에서 변경 가능한 항목은 모델 revision, 길이, batch, gradient accumulation, epoch, 학습률, LoRA rank, 정밀도, gradient checkpointing, workers, seed다. 구간 손실 가중치, MSE 계수, 선택 지표, early stopping patience도 설정할 수 있다. 다른 손실 종류 등 현재 CLI에 없는 변경은 `src/train_classifier.py`에 구현한 뒤 새 실행을 준비한다. 임의의 설정 키는 오타를 막기 위해 거부한다.

### 4-2. 실행을 준비하기

```bash
uv run python tools/experiments.py new \
  --config configs/experiments/v002_balanced.json
```

자동으로 날짜·시간이 붙은 실행 ID를 출력한다. 직접 이름을 정하려면 `--name v002_balanced_try01`을 붙인다. 이미 존재하는 이름은 거부한다. 이 단계는 코드·설정·환경·데이터 해시를 저장하며 GPU 학습을 시작하지 않는다.

### 4-3. 준비한 실행을 학습하기

```bash
uv run python tools/experiments.py train --run v002_balanced_try01
```

위 이름은 `new --name v002_balanced_try01`로 준비한 경우의 예시다. 자동 이름을 썼으면 출력된 실행 ID를 넣는다. 두 GPU의 `torchrun`을 실행하고 터미널 출력과 로그 파일을 함께 남긴다. 학습은 `source/src/train_classifier.py`를 사용한다. 설정·코드·데이터가 준비 당시 해시와 다르면 중단한다. 시작 상태는 `training`, 정상 종료는 `completed`, 비정상 종료는 `failed` 또는 `interrupted`로 기록된다.

환경은 프로젝트 `.venv`를 공유하지만, 프로젝트의 `pyproject.toml`, `uv.lock`, `.python-version`이 준비 당시와 달라졌으면 실행을 거부한다. 같은 환경에서 새 실행을 만들거나 당시 파일을 복원한 별도 checkout에서 재현한다. 새로 실행할 때는 `uv run --locked`를 사용한다. GPU driver나 하드웨어 차이까지 완전히 고정하는 것은 아니다.

### 4-4. 중단된 동일 실험 재개

```bash
uv run python tools/experiments.py train \
  --run v002_balanced_try01 --resume checkpoint-3922
```

그 실행의 `model/checkpoint-3922/`가 실제 존재해야 한다. 설정·코드·데이터를 바꿔 이어서 학습하는 것은 다른 실험이다. 새 실행을 만든다. 완료된 실행은 이 명령으로 다시 학습하지 않는다. checkpoint는 기존 Trainer 정책에 따라 최대 2개만 남으므로 오래된 번호가 삭제될 수 있다.

동일 실행의 학습·평가 동시 시작은 `.active.lock`으로 막는다. 강제 종료로 lock이 남았다면 기록된 PID와 GPU 프로세스가 멈춘 것을 확인한 뒤 그 lock 파일만 제거한다.

## 5. 실행별 평가와 결과 생성

```bash
uv run python tools/experiments.py evaluate \
  --run v002_balanced_try01 --name test-001 --gpu 0 --batch-size 64
```

완료된 모델만 평가하고 `evaluation/test-001/`에 지표와 전체 예측을 저장한다. 재평가 시 새 이름을 지정한다. 이름을 생략하면 타임스탬프가 붙는다. test 원본이 학습·validation과 겹치거나 해시가 달라지면 중단한다.

그래프와 PPT용 패키지는 선택적 `reporting` 그룹에 고정했다. 통계 분석에는 NanumGothic 폰트를 사용하며 현재 서버에 설치되어 있다.

```bash
uv run --locked --group reporting python tools/analyze_finetuning_results.py \
  --run v002_balanced_try01 --evaluation test-001

uv run --locked --group reporting python tools/render_experiment_report.py \
  --run v002_balanced_try01 --evaluation test-001 --pptx
```

첫 명령은 `analysis/test-001/`에 통계 JSON과 그래프를 만들고, 두 번째는 같은 위치에 `RESULTS.md`와 실행 이름이 붙은 6장 결과 PPT를 만든다. 기존 결과는 덮어쓰지 않는다. 상세 분석은 전체·구간별 MAE, 오차 기여도, 단순 기준선, 실제 큰 오차 사례를 포함한다. 이 결과 PPT는 기존 v001의 학습 원리 설명 12장 발표와 별개로, 각 실행의 수치로 생성한다.

기존 v001도 `--run v001_baseline_20261008 --evaluation test-001`로 위 명령을 실행할 수 있다. 처음 만든 상세 보고서는 상위 `analysis/FINETUNING_RESULTS.md`에 보존되어 있고 새 자동 보고서는 `analysis/test-001/RESULTS.md`에 저장된다.

## 6. 실험 비교

```bash
uv run python tools/experiments.py compare
```

`experiments/COMPARISON.md`와 `comparison.json`을 생성한다. 준비·실패 상태도 표시하고, 완료된 여러 평가가 있으면 각각 기록한다. 모델 파일을 Git에서 제외하더라도 `model_metadata.json`, `metrics.json`으로 수치를 비교할 수 있다. 서로 다른 test 해시가 섞이면 경고를 표시한다. 같은 데이터라도 seed·하이퍼파라미터·코드 변경 내용을 같이 확인한다.

모델 선택은 validation으로 한다. test를 반복 관찰해 선택하면 test도 사실상 개발 자료가 되므로 최종 확증에는 별도 holdout을 사용한다.

## 7. 새 데이터 버전

원본 라벨이나 전처리·분할 기준을 바꾸면 기존 파일을 덮어쓰지 않고 새 버전을 만든다.

```bash
uv run python src/prepare_data.py \
  --input data/raw/names-v002.json \
  --text-field name --score-field score --skip-missing-scores \
  --conflict-policy exclude --output-dir data/versions/names-v002

uv run python tools/experiments.py register-data \
  --id names-v002 --split-dir data/versions/names-v002
```

설정의 `dataset`을 `names-v002`로 바꾼 뒤 새 실행을 준비한다. 데이터 파일의 위치는 현재 서버의 절대 경로로 등록하므로 다른 서버에서는 데이터와 경로를 복원한 뒤 사용해야 한다. Git에 데이터 원본 자체를 올리지는 않는다.

## 8. Git 보관 기준

**포함:** `src/`, `tools/`, `configs/`, uv 환경 정의와 lock, 데이터 manifest·해시, 실행 메타데이터, 실행별 코드 사본, 작은 지표 JSON, Markdown 보고서와 비교표.

**제외:** 원본·분할 데이터, 가중치·checkpoint·기본 모델, 전체 예측 JSONL, 로그, 가상환경·캐시, 생성된 그래프·PPT·PDF.

`.gitignore`는 파일을 삭제하지 않는다. Git에서 제외한 모델·데이터·발표 파일은 별도 디스크나 백업 저장소로 보관해야 한다. 앞으로 새로운 큰 산출물을 추가할 때에는 이름뿐 아니라 크기도 확인한다. `git add .` 전 `git status --short`와 staged diff를 확인하는 것이 좋다.

현재 재구성 과정에서는 학습·평가·자동 보고서 생성 코드를 시험 실행하지 않았다. 기존 파일 이동과 등록, 비교표 생성, 새 실험 준비만 수행했다. 실제 GPU 학습은 사용자가 직접 실행한다.
