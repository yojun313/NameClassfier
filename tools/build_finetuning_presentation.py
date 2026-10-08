"""Build an editable Korean PPTX from the original-label training implementation."""

import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "experiments/runs/v001_baseline_20261008"
OUT = BASELINE / "presentations"
OUT.mkdir(exist_ok=True)
manifest = json.loads((ROOT / "data/pattern_splits_full/manifest.json").read_text())
state = json.loads(
    (ROOT / "artifacts/qwen3-pattern-full/trainer_state.json").read_text()
)
analysis = json.loads((BASELINE / "analysis/RESULTS_ANALYSIS.json").read_text())
evaluation = analysis["test"]["metrics"]
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = "한국어 이름 패턴 점수화: 소형 LLM 파인튜닝 과정"
prs.core_properties.subject = "원본 라벨 데이터, Qwen3 0.6B, LoRA, 분류 헤드, 2-GPU DDP"
prs.core_properties.author = "NameClassifier Project"
FONT = "NanumGothic"
C = {
    "bg": "F4F6FA",
    "white": "FFFFFF",
    "navy": "142438",
    "ink": "172B42",
    "muted": "60748B",
    "teal": "008C82",
    "light": "E5F4F0",
    "blue": "3277D4",
    "bluelight": "E8F0FD",
    "orange": "D96A43",
    "peach": "FCEFE7",
    "line": "DCE4ED",
    "grey": "EDF0F5",
}


def color(key):
    return RGBColor.from_string(C.get(key, key))


def text(s, x, y, w, h, value, size=18, fill="ink", bold=False, align=PP_ALIGN.LEFT):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.01)
    tf.margin_top = tf.margin_bottom = Inches(0.015)
    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(7)
        p.line_spacing = 1.12
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color(fill)
    return box


def rect(s, x, y, w, h, fill="white", rounded=True, line=None):
    sh = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = color(fill)
    if line:
        sh.line.color.rgb = color(line)
    else:
        sh.line.fill.background()
    if rounded:
        try:
            sh.adjustments[0] = 0.12
        except Exception:
            pass
    return sh


def arrow(s, x, y, w=0.35, h=0.23, fill="teal"):
    sh = s.shapes.add_shape(
        MSO_SHAPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = color(fill)
    sh.line.fill.background()
    return sh


def line(s, x1, y1, x2, y2, fill="line", width=2):
    sh = s.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    sh.line.color.rgb = color(fill)
    sh.line.width = Pt(width)
    return sh


def slide(kicker, title, subtitle="", source="코드·분할 manifest 기준"):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color("bg")
    rect(s, 0.55, 0.45, 0.08, 0.38, "teal", False)
    text(s, 0.78, 0.43, 11, 0.26, kicker, 10, "teal", True)
    text(s, 0.72, 0.94, 12, 0.6, title, 29, "ink", True)
    if subtitle:
        text(s, 0.74, 1.67, 11.8, 0.56, subtitle, 15, "muted")
    line(s, 0.72, 6.94, 12.6, 6.94)
    text(s, 0.74, 7.06, 10.8, 0.2, f"{source}  ·  2026.10.08", 9, "muted")
    text(
        s,
        11.9,
        7.03,
        0.65,
        0.25,
        f"{len(prs.slides):02d} / 12",
        10,
        "muted",
        align=PP_ALIGN.RIGHT,
    )
    return s


def notes(s, value):
    s.notes_slide.notes_text_frame.text = value


def card(s, x, y, w, h, label, value, detail="", accent="teal"):
    rect(s, x, y, w, h)
    text(s, x + 0.22, y + 0.18, w - 0.44, 0.32, label, 13, "muted", True)
    text(s, x + 0.22, y + 0.65, w - 0.44, 0.62, value, 29, accent, True)
    if detail:
        text(s, x + 0.22, y + 1.34, w - 0.44, h - 1.45, detail, 14, "muted")


# 1: Overview
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid()
s.background.fill.fore_color.rgb = color("navy")
text(
    s,
    0.8,
    0.62,
    11,
    0.35,
    "NAME CLASSIFIER  /  FINE-TUNING WALKTHROUGH",
    12,
    "6ED4BD",
    True,
)
text(
    s,
    0.8,
    1.38,
    11.6,
    1.6,
    "이름을 읽고,\n패턴 점수를 계산하는 작은 LLM",
    35,
    "white",
    True,
)
text(
    s,
    0.83,
    3.16,
    11.7,
    0.7,
    "사용자 원본 라벨 + Qwen3 0.6B + LoRA + 분류 헤드",
    20,
    "B9CCD9",
)
for x, label, detail in [
    (1.0, "이름 문자열", "토큰으로 변환"),
    (4.75, "Qwen3 + LoRA", "입력의 특징을 계산"),
    (8.5, "패턴 점수", "분류 헤드 → sigmoid"),
]:
    rect(s, x, 4.42, 3.1, 1.23, "203951")
    text(s, x + 0.2, 4.64, 2.7, 0.38, label, 21, "white", True, PP_ALIGN.CENTER)
    text(s, x + 0.2, 5.12, 2.7, 0.29, detail, 13, "B9CCD9", align=PP_ALIGN.CENTER)
arrow(s, 4.28, 4.91, 0.3, 0.25, "6ED4BD")
arrow(s, 8.03, 4.91, 0.3, 0.25, "6ED4BD")
text(
    s,
    0.83,
    6.15,
    11.7,
    0.44,
    "출력은 한국어 작명·표기 패턴 적합도입니다. 현재는 보정된 확률이 아닙니다.",
    15,
    "B9CCD9",
)
text(
    s,
    0.83,
    7.03,
    10,
    0.2,
    "원본: pcss.llm_names.json  |  3 epoch 완료  |  별도 test 62,751건 평가",
    10,
    "B9CCD9",
)
notes(
    s,
    "이 발표는 사용자가 직접 라벨링한 원본 JSON을 학습에 연결한 실제 구현을 설명한다. name은 문자열, score는 한국어 작명·표기 패턴에 부합하는 정도라는 사용자 확인을 기준으로 한다. 새로 생성한 다른 주석 자료는 사용하지 않는다. Qwen3의 기존 언어 표현을 활용하고 LoRA와 숫자 분류 헤드를 학습한다. 전체 원본을 사용한 3 epoch 학습이 완료되었다. 결과는 최종 저장물을 다시 불러와 별도 test 62,751건에 평가한 수치다. 새 입력에서 나온 0.8은 현재 통계적으로 검증한 80% 확률이 아니라 모델 점수다.",
)

# 2: Dataset
s = slide(
    "01  DATA",
    "628,570개의 원본 라벨을 학습 자료로 정리",
    "원본의 name → text, score → pattern_score. 숫자 라벨은 재계산하지 않습니다.",
    "data/pattern_splits_full/manifest.json",
)
card(s, 0.75, 2.35, 3.6, 1.97, "원본 레코드", "628,570", "사용자가 주석한 이름·점수")
arrow(s, 4.51, 3.1, 0.42, 0.3)
card(s, 5.1, 2.35, 3.6, 1.97, "최종 고유 이름", "627,517", "결측·충돌·추가 중복을 제외")
rect(s, 9.03, 2.35, 3.55, 1.97, "grey")
text(s, 9.25, 2.54, 3.13, 0.32, "제외 내역", 14, "ink", True)
text(s, 9.25, 3.03, 3.13, 1.03, "null 87건\n충돌 218건 / 중복 748건", 17, "muted")
text(
    s,
    0.78,
    4.7,
    11.8,
    0.36,
    "같은 정규화 이름이 학습과 평가에 겹치지 않도록 그룹을 정리합니다.",
    18,
    "ink",
    True,
)
width = 11.8
start = 0.78
for frac, fill, label in [
    (0.8, "teal", "TRAIN  502,015"),
    (0.1, "blue", "VAL\n62,751"),
    (0.1, "orange", "TEST\n62,751"),
]:
    rect(s, start, 5.37, width * frac, 0.8, fill, False)
    text(
        s,
        start + 0.08,
        5.5,
        width * frac - 0.16,
        0.6,
        label,
        14,
        "white",
        True,
        PP_ALIGN.CENTER,
    )
    start += width * frac
notes(
    s,
    "원본 628,570건에서 null 점수 87건을 제외한다. 이름은 NFC와 공백을 정리하고, 그룹 키에는 NFKC·casefold·공백 정규화를 사용한다. 같은 그룹에 다른 점수가 있으면 그룹 전체를 제외한다: 109개 그룹, 218건. 같은 점수의 중복은 대표 하나만 남겨 추가 748건을 제거한다. 남은 627,517개 그룹을 seed 42로 섞어 train 502,015, validation 62,751, test 62,751로 분할했다. 현재는 층화 분할이 아니다. 철자가 다른 모든 변형을 같은 그룹으로 묶는 것은 아니므로 완전한 변형 누수 방지는 보장하지 않는다. 제외한 충돌 자료는 conflicts.jsonl에 보관한다. 원본은 변경하지 않는다.",
)

# 3: Architecture
s = slide(
    "02  MODEL",
    "LLM의 내부 표현을 숫자 하나로 바꿉니다",
    "문장을 생성하는 대신 한 번의 forward pass로 점수를 계산합니다.",
    "src/train_classifier.py · src/predict.py",
)
items = [
    ("01", "이름 문자열", "입력 텍스트", "white"),
    ("02", "Tokenizer", "토큰 ID 배열", "white"),
    ("03", "Qwen3 0.6B", "마지막 유효 토큰의\n벡터 표현", "bluelight"),
    ("04", "분류 헤드", "벡터 → 실수 z", "light"),
    ("05", "Sigmoid", "z → 0~1 점수", "light"),
]
for i, (n, label, detail, fill) in enumerate(items):
    x = 0.76 + i * 2.55
    rect(s, x, 2.68, 2.12, 2.2, fill)
    text(s, x + 0.17, 2.89, 1.75, 0.3, n, 13, "teal", True)
    text(s, x + 0.17, 3.39, 1.8, 0.43, label, 18, "ink", True)
    text(s, x + 0.17, 4.05, 1.8, 0.69, detail, 14, "muted")
    if i < 4:
        arrow(s, x + 2.23, 3.58, 0.22, 0.25)
rect(s, 0.76, 5.33, 11.83, 0.87, "white")
text(
    s,
    1,
    5.55,
    11.35,
    0.43,
    "예: z = 0 → 점수 0.5   |   z가 커질수록 점수가 1에 가까워집니다.",
    18,
    "ink",
)
notes(
    s,
    "Tokenizer는 문자열을 숫자 ID의 토큰 조각으로 바꾼다. 토큰은 한 글자·한 음절과 반드시 같지 않다. add_special_tokens=False이며 chat template을 넣지 않는다. 전체 자료의 최대 토큰 길이는 19이며 코드는 최대 64를 허용한다. 배치 길이를 맞추기 위해 오른쪽 padding과 attention mask를 사용한다. Qwen3의 Transformer 층에서 입력 표현을 계산하고 마지막 padding이 아닌 토큰의 표현에 선형 분류 헤드를 적용한다. num_labels=1이므로 logit 하나를 얻는다. sigmoid(z)=1/(1+exp(-z))로 점수를 만든다. 이 슬라이드의 z=0 예시는 수학적 설명이며 실제 예측 결과가 아니다.",
)

# 4: LoRA
s = slide(
    "03  LORA",
    "기본 가중치를 유지하고 작은 보정값을 학습",
    "업데이트 대상은 LoRA 행렬과 새 분류 헤드입니다.",
    "src/train_classifier.py · LoraConfig",
)
rect(s, 0.78, 2.51, 5.6, 3.84, "white")
text(s, 1.04, 2.75, 5.06, 0.35, "기존 행렬 W + 보정 행렬 B × A", 20, "ink", True)
# Large frozen matrix and two skinny trainable matrices (schematic dimensions).
for r in range(6):
    for c in range(6):
        rect(s, 1.08 + c * 0.29, 3.44 + r * 0.29, 0.24, 0.24, "A9B6C4", False)
text(s, 1.1, 5.37, 1.67, 0.31, "기본 가중치 고정", 13, "muted", True)
text(s, 3.07, 4.02, 0.4, 0.5, "+", 28, "muted", True)
for r in range(6):
    for c in range(2):
        rect(s, 3.68 + c * 0.29, 3.44 + r * 0.29, 0.24, 0.24, "teal", False)
text(s, 4.44, 4.02, 0.4, 0.5, "×", 25, "muted", True)
for r in range(2):
    for c in range(6):
        rect(s, 5.06 + c * 0.18, 4.02 + r * 0.29, 0.15, 0.24, "blue", False)
text(s, 3.57, 5.37, 2.6, 0.31, "작은 행렬 A·B 학습", 13, "teal", True)
text(s, 1.04, 5.9, 5.05, 0.24, "도식의 행렬 크기는 개념 설명용입니다.", 10, "muted")
rect(s, 6.7, 2.51, 5.85, 3.84, "light")
text(s, 7.03, 2.77, 5.19, 0.5, "적은 파라미터로 작업에 적응", 22, "ink", True)
text(
    s,
    7.03,
    3.59,
    5.18,
    2.26,
    "• attention의 q / k / v / o에 LoRA\n• rank 16 · alpha 32 · dropout 0.05\n• 숫자 분류 헤드도 함께 학습·저장\n• backbone 전체 계산은 계속 수행",
    18,
    "ink",
)
notes(
    s,
    "기본 모델의 파라미터 W는 frozen이다. LoRA는 W_effective = W + (alpha/rank) B A 형태의 작은 보정값을 학습한다. rank 16, alpha 32, dropout 0.05다. 대상 모듈은 q_proj, k_proj, v_proj, o_proj이다. 새 선형 분류 헤드 score는 무작위 초기화되므로 함께 학습하며 modules_to_save=[score]로 adapter와 함께 저장한다. 전체 기본 모델의 optimizer 상태를 학습하는 것보다 메모리를 절약하지만, forward와 LoRA gradient를 위한 계산은 backbone 내부를 통과해야 한다. 따라서 LoRA를 쓴다고 LLM 계산이 생략되는 것은 아니다.",
)

# 5: Loss loop
s = slide(
    "04  LEARNING",
    "예측과 라벨을 비교해 업데이트 방향을 계산",
    "목표는 원본 score를 재현하도록 LoRA와 분류 헤드를 조정하는 것입니다.",
    "src/train_classifier.py · SoftBCETrainer",
)
for x, title, big, detail, fill in [
    (0.78, "목표 라벨 q", "0.95", "원본 JSON의 score", "light"),
    (4.13, "모델 예측 p", "0.30", "학습 중 계산한 점수", "bluelight"),
    (8.45, "업데이트 방향", "점수를 높임", "p가 q보다 작기 때문", "white"),
]:
    card(s, x, 2.46, 3.0 if x < 8 else 4.1, 2.05, title, big, detail)
text(s, 3.83, 3.13, 0.27, 0.5, "↔", 24, "muted")
arrow(s, 7.63, 3.2, 0.48, 0.33)
rect(s, 0.78, 4.91, 11.8, 1.35, "navy")
text(
    s,
    1.04,
    5.14,
    11.26,
    0.38,
    "예측 → soft BCE → 역전파 → gradient 동기화 → AdamW 업데이트",
    19,
    "white",
    True,
)
text(
    s,
    1.04,
    5.75,
    11.26,
    0.3,
    "L = −q log(p) − (1−q) log(1−p)     /     중간 점수도 그대로 학습",
    14,
    "B9CCD9",
)
notes(
    s,
    "표시한 q=0.95, p=0.30은 실제 특정 이름의 결과가 아닌 설명용 예시다. loss는 soft-label binary cross entropy다. 정답을 0/1로 변환하지 않으므로 0.4, 0.65, 0.95 같은 점수도 사용한다. BCE의 logit에 대한 gradient는 p-q로 이해할 수 있다. p가 q보다 작으면 그 입력의 점수를 높이는 방향으로 업데이트한다. 실제로는 이름마다 공유 파라미터가 복잡하게 영향을 주므로 모든 예측이 한 번에 정답으로 이동하지는 않는다. 수치적으로 안정적인 BCEWithLogitsLoss를 쓰며 계산은 FP32다. 중간 라벨에서는 정답과 예측이 일치해도 BCE가 0이 아닐 수 있다. optimizer는 AdamW이며 learning rate 기본값은 2e-4다.",
)

# 6: DDP
s = slide(
    "05  TWO GPUs",
    "두 GPU가 다른 배치를 읽고 하나의 모델을 학습",
    "각 GPU에 모델을 복제하고 gradient를 동기화하는 DDP 방식입니다.",
    "torchrun · src/train_classifier.py",
)
for y, gpu, batch, fill in [
    (2.56, "GPU 0 · A100", "이름 배치 A: 64개", "bluelight"),
    (4.5, "GPU 1 · A100", "이름 배치 B: 64개", "light"),
]:
    rect(s, 0.8, y, 4.36, 1.54, fill)
    text(s, 1.04, y + 0.2, 3.85, 0.37, gpu, 21, "ink", True)
    text(s, 1.04, y + 0.86, 3.85, 0.35, batch, 17, "muted")
    arrow(s, 5.49, y + 0.61, 0.56, 0.32)
rect(s, 6.36, 3.12, 3.09, 2.4, "white")
text(s, 6.62, 3.48, 2.56, 0.71, "gradient\n동기화", 23, "teal", True, PP_ALIGN.CENTER)
text(
    s,
    6.63,
    4.65,
    2.55,
    0.56,
    "두 모델에 같은\n업데이트 적용",
    15,
    "muted",
    align=PP_ALIGN.CENTER,
)
arrow(s, 9.71, 4.12, 0.47, 0.31)
rect(s, 10.39, 3.12, 2.17, 2.4, "navy")
text(s, 10.62, 3.48, 1.68, 0.3, "유효 배치", 16, "white", True, PP_ALIGN.CENTER)
text(s, 10.62, 4.02, 1.68, 0.64, "128", 37, "white", True, PP_ALIGN.CENTER)
text(s, 10.56, 4.96, 1.82, 0.26, "2 × 64 × 1", 13, "B9CCD9", align=PP_ALIGN.CENTER)
text(
    s,
    0.83,
    6.39,
    11.6,
    0.3,
    "VRAM을 합치는 방식이 아닙니다. 각 GPU가 모델 한 개를 보유합니다.",
    16,
    "muted",
)
notes(
    s,
    "torchrun --nproc_per_node=2가 프로세스 두 개를 띄우고 각각 GPU 한 장을 사용한다. GPU마다 모델 한 개를 복제하며 서로 다른 이름들을 계산한다. 각 GPU의 gradient를 동기화해 업데이트 후 같은 가중치를 유지한다. 현재 command는 GPU당 batch 64와 gradient accumulation 1이므로 유효 배치는 128이다. accumulation 2는 두 미니배치의 gradient를 모아 한 번 업데이트하며 유효 배치가 256이 된다. DDP는 GPU VRAM을 합치거나 모델 층을 두 장에 나누는 방식이 아니다. BF16은 A100에서 사용하며 loss는 FP32로 계산한다. 처리량은 CPU 공급, GPU간 통신, batch 크기에 따라 달라져 100% 사용률이나 두 배 속도를 보장하지 않는다.",
)

# 7: Epoch schedule
s = slide(
    "06  TRAINING PLAN",
    "3 epoch는 시작값, 최종 선택은 validation으로",
    "train 502,015건 · 유효 배치 128 · epoch당 약 3,922번 업데이트",
    "학습 설정 · trainer_state.json",
)
for i, (label, detail, fill) in enumerate(
    [
        ("EPOCH 1", "train 순회 → 평가·저장", "light"),
        ("EPOCH 2", "train 순회 → 평가·저장", "white"),
        ("EPOCH 3", "train 순회 → 평가·저장", "white"),
    ]
):
    x = 0.8 + i * 4.24
    rect(s, x, 2.49, 3.92, 1.67, fill)
    text(s, x + 0.23, 2.76, 3.45, 0.41, label, 23, "teal", True)
    text(s, x + 0.23, 3.41, 3.45, 0.36, detail, 16, "muted")
rect(s, 0.8, 4.57, 7.71, 1.7, "navy")
text(s, 1.09, 4.79, 7.15, 0.37, "최대 11,766 updates", 25, "white", True)
text(
    s,
    1.09,
    5.51,
    7.15,
    0.48,
    "validation soft BCE가 가장 낮은 checkpoint → final",
    16,
    "B9CCD9",
)
rect(s, 8.83, 4.57, 3.72, 1.7, "peach")
text(s, 9.07, 4.8, 3.23, 0.33, "epoch를 늘리는 기준", 16, "orange", True)
text(
    s,
    9.07,
    5.36,
    3.23,
    0.7,
    "validation이 계속 개선되면\n5~6 epoch를 별도 비교",
    15,
    "ink",
)
notes(
    s,
    "epoch는 train 자료를 한 번 순회하는 단위다. train 502,015건과 유효 배치 128이면 ceil(502015/128)=3922 업데이트가 epoch당 발생한다. 3 epoch의 최대 step은 11766이다. 시작 learning rate 2e-4, warmup 3%, 이후 cosine 감소를 사용한다. epoch마다 validation과 checkpoint 저장을 한다. load_best_model_at_end=True이므로 마지막 모델이 아니라 validation soft BCE가 가장 낮은 모델을 final에 저장한다. 개선 없는 validation 평가가 2회 연속이면 early stopping할 수 있다. 3 epoch까지 train과 validation이 함께 개선하면 새 출력 경로에서 5~6 epoch를 비교할 수 있다. train만 좋아지고 validation이 나빠지면 과적합일 수 있으므로 epoch를 무조건 늘리지 않는다. 실제 실행은 3 epoch를 완료했고 최종 best는 epoch 3이다. 중간 MAE는 epoch 2가 더 좋아 전체 기준과 구간 기준이 다를 수 있다.",
)

# 8: Validation history
s = slide(
    "07  VALIDATION HISTORY",
    "3 epoch에서 전체 오차는 계속 줄었습니다",
    "전체 기준 최적 checkpoint는 epoch 3입니다. 중간 구간은 epoch 2가 더 좋았습니다.",
    "trainer_state.json · validation 62,751건",
)
s.shapes.add_picture(
    str(BASELINE / "analysis/figures/epoch_trends.png"),
    Inches(0.75),
    Inches(2.32),
    width=Inches(11.8),
)
rect(s, 0.8, 5.92, 11.76, 0.78, "navy")
text(
    s,
    1.02,
    6.11,
    11.28,
    0.38,
    "전체 MAE 22.6% 감소  ·  2→3 epoch BCE 개선 0.21%  ·  추가 epoch 효과는 비교 필요",
    17,
    "white",
    True,
)
notes(
    s,
    "validation 전체 MAE: epoch1 0.010327746, epoch2 0.008938933, epoch3 0.007992310. 중간 MAE: 0.215377946 → 0.187942372 → 0.191281759. 전체 soft BCE: 0.029247521 → 0.026926029 → 0.026869038. 선택 규칙은 validation soft BCE 최소화이고 step11766이 best다. 3 epoch는 첫 전체 학습의 기준 결과를 얻기에 충분했지만 최적 epoch 수를 증명하지 않는다. epoch를 늘리면 중간 구간도 개선된다고 단정할 근거는 없다.",
)

# 9: Final test
s = slide(
    "08  FINAL TEST",
    "최종 test MAE 0.00818 — 구간별 성능 차이가 큽니다",
    "MAE는 라벨과 예측의 평균 절대 차이입니다. 정확도 백분율이 아닙니다.",
    "final adapter 재로딩 · test 62,751건",
)
rect(s, 0.77, 2.37, 7.55, 4.29, "white")
text(s, 1.04, 2.6, 6.98, 0.32, "점수 구간별 MAE  ·  작을수록 좋음", 18, "ink", True)
chart_x = 2.62
chart_w = 4.37
top = 3.33
for tick in [0, 0.05, 0.10, 0.15, 0.20, 0.25]:
    x = chart_x + chart_w * tick / 0.25
    line(s, x, 3.25, x, 6.15, "line", 0.8)
    text(
        s, x - 0.22, 6.22, 0.44, 0.22, f"{tick:.2f}", 10, "muted", align=PP_ALIGN.CENTER
    )
values = [
    ("전체", evaluation["test_mae"], "blue"),
    ("낮음", evaluation["test_low_mae"], "teal"),
    ("높음", evaluation["test_high_mae"], "teal"),
    ("중간", evaluation["test_middle_mae"], "orange"),
]
for i, (label, value, fill) in enumerate(values):
    y = top + i * 0.71
    text(s, 1.04, y + 0.04, 1.2, 0.33, label, 17, "ink", True)
    barw = chart_w * value / 0.25
    rect(s, chart_x, y, barw, 0.39, fill, False)
    text(s, chart_x + barw + 0.11, y - 0.01, 0.83, 0.36, f"{value:.4f}", 14, fill, True)
rect(s, 8.66, 2.37, 3.9, 1.25, "light")
text(s, 8.91, 2.55, 3.39, 0.3, "validation → test MAE", 14, "teal", True)
text(s, 8.91, 2.96, 3.39, 0.43, "0.00799 → 0.00818", 22, "teal", True)
rect(s, 8.66, 3.85, 3.9, 2.81, "peach")
text(s, 8.92, 4.08, 3.34, 0.45, "중간 점수 재현이 약함", 17, "orange", True)
text(
    s,
    8.92,
    4.79,
    3.33,
    1.59,
    "낮음 ≤ 0.1: 59,014건\n중간: 1,204건\n높음 ≥ 0.9: 2,533건\n중간 MAE ≈ 0.194",
    16,
    "ink",
)
notes(
    s,
    "최종 test MAE 0.008179670, RMSE0.042662695, softBCE0.027640845. lowMAE0.003359418, middleMAE0.193880704, highMAE0.032213741. 중간 정의는 0.1<라벨<0.9다. validation과 test 평균이 유사하나 같은 원본 분포의 무작위 분할이다. 다른 데이터에서의 안정성은 별도 평가가 필요하다. 현재 점수는 사용자 패턴 라벨 재현값으로 확률 보정이 되지 않았다. 300회 bootstrap의 전체MAE95%구간은 0.007879~0.008517이다.",
)

# 10: Error concentration
s = slide(
    "09  ERROR ANALYSIS",
    "중간 구간 1.92%가 총 절대오차의 45.48%를 차지합니다",
    "대다수 낮은 라벨에서의 작은 오차가 전체 평균을 낮춥니다.",
    "test 예측 62,751건 · reports/RESULTS_ANALYSIS.json",
)
s.shapes.add_picture(
    str(BASELINE / "analysis/figures/error_contribution.png"),
    Inches(0.77),
    Inches(2.37),
    width=Inches(7.3),
)
card(
    s,
    8.45,
    2.39,
    4.1,
    1.9,
    "중간 구간 평균 편향",
    "−0.10254",
    "예측 점수 − 사용자 라벨",
    "orange",
)
rect(s, 8.45, 4.52, 4.1, 1.88, "peach")
text(
    s,
    8.68,
    4.74,
    3.64,
    1.42,
    "중간 구간 오차 ≤ 0.05\n15.37%\n전체: 96.11%\nmacro 구간 MAE: 0.07648",
    17,
    "ink",
)
text(
    s,
    0.81,
    6.43,
    11.7,
    0.32,
    "불균형 영향은 원인 가설입니다. 가중치·sampling 비교로 확인해야 합니다.",
    14,
    "muted",
)
notes(
    s,
    "구간 표본 비중 낮음94.0447%,중간1.9187%,높음4.0366%. 총 절대오차 기여도 낮음38.6245%,중간45.4783%,높음15.8972%. 기여도는 구간 절대오차 합을 전체 절대오차 합으로 나눈 값이다. 중간348/1204건의 예측이 0.1이하 또는0.9이상으로 치우쳤고525/1204건은 오차가0.2를 넘는다. 불균형이 학습과 평균 평가를 좌우했을 가능성은 있으나 원인 확정은 가중치 비교 실험이 필요하다. 라벨0.4 541건의 평균 예측은0.2545, 라벨0.65 114건의 평균예측0.6274지만MAE0.2197이므로 평균만으로는 개별 품질을 설명할 수 없다.",
)

# 11: Baselines and resources
s = slide(
    "10  BASELINE & COST",
    "단순 기준선보다 개선했고, 31.9분에 학습했습니다",
    "두 A100에서 batch 64/GPU로 실행한 이번 설정의 실측입니다.",
    "run_config.json · test baseline 비교",
)
s.shapes.add_picture(
    str(BASELINE / "analysis/figures/baseline_comparison.png"),
    Inches(0.8),
    Inches(2.37),
    width=Inches(7.0),
)
card(
    s,
    8.22,
    2.37,
    4.33,
    1.93,
    "항상 0 대비 MAE 감소",
    "82.9%",
    "학습된 다른 모델과 비교하지 않음",
)
rect(s, 8.22, 4.54, 4.33, 1.93, "bluelight")
text(
    s,
    8.46,
    4.77,
    3.83,
    1.52,
    "rank 0 peak allocated\n4.124 GiB\nadapter + head: 4.59M개\n저장 파일: 17.53 MiB",
    17,
    "ink",
)
text(
    s,
    0.83,
    6.47,
    11.7,
    0.28,
    "VRAM은 PyTorch tensor 할당 실측입니다. GPU 전체 사용량·최소 요구량과 다릅니다.",
    13,
    "muted",
)
notes(
    s,
    "항상0 testMAE0.047720355, train평균상수0.047209944 사용시MAE0.088607653, 모델MAE0.008179670. 평균상수는 MAE최적 상수가 아니므로 0 기준선보다MAE가 클 수 있다. 문자모델 같은 학습된 기준선은 아직 없다. train_runtime1911.2001초,788.01samples/s. peak_vram_gib_rank0=4.1244874는 rank0 PyTorch allocated tensor 메모리이며 reservation, CUDA context, 다른프로세스, rank1 전체피크를 포함하지 않는다. GPU당8~12GB의 초기 여유권장은 작은GPU에서 검증된 최소요구치가 아니다. RAM피크와GPU활용률은 기록되지 않았다. adapter파일18,382,152bytes,저장파라미터4,588,544개. test는단일GPU,batch64,40.903초이며 단건지연시간을뜻하지않는다.",
)

# 12: Recommendations
s = slide(
    "11  CONCLUSION & NEXT",
    "다음 목표는 애매한 이름의 점수를 더 잘 맞추는 것입니다",
    "3 epoch 모델을 기준으로 유지하고, 다음 실험은 validation에서 비교합니다.",
    "상세 보고서: reports/FINETUNING_RESULTS.md",
)
for x, label, detail, fill in [
    (0.8, "01  학습 비중", "중간 구간 가중치\n또는 sampling 비교", "light"),
    (4.96, "02  평가 기준", "중간·macro MAE\ncheckpoint 선택 검토", "bluelight"),
    (9.12, "03  비교 실험", "다른 손실·문자 모델\n표기 변화·seed 반복", "white"),
]:
    rect(s, x, 2.56, 3.43, 2.12, fill)
    text(s, x + 0.22, 2.88, 2.98, 0.47, label, 20, "ink", True)
    text(s, x + 0.22, 3.66, 2.97, 0.83, detail, 17, "muted")
    if x < 9:
        arrow(s, x + 3.63, 3.41, 0.28, 0.3)
rect(s, 0.8, 5.14, 11.76, 1.05, "navy")
text(
    s,
    1.08,
    5.39,
    11.2,
    0.54,
    "학습 완료 · 전체 점수 재현 효과 확인 · 중간 점수 정밀도 개선 필요",
    20,
    "white",
    True,
)
text(
    s,
    0.83,
    6.44,
    11.7,
    0.31,
    "원본 라벨 유지  |  최종 모델: artifacts/qwen3-pattern-full/final  |  상세 예측·그래프 보관",
    13,
    "muted",
)
notes(
    s,
    "현재 사용자 원본 라벨을 유지한다. 첫 우선순위는 중간구간에 완만한loss가중치 또는sampling비중을 주고validation의중간MAE와macroMAE를 비교하는 것이다. BCE와 MSE/Huber손실비교, 문자n-gram회귀기준선, 표기변형평가와seed반복도 제안한다. epoch5~6 비교는 가능하지만 더 오래학습하는것만으로 중간점수 문제해결이보장되지 않는다. test결과를보고 실험방향을정했으므로후속모델선택은validation으로하고최종확증은새holdout으로한다. 이번분석에서는학습을다시실행하지않고저장모델로test평가만수행했다. 전체예측은reports/pattern-full-test/predictions.jsonl,종합보고서는reports/FINETUNING_RESULTS.md다.",
)

output = OUT / "NameClassifier_Finetuning_Overview.pptx"
prs.save(output)
# Human-readable notes also make details accessible without PowerPoint notes view.
notes_path = OUT / "NameClassifier_Finetuning_Notes.txt"
notes_path.write_text(
    "\n\n".join(
        f"[{i + 1:02d}]\n{s.notes_slide.notes_text_frame.text}"
        for i, s in enumerate(prs.slides)
    ),
    encoding="utf-8",
)
print(output)
print("Slides:", len(prs.slides))
