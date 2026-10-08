"""Build a paired v1/v2 analysis report and a comparison PPTX from saved predictions."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "experiments/runs/v001_baseline_20261008"
R = ROOT / "experiments/runs/v002_balanced_try01"
OUT = R / "analysis/test-001"
FIG = OUT / "figures"
read = lambda p: json.loads(p.read_text(encoding="utf-8"))
a = read(B / "analysis/RESULTS_ANALYSIS.json")
b = read(OUT / "RESULTS_ANALYSIS.json")
if a["test"]["test_sha256"] != b["test"]["test_sha256"]:
    raise ValueError("Different test files")
if any(
    a["run"][f"{s}_sha256"] != b["run"][f"{s}_sha256"] for s in ("train", "validation")
):
    raise ValueError("Different training/validation data")
old = {
    x["group_id"]: x
    for x in map(json.loads, (B / "evaluation/test-001/predictions.jsonl").open())
}
new = list(map(json.loads, (R / "evaluation/test-001/predictions.jsonl").open()))
if len(old) != len(new) or set(old) != {r["group_id"] for r in new}:
    raise ValueError("Prediction groups differ")
q = np.array([r["pattern_score"] for r in new])
p1 = np.array([old[r["group_id"]]["predicted_score"] for r in new])
p2 = np.array([r["predicted_score"] for r in new])
if any(
    old[r["group_id"]]["pattern_score"] != r["pattern_score"]
    or old[r["group_id"]]["text"] != r["text"]
    for r in new
):
    raise ValueError("Prediction labels or strings differ")
e1 = np.abs(p1 - q)
e2 = np.abs(p2 - q)
delta = e2 - e1
masks = {
    "overall": np.ones(len(q), dtype=bool),
    "low": q <= 0.1,
    "middle": (q > 0.1) & (q < 0.9),
    "high": q >= 0.9,
}
labels = {"overall": "전체", "low": "낮음", "middle": "중간", "high": "높음"}
rng = np.random.default_rng(20261008)
paired = {}
for key, m in masks.items():
    d = delta[m]
    ci = np.quantile(
        [rng.choice(d, len(d), replace=True).mean() for _ in range(300)], [0.025, 0.975]
    )
    paired[key] = {
        "n": int(m.sum()),
        "v1_mae": float(e1[m].mean()),
        "v2_mae": float(e2[m].mean()),
        "change": float(d.mean()),
        "relative_change_percent": float((e2[m].mean() / e1[m].mean() - 1) * 100),
        "change_bootstrap95": ci.tolist(),
        "improved_fraction": float((d < 0).mean()),
        "contribution_to_overall_change": float(d.sum() / len(q)),
    }
state = read(R / "model/trainer_state.json")
best = state["best_model_checkpoint"]
step = int(Path(best).name.split("-")[-1])
selected = next(e for e in b["epochs"] if e["step"] == step)
val1 = a["run"]["validation_metrics"]
val2 = b["run"]["validation_metrics"]
goals = [
    ("중간 MAE", "eval_middle_mae", 0.14),
    ("macro MAE", "eval_macro_mae", 0.06),
    ("전체 MAE", "eval_mae", 0.009),
    ("낮음 MAE", "eval_low_mae", 0.0045),
    ("높음 MAE", "eval_high_mae", 0.035),
]
goal_results = [
    {"metric": label, "target": target, "value": val2[k], "passed": val2[k] <= target}
    for label, k, target in goals
]
summary = {
    "baseline": B.name,
    "candidate": R.name,
    "test_sha256": b["test"]["test_sha256"],
    "selected_epoch": selected["epoch"],
    "selected_step": step,
    "completed_epochs": b["run"]["train_metrics"]["epoch"],
    "paired": paired,
    "validation_goals": goal_results,
    "macro_test_v1": a["macro3_mae"],
    "macro_test_v2": b["macro3_mae"],
}
(OUT / "COMPARISON_ANALYSIS.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
)
font = FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams.update(
    {
        "font.family": font.get_name(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
navy = "#142438"
teal = "#008C82"
orange = "#D96A43"


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(FIG / (stem + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(FIG / (stem + ".svg"), bbox_inches="tight")
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(11.8, 4.4))
for ax, key in zip(axes.flat, ["overall", "middle", "low", "high"]):
    row = paired[key]
    vals = [row["v1_mae"], row["v2_mae"]]
    bars = ax.barh(
        ["v1", "v2"],
        vals,
        color=[navy, teal if row["change"] < 0 else orange],
        height=0.5,
    )
    ax.invert_yaxis()
    for bar, v in zip(bars, vals):
        ax.text(
            v + max(vals) * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.5f}",
            va="center",
        )
    ax.set(
        xlim=(0, max(vals) * 1.38),
        xlabel="test MAE",
        title=f"{labels[key]}: {row['relative_change_percent']:+.1f}% {'개선' if row['change'] < 0 else '악화'}",
    )
    ax.grid(axis="x", alpha=0.15)
save(fig, "v1_v2_test_comparison")
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
epochs = b["epochs"]
xs = [e["epoch"] for e in epochs]
for ax, k, label in zip(
    axes,
    ["eval_mae", "eval_middle_mae", "eval_macro_mae"],
    ["전체 validation MAE", "중간 validation MAE", "macro validation MAE"],
):
    ys = [e[k] for e in epochs]
    ax.plot(xs, ys, "o-", color=teal)
    ax.axvline(selected["epoch"], ls="--", color=orange, label="최종 선택: epoch 4")
    for x, y in zip(xs, ys):
        ax.annotate(
            f"{y:.4f}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set(xticks=xs, ylim=(0, max(ys) * 1.28), xlabel="epoch", title=label)
    ax.grid(alpha=0.15)
axes[-1].legend(frameon=False, fontsize=9)
save(fig, "v2_checkpoint_selection")
fig, ax = plt.subplots(figsize=(10, 3.5))
ks = ["low", "middle", "high"]
vs = [paired[k]["contribution_to_overall_change"] for k in ks]
bars = ax.barh(
    [labels[k] for k in ks], vs, color=[orange if v > 0 else teal for v in vs]
)
ax.axvline(0, color=navy, lw=1)
for bar, v in zip(bars, vs):
    ax.text(
        v + (0.0001 if v > 0 else -0.0001),
        bar.get_y() + bar.get_height() / 2,
        f"{v:+.6f}",
        ha="left" if v > 0 else "right",
        va="center",
    )
ax.set(
    xlim=(min(vs) * 1.6, max(vs) * 1.25),
    xlabel="표본 비중 × 구간 MAE 변화",
    title=f"전체 MAE 변화 {delta.mean():+.6f}의 구간별 기여",
)
save(fig, "v1_v2_error_contribution")
fig, ax = plt.subplots(figsize=(10.5, 3.7))
qs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.65]
x = np.arange(len(qs))
for offset, v, label, c in [
    (-0.25, q, "원본 라벨", "#B9C8D7"),
    (0, p1, "v1 평균 예측", navy),
    (0.25, p2, "v2 평균 예측", teal),
]:
    ax.bar(x + offset, [v[q == z].mean() for z in qs], 0.24, label=label, color=c)
ax.set(
    xticks=x,
    xticklabels=[f"{z:g}\n(n={(q == z).sum()})" for z in qs],
    ylim=(0, 0.85),
    ylabel="평균 점수",
    title="주요 중간 라벨별 예측 변화",
)
ax.legend(frameon=False, ncol=3)
save(fig, "v1_v2_middle_labels")

lines = [
    "# v1·v2 파인튜닝 결과 분석 보고서",
    "",
    "작성일: 2026-10-08 · 동일 데이터 names-v001 · test-001",
    "",
    "## 1. 결론",
    "",
    "**v2는 중간 점수 재현을 크게 개선했지만, 전체·낮음·높음 구간의 오차가 증가했다. 사전에 정한 전체 성능 상한을 만족하지 않아 v1을 대체할 최종 모델로 채택하기에는 목표 미달이다.**",
    "",
    f"- 중간 test MAE: {paired['middle']['v1_mae']:.6f} → {paired['middle']['v2_mae']:.6f}, 약 {-paired['middle']['relative_change_percent']:.1f}% 감소.",
    f"- 세 구간 동등 평균 test MAE: {a['macro3_mae']:.6f} → {b['macro3_mae']:.6f}, 약 {(1 - b['macro3_mae'] / a['macro3_mae']) * 100:.1f}% 감소.",
    f"- 전체 test MAE: {paired['overall']['v1_mae']:.6f} → {paired['overall']['v2_mae']:.6f}, 약 {paired['overall']['relative_change_percent']:.1f}% 증가.",
    "- 중간 MAE와 macro MAE의 validation 목표는 달성했지만 전체·낮음·높음의 상한은 모두 미달했다.",
    "- v2는 5 epoch를 완료했지만 final에는 **epoch 4, step 15,688**의 checkpoint가 저장됐다. 최종 평가값은 이 모델의 값이다.",
    "",
    "## 2. 비교 조건과 근거",
    "",
    "v1은 `v001_baseline_20261008`, v2는 `v002_balanced_try01`이다. 사용자 원본의 한국어 작명·표기 패턴 점수를 유지했다. 기본 모델 revision·train/validation/test 해시와 test 문자열·라벨·group ID가 일치하는지 확인한 뒤 같은 문자열의 오차를 짝지어 비교했다.",
    "",
    "| 항목 | v1 | v2 |",
    "|---|---|---|",
    "| 기본 모델 | Qwen3-0.6B-Base | 동일 |",
    "| LoRA | rank 16, q/k/v/o | 동일 |",
    "| train 자료 | 502,015건 | 동일 |",
    "| validation / test | 각 62,751건 | 동일 |",
    "| GPU / batch | A100 80GB 2장, 전역 128 | 동일 |",
    "| 낮음/중간/높음 가중치 | 1/1/1 | 1/20/3 |",
    "| train 손실 | BCE | 가중 (BCE + MSE) |",
    "| 시작 학습률 | 0.0002 | 0.0001 |",
    "| 최대·실제 epoch | 3 / 3 | 5 / 5 |",
    "| checkpoint 선택 | validation BCE | validation macro MAE |",
    "| seed | 42 | 42 |",
    "",
    "여러 요소를 함께 바꿨으므로 개선의 원인을 가중치·MSE·학습률·epoch·선택 지표 각각으로 분리해 입증할 수는 없다. validation/test의 BCE는 두 실행 모두 비가중 원래 BCE라 비교할 수 있다. train loss는 서로 다른 목적함수라 직접 비교하지 않는다.",
    "",
    "## 3. 최종 test 비교",
    "",
    "| 지표 | v1 | v2 | 변화 | 판단 |",
    "|---|---:|---:|---:|---|",
]
for key in ["overall", "low", "middle", "high"]:
    d = paired[key]
    lines.append(
        f"| {labels[key]} MAE | {d['v1_mae']:.6f} | {d['v2_mae']:.6f} | {d['relative_change_percent']:+.1f}% | {'개선' if d['change'] < 0 else '악화'} |"
    )
for label, u, v in [
    ("macro MAE", a["macro3_mae"], b["macro3_mae"]),
    ("RMSE", a["test"]["metrics"]["test_rmse"], b["test"]["metrics"]["test_rmse"]),
    (
        "soft BCE",
        a["test"]["metrics"]["test_soft_bce"],
        b["test"]["metrics"]["test_soft_bce"],
    ),
]:
    lines.append(
        f"| {label} | {u:.6f} | {v:.6f} | {(v / u - 1) * 100:+.1f}% | {'개선' if v < u else '악화'} |"
    )
lines += [
    "",
    "![v1·v2 test 비교](figures/v1_v2_test_comparison.png)",
    "",
    "MAE는 라벨과 예측 점수의 차이다. “정확도 98.8%” 같은 백분율로 바꾸어 해석하지 않는다. macro MAE는 낮음·중간·높음 구간 MAE를 동일 비중으로 평균내므로 중간 구간 개선이 크게 반영된다. 실제 test의 전체 MAE는 원래 표본 비중대로 평균낸 값이다.",
    "",
    "### 짝지은 오차 변화와 표본 변동",
    "",
    f"같은 중간 구간 문자열을 짝지어 비교하면 **{paired['middle']['improved_fraction'] * 100:.2f}%에서 v2의 절대오차가 v1보다 작았다.** 따라서 평균 개선이 극소수 이름의 변화에만 의존한 것은 아니다.",
    "",
    "| 구간 | v2−v1 MAE | 변화의 bootstrap 95% 구간 |",
    "|---|---:|---|",
]
for key in ["overall", "low", "middle", "high"]:
    d = paired[key]
    lo, hi = d["change_bootstrap95"]
    lines.append(f"| {labels[key]} | {d['change']:+.6f} | {lo:+.6f} ~ {hi:+.6f} |")
lines += [
    "",
    "동일 문자열의 두 절대오차 차이를 짝지어 복원추출한 bootstrap 300회, seed 20261008이다. 이번 test 표본 변동의 참고값이며 학습 seed 변화·도메인 변화·라벨 불확실성까지 포함하지 않는다.",
    "",
    "## 4. 중간 구간은 어떻게 좋아졌나?",
    "",
    "| 항목 | v1 | v2 |",
    "|---|---:|---:|",
]
for label, k, percent in [
    ("평균 예측−라벨 편향", "signed_bias", False),
    ("중앙 절대오차", "median_error", False),
    ("오차 ≤ 0.05 비율", "within_005", True),
    ("오차 ≤ 0.1 비율", "within_01", True),
    ("95 percentile 절대오차", "p95_error", False),
]:
    u = a["groups"]["middle"][k]
    v = b["groups"]["middle"][k]
    lines.append(
        f"| {label} | {u * 100:.2f}% | {v * 100:.2f}% |"
        if percent
        else f"| {label} | {u:.6f} | {v:.6f} |"
    )
lines += [
    "",
    f"중간 1,204건 중 예측이 0.1 이하 또는 0.9 이상으로 치우친 건수는 {a['middle_extreme_predictions']} → {b['middle_extreme_predictions']}건이다. 오차가 0.2를 넘는 건수는 {a['middle_over_02_error']} → {b['middle_over_02_error']}건으로 줄었다.",
    "",
    "![주요 중간 라벨의 평균 예측](figures/v1_v2_middle_labels.png)",
    "",
    "과소 예측 편향은 완화됐고 중간 점수의 허용오차 내 비율도 증가했다. 다만 95 percentile 오차는 아직 크다. 평균 예측이 목표에 가까워졌다는 것만으로 모든 개별 이름이 정밀하게 맞는다고 판단하지 않는다.",
    "",
    "## 5. 왜 전체 오차는 나빠졌나?",
    "",
    "| 구간 | test 비중 | 구간 MAE 변화 | 전체 MAE 변화에 대한 기여 |",
    "|---|---:|---:|",
]
for key in ["low", "middle", "high"]:
    d = paired[key]
    lines.append(
        f"| {labels[key]} | {a['groups'][key]['sample_share'] * 100:.2f}% | {d['change']:+.6f} | {d['contribution_to_overall_change']:+.6f} |"
    )
lines += [
    "",
    "![전체 MAE 변화의 분해](figures/v1_v2_error_contribution.png)",
    "",
    "전체 MAE 변화는 구간 표본 비중×구간 MAE 변화의 합이다. 전체의 94.04%를 차지하는 낮은 구간의 오차 증가가 중간 구간의 개선보다 크게 반영됐다. v2 목적함수에서 중간 구간에 더 큰 비중을 준 결과와 일관되지만, 이 관찰만으로 가중치가 유일한 원인이라고 확정할 수는 없다.",
    "",
    f"v2 낮음 구간의 평균 예측−라벨 편향은 {b['groups']['low']['signed_bias']:+.6f}이며 v1은 {a['groups']['low']['signed_bias']:+.6f}였다. 전체 오차 중 낮음의 비중은 {a['groups']['low']['error_share'] * 100:.2f}% → {b['groups']['low']['error_share'] * 100:.2f}%로 늘었다.",
    "",
    "## 6. 사전 목표 달성 여부",
    "",
    "| validation 기준 | 사전 상한 | v2 final 실측 | 달성 |",
    "|---|---:|---:|---|",
]
for g in goal_results:
    lines.append(
        f"| {g['metric']} | {g['target']:.6f} | {g['value']:.6f} | {'달성' if g['passed'] else '미달'} |"
    )
lines += [
    "",
    "test 중간 MAE 상한 0.145는 달성했다. test 전체 MAE 상한 0.009는 미달했다. **일부 개선 목표는 달성했으나 모든 채택 조건은 충족하지 못했다.** 전체 평균 오차를 중요하게 보는 기존 용도에서는 v1을 유지하고 v2는 중간 구간 개선의 근거와 후속 비교 후보로 보관하는 것이 타당하다.",
    "",
    "새 입력의 실제 라벨 구간은 알 수 없으므로 “정답이 중간인 이름에만 v2를 적용한다”는 방식은 실사용 전략이 아니다. 모델의 출력만으로 구간을 나눌 경우에는 별도 검증이 필요하다.",
    "",
    "## 7. v2 학습 추이와 final의 정확한 의미",
    "",
    "| epoch | step | 전체 val MAE | 낮음 | 중간 | 높음 | macro MAE | 선택 |",
    "|---:|---:|---:|---:|---:|---:|---:|---|",
]
for e in b["epochs"]:
    lines.append(
        f"| {e['epoch']:g} | {e['step']:,} | {e['eval_mae']:.6f} | {e['eval_low_mae']:.6f} | {e['eval_middle_mae']:.6f} | {e['eval_high_mae']:.6f} | {e['eval_macro_mae']:.6f} | {'final' if e['step'] == step else '—'} |"
    )
lines += [
    "",
    "![epoch별 선택 지표](figures/v2_checkpoint_selection.png)",
    "",
    "중간 MAE는 epoch 3이 가장 낮고, macro MAE는 epoch 4가 가장 낮으며, 전체 MAE와 BCE는 epoch 5가 가장 낮다. 이는 선택 기준에 따라 저장할 모델이 달라진다는 실제 사례다. 5 epoch를 완료한 뒤 best를 다시 불러왔으므로 `model_metadata.json`의 평가 결과에 `epoch: 5`가 있어도 가중치는 4 epoch 모델이다. 이 판단은 trainer_state의 `best_model_checkpoint`와 해당 step의 로그로 확인했다.",
    "",
    "epoch 5의 validation 전체 MAE도 0.010998로 사전 상한 0.009보다 높다. 마지막 checkpoint로 바꾸는 것만으로 이번 상한 미달이 해결되는 것은 아니다. test 재평가는 하지 않았다.",
    "",
    "## 8. 개선·악화가 큰 실제 사례",
    "",
    "같은 test 문자열의 사용자 라벨을 그대로 비교한다. 극단 사례는 전체 분포를 대표하지 않는다.",
    "",
    "| 방향 | 문자열 | 라벨 | v1 예측 | v2 예측 | 절대오차 변화 |",
    "|---|---|---:|---:|---:|---:|",
]
for direction, indices in [
    ("개선", np.argsort(delta)[:5]),
    ("악화", np.argsort(delta)[-5:][::-1]),
]:
    for i in indices:
        lines.append(
            f"| {direction} | {new[int(i)]['text']} | {q[i]:.2f} | {p1[i]:.4f} | {p2[i]:.4f} | {delta[i]:+.4f} |"
        )
lines += [
    "",
    "## 9. 시간·자원 비교",
    "",
    "| 항목 | v1 | v2 |",
    "|---|---:|---:|",
    f"| Trainer 학습 시간 | {a['run']['train_metrics']['train_runtime'] / 60:.2f}분 | {b['run']['train_metrics']['train_runtime'] / 60:.2f}분 |",
    f"| 처리량 | {a['run']['train_metrics']['train_samples_per_second']:.2f} samples/s | {b['run']['train_metrics']['train_samples_per_second']:.2f} samples/s |",
    f"| rank 0 peak allocated VRAM | {a['run']['peak_vram_gib_rank0']:.3f}GiB | {b['run']['peak_vram_gib_rank0']:.3f}GiB |",
    "| LoRA+head 저장 파라미터 | 4,588,544 | 4,588,544 |",
    "",
    "VRAM은 PyTorch tensor 할당의 rank 0 최고값이다. GPU 전체 사용량이나 rank 1 peak, 최소 요구량이 아니다. 학습 시간은 Trainer 범위이며 다운로드·전체 준비 시간을 포함하지 않는다. 5 epoch 실행으로 총 시간이 늘었고 처리량은 비슷했다.",
    "",
    "## 10. 다음 실험 방향",
    "",
    "1. 중간 가중치를 20에서 5~10 수준으로 낮추고, 다른 변경을 고정하여 낮음 구간의 오차를 얼마나 회복하는지 비교한다.",
    "2. checkpoint는 전체 validation MAE ≤ 0.009 및 구간별 상한을 만족한 후보 중 macro MAE가 낮은 것을 선택하는 제약을 검토한다. 이번 실행은 이 제약을 만족하는 epoch가 없었다.",
    "3. MSE 계수 1.0과 더 작은 계수를 별도 비교해 변화 원인을 분리한다. 이미 정답 구간별로 학습 비중이 달라지므로 출력 점수의 분포 변화도 함께 관찰한다.",
    "4. 표기 변화 평가·다른 seed·문자 n-gram 회귀 기준선을 추가한다. v1/v2 예측의 혼합도 validation에서 비교할 수 있지만 개선을 보장하지 않는다.",
    "5. 다음 후보 선택은 validation에서 하고, 여러 test 결과를 본 뒤의 최종 확증에는 새 holdout을 사용한다.",
    "",
    "이번 요청에서는 후속 학습이나 새 GPU 평가를 실행하지 않았다. 완료된 학습 로그와 저장된 test 예측으로 통계·차트·보고서·PPT를 생성했다.",
    "",
    "## 11. 산출물·재현",
    "",
    "- 개별 v2 분석: [RESULTS_ANALYSIS.json](RESULTS_ANALYSIS.json)",
    "- 짝지은 비교 분석: [COMPARISON_ANALYSIS.json](COMPARISON_ANALYSIS.json)",
    "- test 수치: [metrics.json](../../evaluation/test-001/metrics.json)",
    "- 고정 v2 설정: [EXPERIMENT.md](../../EXPERIMENT.md)",
    "- 비교 PPT: [NameClassifier_V1_V2_Comparison.pptx](../../presentations/NameClassifier_V1_V2_Comparison.pptx)",
    "- 생성 코드: `tools/build_v1_v2_report.py` (프로젝트 루트)",
    f"- test SHA256: `{b['test']['test_sha256']}`",
    "",
]
(OUT / "V1_V2_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")

# Preserve baseline slides; add a dedicated comparison section to its first 7 process slides.
prs = Presentation(B / "presentations/NameClassifier_Finetuning_Overview.pptx")
while len(prs.slides) > 7:
    sid = prs.slides._sldIdLst[-1]
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
for s in prs.slides:
    for shape in s.shapes:
        if shape.has_text_frame:
            for para in shape.text_frame.paragraphs:
                for run in para.runs:
                    run.text = run.text.replace("/ 12", "/ 15").replace(
                        "3 epoch 완료  |  별도 test 62,751건 평가",
                        "v1 기준 설계 + v2 개선 실험 비교  |  동일 test 62,751건",
                    )
    s.notes_slide.notes_text_frame.text += "\n이 슬라이드는 v1의 기준 학습 구조를 설명한다. v2의 변경과 최종 비교는 8~15장에서 설명한다."
C = {
    "bg": "F4F6FA",
    "ink": "142438",
    "muted": "60748B",
    "teal": "008C82",
    "orange": "D96A43",
    "white": "FFFFFF",
    "light": "E5F4F0",
    "peach": "FCEFE7",
}


def text(s, x, y, w, h, value, size=18, c="ink", bold=False):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.text = line
        p.font.name = "NanumGothic"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(C[c])


def rect(s, x, y, w, h, c):
    sh = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(C[c])
    sh.line.fill.background()


def slide(title, subtitle, detail):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor.from_string(C["bg"])
    text(s, 0.75, 0.5, 11.8, 0.36, "V1 → V2  /  RESULTS & ANALYSIS", 11, "teal", True)
    text(s, 0.75, 1.0, 11.8, 0.67, title, 28, bold=True)
    text(s, 0.75, 1.8, 11.8, 0.6, subtitle, 15, "muted")
    text(
        s,
        0.75,
        7.03,
        11.8,
        0.25,
        f"동일 test-001 62,751건  ·  2026.10.08  ·  {len(prs.slides):02d} / 15",
        10,
        "muted",
    )
    s.notes_slide.notes_text_frame.text = (
        detail + "\n상세 보고서: " + str(OUT / "V1_V2_COMPARISON.md")
    )
    return s


s = slide(
    "v2는 중간 점수 개선을 목표로 학습 비중을 바꿨습니다",
    "데이터·기본 모델·LoRA는 유지하고 손실과 선택 기준을 조정했습니다.",
    "train weight1/20/3, BCE+MSE1, 시작 lr1e-4, 최대5epoch. v1은 동일분포에서비가중BCE,lr2e-4,3epoch,선택BCE. 여러요소를동시에바꿔원인별효과는분리되지않는다.",
)
for i, (label, value) in enumerate(
    [
        ("손실 가중치", "낮음 / 중간 / 높음\n1 / 20 / 3"),
        ("연속 점수 학습", "가중 BCE + MSE\nMSE 계수 1.0"),
        ("모델 선택", "세 구간 MAE 평균\nmacro MAE 최소"),
    ]
):
    x = 0.8 + i * 4.18
    rect(s, x, 2.8, 3.9, 2.2, "white")
    text(s, x + 0.23, 3.08, 3.44, 0.5, label, 20, "teal", True)
    text(s, x + 0.23, 3.85, 3.44, 0.9, value, 20)
rect(s, 0.8, 5.5, 11.76, 0.9, "light")
text(
    s,
    1.05,
    5.71,
    11.25,
    0.49,
    "학습률 0.0001  ·  최대 5 epoch  ·  GPU 0·1  ·  전역 batch 128",
    20,
    "teal",
    True,
)
s = slide(
    "5 epoch를 완료하고, 4 epoch 모델을 선택했습니다",
    "중간·macro·전체 MAE가 가장 좋은 epoch는 서로 다릅니다.",
    "best checkpoint-15688 epoch4 macro .0571047. epoch5 전체MAE .010998로더낮으나 macro .058815로악화. epoch3 중간MAE .114340이최저. finalmetadata epoch5는완료epoch표시이고가중치는4epoch. metadata지표와epoch4로그일치.",
)
s.shapes.add_picture(
    str(FIG / "v2_checkpoint_selection.png"),
    Inches(0.8),
    Inches(2.55),
    width=Inches(11.76),
)
text(
    s,
    0.8,
    6.18,
    11.76,
    0.53,
    "final = checkpoint-15688  ·  선택 기준: validation macro MAE 0.05710",
    19,
    "teal",
    True,
)
s = slide(
    "중간 MAE는 38.6% 개선, 전체 MAE는 46.4% 악화",
    "점수 구간별 개선과 악화를 함께 판단해야 합니다.",
    "test 중간 .193881→.118973, 전체 .008180→.011975, 낮음 .003359→.008566, 높음 .032214→.040540. macro .076485→.056026 26.75%개선. 전체RMSE와BCE악화. 모든구간성능향상은아니다.",
)
s.shapes.add_picture(
    str(FIG / "v1_v2_test_comparison.png"),
    Inches(1.55),
    Inches(2.48),
    width=Inches(10.15),
)
s = slide(
    "중간 구간의 과소 예측과 극단 점수가 줄었습니다",
    "사용자 라벨에 더 가까운 점수를 주는 비율이 높아졌습니다.",
    "중간오차<=.05 15.37→38.79%, <=.1 28.82→60.55%. 편향-.102537→-.033570. 극단pred348→124, err>.2 525→241. 꼬리오차는여전히커모든입력이정밀하지않다.",
)
s.shapes.add_picture(
    str(FIG / "v1_v2_middle_labels.png"), Inches(1.35), Inches(2.55), width=Inches(10.6)
)
text(
    s,
    0.82,
    6.45,
    11.7,
    0.39,
    "오차 ≤ 0.1: 28.82% → 60.55%  ·  평균 편향: −0.10254 → −0.03357",
    18,
    "teal",
    True,
)
s = slide(
    "낮음 구간의 오차 증가가 전체 평균을 끌어올렸습니다",
    "94.04%인 낮음 구간의 작은 변화도 전체 지표에는 크게 반영됩니다.",
    "전체MAE변화는표본비중×구간MAE변화합이다. 가중학습과일관되나가중치가유일한원인이라는인과확증은아니다. 낮음편향+.002567→+.008003. pairedbootstrap 같은test표본불확실성만반영한다.",
)
s.shapes.add_picture(
    str(FIG / "v1_v2_error_contribution.png"),
    Inches(1.4),
    Inches(2.55),
    width=Inches(10.5),
)
text(
    s,
    0.82,
    6.36,
    11.7,
    0.43,
    f"중간 개선 기여 {paired['middle']['contribution_to_overall_change']:+.5f}보다 낮음 악화 기여 {paired['low']['contribution_to_overall_change']:+.5f}가 큽니다.",
    18,
    "orange",
    True,
)
s = slide(
    "중간 개선 목표는 달성했지만 전체 채택 조건은 미달입니다",
    "학습 전에 설정한 validation 상한과 실제 final 수치를 비교했습니다.",
    "사전목표 중간<=.14 macro<=.06통과, 전체<=.009 낮음<=.0045 높음<=.035실패. test 중간<=.145통과 전체<=.009실패. 목표를결과에맞게수정하지않는다.",
)
for i, g in enumerate(goal_results):
    y = 2.6 + i * 0.67
    rect(s, 0.8, y, 11.76, 0.56, "light" if g["passed"] else "peach")
    text(s, 1.02, y + 0.08, 3.1, 0.4, g["metric"], 17, bold=True)
    text(
        s,
        4.25,
        y + 0.08,
        3.45,
        0.4,
        f"상한 {g['target']:.4f}  /  실제 {g['value']:.4f}",
        17,
    )
    text(
        s,
        10.9,
        y + 0.08,
        1.25,
        0.4,
        "달성" if g["passed"] else "미달",
        17,
        "teal" if g["passed"] else "orange",
        True,
    )
text(
    s,
    0.82,
    6.45,
    11.7,
    0.33,
    "판단: 일부 목적은 개선했지만, 전체 성능까지 유지하는 최종 모델 목표는 미달",
    17,
    "orange",
    True,
)
s = slide(
    "학습 시간은 53.8분, VRAM 할당 최고값은 동일했습니다",
    "v1과 같은 모델·LoRA·batch를 사용하고 학습 횟수를 늘렸습니다.",
    "Trainer v1 1911.2초31.85분,v2 3229.6254초53.83분. throughput788.01→777.203samples/s. rank0 peakallocated4.124487GiB동일, CUDA전체memory가아님. adapter4.59Mparams. trainloss서로다른목적함수여서직접비교하지않는다.",
)
for i, (label, u, v) in enumerate(
    [
        ("학습 시간", "31.85분", "53.83분"),
        ("학습 처리량", "788.01 /s", "777.20 /s"),
        ("rank 0 peak allocated", "4.124 GiB", "4.124 GiB"),
    ]
):
    x = 0.8 + i * 4.18
    rect(s, x, 2.75, 3.9, 2.45, "white")
    text(s, x + 0.22, 3.0, 3.46, 0.5, label, 16, "muted", True)
    text(s, x + 0.22, 3.68, 3.46, 1.1, f"v1  {u}\nv2  {v}", 23, "teal", True)
text(
    s,
    0.82,
    5.75,
    11.7,
    0.7,
    "VRAM은 PyTorch tensor 할당의 rank 0 실측입니다.\nGPU 전체 사용량·rank 1 peak·최소 요구량을 의미하지 않습니다.",
    17,
    "muted",
)
s = slide(
    "v1을 보존하고, v2는 중간 점수 개선 후보로 보관합니다",
    "다음 비교는 중간 개선과 낮음 구간 성능 회복을 함께 목표로 합니다.",
    "후속제안 중간weight5~10, 다른변경고정비교, validation상한만족한checkpoint중macro최소선택, MSEablation, 문자모델baseline및seed표기변화평가. 실제정답구간은추론시없으므로true중간입력에만v2routing안됨. test개발사용에따른bias새holdout필요. 새학습평가안함. 저장예측분석만수행.",
)
for i, (label, body) in enumerate(
    [
        ("01  가중치 완화", "중간 20 → 5~10 비교\n낮음 오차 회복 여부 확인"),
        ("02  선택 조건", "전체·구간 상한을 만족한\n모델 중 macro MAE 선택"),
        ("03  원인·안정성", "MSE 단독 비교·seed 반복\n표기 변화·문자 모델 기준선"),
    ]
):
    x = 0.8 + i * 4.18
    rect(s, x, 2.7, 3.9, 2.24, "white")
    text(s, x + 0.23, 2.98, 3.44, 0.5, label, 20, "teal", True)
    text(s, x + 0.23, 3.71, 3.44, 0.97, body, 17)
rect(s, 0.8, 5.45, 11.76, 1.0, "ink")
text(
    s,
    1.04,
    5.68,
    11.28,
    0.53,
    "중간 점수 개선 확인  ·  전체 성능 목표 미달  ·  추가 균형 조정 필요",
    20,
    "white",
    True,
)
prs.core_properties.title = "한국어 이름 패턴 LLM 파인튜닝: v1·v2 결과 비교"
prs.save(R / "presentations/NameClassifier_V1_V2_Comparison.pptx")
(R / "presentations/NameClassifier_V1_V2_Notes.txt").write_text(
    "\n\n".join(
        f"[{i + 1:02d}]\n{s.notes_slide.notes_text_frame.text}"
        for i, s in enumerate(prs.slides)
    ),
    encoding="utf-8",
)
print(OUT / "V1_V2_COMPARISON.md")
print(R / "presentations/NameClassifier_V1_V2_Comparison.pptx")
print("slides:", len(prs.slides))
