"""Analyze saved label scores and predictions; no fitting or model training."""

import json, math, struct
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import argparse
from experiments import run_path, read, check_dataset

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default="v001_baseline_20261008")
parser.add_argument(
    "--evaluation", help="Completed evaluation ID; defaults to the latest completed one"
)
args = parser.parse_args()
folder = run_path(args.run)
meta = read(folder / "run.json")
completed = [e["id"] for e in meta.get("evaluations", []) if e["status"] == "completed"]
evaluation_id = args.evaluation or (completed[-1] if completed else None)
if evaluation_id not in completed:
    raise ValueError("Choose a completed evaluation registered in run.json")
dataset = read(folder / "dataset.json")
check_dataset(dataset)
OUT = folder / "analysis" / evaluation_id
FIG = OUT / "figures"
if (OUT / "RESULTS_ANALYSIS.json").exists():
    raise FileExistsError(
        "Analysis already exists; preserve it or select a new evaluation"
    )
FIG.mkdir(parents=True, exist_ok=True)
run = read(folder / "model/final/run_config.json")
state = read(folder / "model/trainer_state.json")
metrics = read(folder / "evaluation" / evaluation_id / "metrics.json")
if metrics["test_sha256"] != dataset["splits"]["test"]["sha256"]:
    raise ValueError("Evaluation test hash differs from the registered dataset")
rows = [
    json.loads(x)
    for x in (folder / "evaluation" / evaluation_id / "predictions.jsonl").open()
]
y = np.array([r["pattern_score"] for r in rows])
p = np.array([r["predicted_score"] for r in rows])
z = np.array([r["logit"] for r in rows])
err = np.abs(p - y)
signed = p - y
low = y <= 0.1
high = y >= 0.9
mid = ~(low | high)
font = FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams.update(
    {
        "font.family": font.get_name(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)
colors = {
    "low": "#008C82",
    "middle": "#D96A43",
    "high": "#3277D4",
    "overall": "#142438",
}
epochs = [x for x in state["log_history"] if "eval_mae" in x]
train_count = 0
train_sum = 0
for line in Path(dataset["splits"]["train"]["path"]).open():
    r = json.loads(line)
    train_count += 1
    train_sum += r["pattern_score"]
mu = train_sum / train_count
bce = np.logaddexp(0, z) - y * z
entropy = np.zeros(len(y))
interior = (y > 0) & (y < 1)
entropy[interior] = -y[interior] * np.log(y[interior]) - (1 - y[interior]) * np.log1p(
    -y[interior]
)
rng = np.random.default_rng(20261008)


def stats(mask):
    a = err[mask]
    truth = y[mask]
    pred = p[mask]
    ci = np.quantile(
        [rng.choice(a, len(a), replace=True).mean() for _ in range(300)], [0.025, 0.975]
    )
    return {
        "n": int(mask.sum()),
        "sample_share": float(mask.mean()),
        "mae": float(a.mean()),
        "rmse": float(np.sqrt(np.mean(a * a))),
        "signed_bias": float((pred - truth).mean()),
        "median_error": float(np.median(a)),
        "p95_error": float(np.quantile(a, 0.95)),
        "p99_error": float(np.quantile(a, 0.99)),
        "within_005": float((a <= 0.05).mean()),
        "within_01": float((a <= 0.1).mean()),
        "error_share": float(a.sum() / err.sum()),
        "mae_bootstrap95": [float(x) for x in ci],
    }


groups = {
    k: stats(m)
    for k, m in [
        ("overall", np.ones(len(y), dtype=bool)),
        ("low", low),
        ("middle", mid),
        ("high", high),
    ]
}
label_groups = []
for q in sorted(set(y.tolist())):
    m = y == q
    label_groups.append(
        {
            "label": q,
            "n": int(m.sum()),
            "pred_mean": float(p[m].mean()),
            "pred_median": float(np.median(p[m])),
            "mae": float(err[m].mean()),
            "bias": float(signed[m].mean()),
            "pred_extreme_rate": float(((p[m] <= 0.1) | (p[m] >= 0.9)).mean()),
        }
    )
selected = np.flatnonzero(mid)[np.argsort(err[mid])[::-1]][:12]
worst = np.argsort(err)[::-1][:12]
header_path = folder / "model/final/adapter_model.safetensors"
with header_path.open("rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
params = sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__")
extreme = low | high
fp = int((low & (p >= 0.5)).sum())
fn = int((high & (p < 0.5)).sum())
tp = int((high & (p >= 0.5)).sum())
tn = int((low & (p < 0.5)).sum())
summary = {
    "run_id": args.run,
    "evaluation_id": evaluation_id,
    "run": run,
    "test": metrics,
    "epochs": epochs,
    "best_checkpoint": state.get("best_model_checkpoint"),
    "groups": groups,
    "train_mean_label": mu,
    "baselines": {
        "zero": {"mae": float(np.mean(y)), "rmse": float(np.sqrt(np.mean(y * y)))},
        "train_mean": {
            "mae": float(np.mean(np.abs(y - mu))),
            "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
            "soft_bce": float(np.mean(-y * np.log(mu) - (1 - y) * np.log1p(-mu))),
        },
        "model": {
            "mae": float(err.mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "soft_bce": float(bce.mean()),
        },
    },
    "entropy_lower_bound": float(entropy.mean()),
    "excess_soft_bce": float((bce - entropy).mean()),
    "macro3_mae": float(np.mean([groups[k]["mae"] for k in ["low", "middle", "high"]])),
    "middle_extreme_predictions": int((mid & ((p <= 0.1) | (p >= 0.9))).sum()),
    "middle_over_02_error": int((mid & (err > 0.2)).sum()),
    "label_groups": label_groups,
    "worst_errors": [rows[int(i)] for i in worst],
    "worst_middle_errors": [rows[int(i)] for i in selected],
    "adapter_saved_parameter_count": params,
    "adapter_file_bytes": header_path.stat().st_size,
    "extreme_label_threshold_check": {
        "threshold": 0.5,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "high_recall": tp / (tp + fn),
        "low_false_positive_rate": fp / (fp + tn),
        "precision": tp / (tp + fp),
        "excluded_middle": int(mid.sum()),
    },
}
(OUT / "RESULTS_ANALYSIS.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
)


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(FIG / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
for ax, (key, label, limit) in zip(
    axes,
    [
        ("eval_mae", "전체 validation MAE", 0.013),
        ("eval_middle_mae", "중간 점수 validation MAE", 0.25),
        ("eval_soft_bce", "validation soft BCE", 0.035),
    ],
):
    xs = [r["epoch"] for r in epochs]
    vs = [r[key] for r in epochs]
    ax.plot(
        xs,
        vs,
        "o-",
        color=colors["middle"] if "middle" in key else colors["overall"],
        lw=2.3,
    )
    ax.set(xticks=xs, xlabel="Epoch", ylim=(0, max(limit, max(vs) * 1.15)), title=label)
    ax.grid(axis="y", alpha=0.2)
    for x, v in zip(xs, vs):
        ax.annotate(
            f"{v:.4f}",
            (x, v),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
fig.suptitle(f"{args.run}: epoch별 validation 변화", fontsize=15, y=1.05)
fig.tight_layout()
save(fig, "epoch_trends")

fig, ax = plt.subplots(figsize=(9, 4))
keys = ["overall", "low", "high", "middle"]
values = [groups[k]["mae"] for k in keys]
bars = ax.barh(
    ["전체", "낮음 (0~0.1)", "높음 (0.9~1)", "중간 (0.1~0.9 사이)"],
    values,
    color=[colors[k] for k in keys],
    height=0.55,
)
ax.invert_yaxis()
ax.set(
    xlim=(0, max(0.25, max(values) * 1.25)),
    xlabel="MAE (작을수록 좋음)",
    title=f"최종 test {len(rows):,}건의 점수 구간별 오차",
)
ax.grid(axis="x", alpha=0.2)
for bar, v in zip(bars, values):
    ax.text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center")
save(fig, "test_group_mae")

fig, ax = plt.subplots(figsize=(10, 3))
left = [0, 0]
for key, label in [("low", "낮음"), ("middle", "중간"), ("high", "높음")]:
    vals = [groups[key]["sample_share"] * 100, groups[key]["error_share"] * 100]
    ax.barh([1, 0], vals, left=left, color=colors[key], height=0.5, label=label)
    for j, v in enumerate(vals):
        if v > 8:
            ax.text(
                left[j] + v / 2,
                1 - j,
                f"{v:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    left = [left[j] + vals[j] for j in range(2)]
ax.set(
    yticks=[1, 0],
    yticklabels=["표본 수 비중", "총 절대오차 기여도"],
    xlim=(0, 100),
    xlabel="%",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
ax.set_title("적은 중간 점수 표본이 큰 오류를 만듭니다", pad=52)
save(fig, "error_contribution")

fig, ax = plt.subplots(figsize=(10, 4))
qs = [r for r in label_groups if 0.1 < r["label"] < 0.9]
xs = np.arange(len(qs))
ax.bar(xs - 0.19, [r["label"] for r in qs], 0.38, label="원본 라벨", color="#B9C8D7")
ax.bar(
    xs + 0.19,
    [r["pred_mean"] for r in qs],
    0.38,
    label="평균 예측",
    color=colors["middle"],
)
ax.set(
    xticks=xs,
    xticklabels=[f"{r['label']:g}\n(n={r['n']})" for r in qs],
    ylim=(0, 1),
    ylabel="점수",
    title="중간 목표 점수별 평균 예측과 라벨 비교",
)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
save(fig, "middle_label_means")

fig, ax = plt.subplots(figsize=(9, 3.8))
bases = summary["baselines"]
names = ["항상 0", "train 평균 상수", "학습한 모델"]
vs = [bases[k]["mae"] for k in ["zero", "train_mean", "model"]]
bars = ax.barh(names, vs, color=["#BBC7D5", "#8294A9", colors["overall"]], height=0.52)
ax.invert_yaxis()
ax.set(
    xlim=(0, max(vs) * 1.3),
    xlabel="test MAE",
    title="입력을 읽지 않는 단순 기준선보다 개선됐는가?",
)
ax.grid(axis="x", alpha=0.2)
for bar, v in zip(bars, vs):
    ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center")
save(fig, "baseline_comparison")
print(
    json.dumps(
        {
            k: summary[k]
            for k in [
                "groups",
                "baselines",
                "middle_extreme_predictions",
                "middle_over_02_error",
                "label_groups",
                "adapter_saved_parameter_count",
                "extreme_label_threshold_check",
            ]
        },
        ensure_ascii=False,
        indent=2,
    )
)
