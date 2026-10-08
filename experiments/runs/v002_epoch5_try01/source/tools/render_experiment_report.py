"""Create a per-evaluation Markdown report and optional six-slide results PPTX."""

import argparse
from pathlib import Path
from experiments import read, run_path, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--pptx", action="store_true")
    args = parser.parse_args()
    folder = run_path(args.run)
    evaluation = name(args.evaluation)
    out = folder / "analysis" / evaluation
    a = read(out / "RESULTS_ANALYSIS.json")
    if a["run_id"] != args.run or a["evaluation_id"] != evaluation:
        raise ValueError("Analysis does not belong to this run/evaluation")
    config = read(folder / "config.json")
    report = out / "RESULTS.md"
    target = folder / "presentations" / f"{args.run}_{evaluation}_results.pptx"
    if report.exists() or (args.pptx and target.exists()):
        raise FileExistsError(
            "Preserve existing outputs; use another evaluation ID for a new report"
        )
    # Resolve optional dependency before writing anything.
    if args.pptx:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
    lines = [
        f"# {args.run}: 결과 보고서",
        "",
        f"평가 ID: `{evaluation}` · 데이터: `{config['dataset']}`",
        "",
        "## 학습 설정",
        "",
        "```json",
        __import__("json").dumps(config, ensure_ascii=False, indent=2),
        "```",
        "",
        "## validation 추이",
        "",
        "| epoch | 전체 MAE | 중간 MAE | soft BCE |",
        "|---:|---:|---:|---:|",
    ]
    for e in a["epochs"]:
        lines.append(
            f"| {e['epoch']:g} | {e['eval_mae']:.6f} | {e['eval_middle_mae']:.6f} | {e['eval_soft_bce']:.6f} |"
        )
    lines += [
        "",
        "![validation 변화](figures/epoch_trends.png)",
        "",
        "## 최종 test",
        "",
        "| 구간 | 수 | MAE | 표본 비중 | 절대오차 기여도 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, label in [
        ("overall", "전체"),
        ("low", "낮음"),
        ("middle", "중간"),
        ("high", "높음"),
    ]:
        g = a["groups"][k]
        lines.append(
            f"| {label} | {g['n']:,} | {g['mae']:.6f} | {g['sample_share'] * 100:.2f}% | {g['error_share'] * 100:.2f}% |"
        )
    overall = a["groups"]["overall"]
    mid = a["groups"]["middle"]
    lines += [
        "",
        "![구간별 오차](figures/test_group_mae.png)",
        "",
        f"전체 MAE는 {overall['mae']:.6f}, 중간 MAE는 {mid['mae']:.6f}다. 전체 평균과 중간 구간의 품질을 함께 판단한다. 중간 구간의 평균 예측−라벨 차이는 {mid['signed_bias']:+.6f}다.",
        "",
        "![오차 기여도](figures/error_contribution.png)",
        "",
        "## 단순 기준선",
        "",
        "| 방식 | MAE | RMSE |",
        "|---|---:|---:|",
    ]
    for k, label in [
        ("zero", "항상 0"),
        ("train_mean", "train 평균 상수"),
        ("model", "학습 모델"),
    ]:
        b = a["baselines"][k]
        lines.append(f"| {label} | {b['mae']:.6f} | {b['rmse']:.6f} |")
    run = a["run"]
    tm = run["train_metrics"]
    lines += [
        "",
        "![기준선](figures/baseline_comparison.png)",
        "",
        "## 자원과 해석 범위",
        "",
        f"- Trainer 학습 시간: {tm['train_runtime'] / 60:.2f}분; world_size {run['world_size']}; 정밀도 {run['precision']}.",
        f"- rank 0 peak allocated VRAM: {run['peak_vram_gib_rank0']:.3f}GiB. GPU 전체 사용량 또는 최소 요구량이 아니다.",
        "- 구간: 낮음 q≤0.1, 중간 0.1<q<0.9, 높음 q≥0.9.",
        "- MAE는 점수 차이이며 정확도 백분율이 아니다. 출력은 보정된 확률이 아니다.",
        "- 무작위 분할의 같은 데이터 분포 평가다. 외부 표기 변화와 다른 seed 안정성은 별도 검증이 필요하다.",
        "- 불균형이 원인인지는 가중치·sampling 비교 실험으로 확인한다. 실험 선택은 validation으로 한다.",
        "",
        f"test SHA256: `{a['test']['test_sha256']}`",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)
    if not args.pptx:
        return
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def slide(title, body="", figure=None):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = RGBColor.from_string("F4F6FA")

        def text(x, y, w, h, value, size):
            box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
            box.text_frame.word_wrap = True
            for i, line in enumerate(value.split("\n")):
                p = (
                    box.text_frame.paragraphs[0]
                    if i == 0
                    else box.text_frame.add_paragraph()
                )
                p.text = line
                p.font.name = "NanumGothic"
                p.font.size = Pt(size)
                p.font.color.rgb = RGBColor.from_string("142438")
                p.space_after = Pt(12)

        text(0.7, 0.5, 12, 0.8, title, 28)
        if figure:
            s.shapes.add_picture(
                str(out / "figures" / figure),
                Inches(0.8),
                Inches(1.65),
                width=Inches(11.7),
                height=Inches(3.85),
            )
            text(0.8, 5.75, 11.7, 0.85, body, 18)
        else:
            text(0.8, 1.9, 11.7, 4.6, body, 22)
        text(
            0.8,
            7.04,
            11.7,
            0.25,
            f"{args.run}  |  {evaluation}  |  {len(prs.slides)} / 6",
            10,
        )
        s.notes_slide.notes_text_frame.text = (
            "상세 수치와 한계: " + str(report) + "\n" + body
        )

    slide(
        "한국어 이름 패턴 점수: 실험 결과",
        f"{args.run}\n{evaluation} · 데이터 {config['dataset']}\n전체 test MAE {overall['mae']:.6f}\n중간 구간 MAE {mid['mae']:.6f}\n출력은 사용자 패턴 라벨을 재현하는 0~1 점수입니다.",
    )
    slide(
        "학습 설정",
        f"기본 모델: {run['base_model']}\nLoRA rank {config['training']['lora_rank']} + scalar head\n계획 {config['training']['epochs']} epoch / 실제 {tm['epoch']:g} epoch\nGPU {run['world_size']}장, {run['precision']}, GPU당 batch {config['training']['batch_size']}\n학습 시간 {tm['train_runtime'] / 60:.2f}분\nrank 0 peak allocated VRAM {run['peak_vram_gib_rank0']:.3f}GiB (GPU 전체 사용량과 다름)",
    )
    slide(
        "epoch별 validation",
        "전체 평균과 중간 구간 추이를 함께 보고 checkpoint를 선택합니다.",
        "epoch_trends.png",
    )
    slide(
        "최종 test: 점수 구간별 차이",
        f"전체 MAE {overall['mae']:.6f} · 중간 MAE {mid['mae']:.6f} · MAE는 정확도 백분율이 아닙니다.",
        "test_group_mae.png",
    )
    slide(
        "표본 비중과 오류 비중",
        f"중간 표본 {mid['sample_share'] * 100:.2f}% · 총 절대오차 기여도 {mid['error_share'] * 100:.2f}%",
        "error_contribution.png",
    )
    slide(
        "단순 기준선과 후속 비교",
        "가중치·sampling·손실·학습된 기준선을 validation에서 비교합니다. 같은 분포의 test만으로 외부 성능은 확정하지 않습니다.",
        "baseline_comparison.png",
    )
    target.parent.mkdir(exist_ok=True)
    prs.save(target)
    print(target)


if __name__ == "__main__":
    main()
