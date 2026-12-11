"""Write evaluation/REPORT.md for one method from its saved evaluation folders.

    python tools/evaluation_report.py results/qwen3_lora --title "Qwen3-0.6B-Base + LoRA"

Reads `evaluation/<test>-<policy>/metrics.json`, `predictions.jsonl` and `truth.jsonl`, and
`evaluation/pcss/summary.json` when it exists. No model is loaded. All three methods get the same
report, so their numbers can be compared line by line.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

TESTS = {"shared-test": "Shared test set", "internal-test": "Internal test split"}
STRATA = {
    "class0_real_person": "Real people",
    "class0_generated_source": "Synthetic source",
    "class1_real_person": "Real people",
    "class1_generated_source": "Synthetic source",
    "class2_from_sources": "Found in the sources",
    "class2_synthetic_combination": "Synthetic combination",
}
FORMS = {
    "given_surname": "Given name + surname (Johnny Song)",
    "given_SURNAME": "Given name + uppercase surname (David KIM)",
    "given_korean_surname": "Given name + Korean given name + surname (Marc Sunbok Lee)",
    "given_initial_surname": "Given name + initial + surname (Calvin M. Jang)",
    "korean_given_surname": "Korean given name + given name + surname (Minsoo Daniel Kim)",
}


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def table(header, lines, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def f4(value):
    return "-" if value is None else f"{value:.4f}"


def grouped(truth, predicted, key):
    """Rows and three-class accuracy per value of `key(row)`."""
    count, right = Counter(), Counter()
    for row, p in zip(truth, predicted):
        k = key(row)
        if k is not None:
            count[k] += 1
            right[k] += row["pattern_class"] == p
    return {k: (count[k], right[k]) for k in count}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="results/<method> or runs/<method>")
    parser.add_argument("--title", required=True, help="name of the model")
    parser.add_argument(
        "--note", default="", help="one paragraph placed under the header"
    )
    args = parser.parse_args()
    folder = args.run / "evaluation"

    metrics = {
        f"{test}-{policy}": json.loads(
            (folder / f"{test}-{policy}/metrics.json").read_text(encoding="utf-8")
        )
        for test in TESTS
        for policy in ("include", "exclude")
        if (folder / f"{test}-{policy}/metrics.json").exists()
    }
    out = [f"# Evaluation report: {args.title}", ""]
    out.append(
        "Written by `tools/evaluation_report.py` from the files in this folder. Classes: 0 non-Korean, "
        "1 Korean, 2 Western given name + Korean surname. Binary decisions: include counts classes 1 "
        "and 2 as Korean, exclude counts class 1 only; the threshold is 0.5."
    )
    if args.note:
        out += ["", args.note]

    out += ["", "## Binary results", ""]
    lines = []
    for name, m in metrics.items():
        x = m["metrics"]
        lines.append(
            [
                f"`{name}`",
                f"{m['rows']:,}",
                f4(x["test_precision"]),
                f4(x["test_recall"]),
                f4(x["test_f1"]),
                f"{x['test_tp']:,}",
                f"{x['test_fp']:,}",
                f"{x['test_fn']:,}",
                f"{x['test_tn']:,}",
            ]
        )
    out.append(
        table(
            ["Evaluation", "Rows", "Precision", "Recall", "F1", "TP", "FP", "FN", "TN"],
            lines,
        )
    )

    out += ["", "## Three-class results", ""]
    lines, per_class = [], []
    for test, label in TESTS.items():
        m = metrics.get(f"{test}-include")
        if not m:
            continue
        t = m["three_class"]
        lines.append(
            [
                label,
                f"{m['rows']:,}",
                f4(t["accuracy"]),
                f4(t["macro_f1"]),
                f4(t["f1_class0"]),
                f4(t["f1_class1"]),
                f4(t["f1_class2"]),
            ]
        )
        for c in range(3):
            per_class.append(
                [
                    label,
                    c,
                    f"{t[f'count_class{c}']:,}",
                    f4(t[f"precision_class{c}"]),
                    f4(t[f"recall_class{c}"]),
                ]
            )
    out.append(
        table(
            [
                "Test set",
                "Rows",
                "Accuracy",
                "Macro F1",
                "F1 class 0",
                "F1 class 1",
                "F1 class 2",
            ],
            lines,
        )
    )
    out += [
        "",
        table(["Test set", "Class", "Rows", "Precision", "Recall"], per_class),
    ]
    for test, label in TESTS.items():
        m = metrics.get(f"{test}-include")
        if not m:
            continue
        cm = m["three_class"]["confusion_matrix"]
        out += [
            "",
            f"Confusion matrix, {label.lower()} (rows: true class, columns: predicted class):",
            "",
            table(
                ["", "Predicted 0", "Predicted 1", "Predicted 2"],
                [[f"True {t}"] + [f"{v:,}" for v in cm[t]] for t in range(3)],
            ),
        ]

    data = {}
    for test in TESTS:
        base = folder / f"{test}-include"
        if (base / "predictions.jsonl").exists() and (base / "truth.jsonl").exists():
            truth = rows(base / "truth.jsonl")
            data[test] = (
                truth,
                [r["predicted_class"] for r in rows(base / "predictions.jsonl")],
            )

    if "shared-test" in data:
        truth, predicted = data["shared-test"]
        out += ["", "## Shared test set by kind of name", ""]
        g = grouped(truth, predicted, lambda r: (r["pattern_class"], r.get("stratum")))
        out.append(
            table(
                ["Class", "Kind", "Rows", "Accuracy", "Errors"],
                [
                    [c, STRATA.get(s, s), f"{n:,}", f4(ok / n), n - ok]
                    for (c, s), (n, ok) in sorted(g.items(), key=lambda x: str(x[0]))
                ],
                ["---:", "---", "---:", "---:", "---:"],
            )
        )
        g = grouped(
            truth,
            predicted,
            lambda r: r.get("aug_style") if r["pattern_class"] == 2 else None,
        )
        out += ["", "Synthetic class-2 names by form:", ""]
        out.append(
            table(
                ["Form", "Rows", "Accuracy", "Errors"],
                [
                    [FORMS[k], f"{g[k][0]:,}", f4(g[k][1] / g[k][0]), g[k][0] - g[k][1]]
                    for k in FORMS
                    if k in g
                ],
            )
        )

        total, wrong = Counter(), defaultdict(Counter)
        examples = defaultdict(list)
        for row, p in zip(truth, predicted):
            if row["pattern_class"] == 2 and row.get("aug_given"):
                given = row["aug_given"]
                total[given] += 1
                if p != 2:
                    wrong[given][p] += 1
                    if len(examples[given]) < 3:
                        examples[given].append(row["text"])
        errors = sum(sum(c.values()) for c in wrong.values())
        top = sorted(wrong, key=lambda k: -sum(wrong[k].values()))[:8]
        out += [
            "",
            "## Class-2 errors by Western given name (shared test set)",
            "",
            f"The synthetic class-2 rows use {len(total)} Western given names that are in no training "
            f"row of class 2. {errors} of these rows are wrong, on {len(wrong)} of the names; the "
            f"{len(top)} names below account for {sum(sum(wrong[k].values()) for k in top)}.",
            "",
            table(
                ["Given name", "Rows", "Read as 0", "Read as 1", "Examples"],
                [
                    [
                        f"`{k}`",
                        total[k],
                        wrong[k][0],
                        wrong[k][1],
                        ", ".join(examples[k]),
                    ]
                    for k in top
                ],
                ["---", "---:", "---:", "---:", "---"],
            ),
        ]

    if "internal-test" in data:
        truth, predicted = data["internal-test"]
        out += ["", "## Internal test split", ""]
        g = grouped(truth, predicted, lambda r: (r["pattern_class"], r["class_basis"]))
        out.append(
            table(
                ["Class", "Labeling rule", "Rows", "Accuracy"],
                [
                    [c, f"`{b}`", f"{n:,}", f4(ok / n)]
                    for (c, b), (n, ok) in sorted(g.items())
                ],
                ["---:", "---", "---:", "---:"],
            )
        )
        g = grouped(
            truth,
            predicted,
            lambda r: (
                r["pattern_class"],
                "synthetic" if r.get("is_synthetic") else "real people",
            ),
        )
        out += [
            "",
            table(
                ["Class", "Rows from", "Rows", "Accuracy"],
                [[c, s, f"{n:,}", f4(ok / n)] for (c, s), (n, ok) in sorted(g.items())],
                ["---:", "---", "---:", "---:"],
            ),
        ]
        g = grouped(truth, predicted, lambda r: r.get("coverage_style"))
        if g:
            out += [
                "",
                "Rows added for Korean spelling coverage (`tools/data/add_korean_coverage.py`):",
                "",
                table(
                    ["Style", "Rows", "Accuracy"],
                    [
                        [f"`{k}`", f"{n:,}", f4(ok / n)]
                        for k, (n, ok) in sorted(g.items())
                    ],
                ),
            ]

    pcss = folder / "pcss/summary.json"
    if pcss.exists():
        d = json.loads(pcss.read_text(encoding="utf-8"))
        g, speed, cls = d["grok"], d["speed"], d["predicted_class"]
        out += [
            "",
            "## All PCSS author names",
            "",
            f"The model was run over the {d['names']:,} author names in PCSS (`tools/pcss_run.py`). "
            f"{g['include']['names']:,} of them have a score from the external LLM API that PCSS uses "
            "now (Korean when the score is 0.5 or more). Those scores are not ground truth, so "
            "agreement is not accuracy, and the disagreements were not reviewed by a person.",
            "",
            table(
                ["Predicted class", "Names", "Share"],
                [
                    [c, f"{cls[str(c)]['names']:,}", f"{cls[str(c)]['share']:.2%}"]
                    for c in range(3)
                ],
            ),
            "",
            table(
                [
                    "Policy",
                    "Same decision as the API",
                    "Both Korean",
                    "API only",
                    "Model only",
                    "Neither",
                ],
                [
                    [
                        policy,
                        f"{g[policy]['share_same']:.2%}",
                        f"{g[policy]['both_korean']:,}",
                        f"{g[policy]['only_first']:,}",
                        f"{g[policy]['only_second']:,}",
                        f"{g[policy]['neither']:,}",
                    ]
                    for policy in ("include", "exclude")
                ],
            ),
            "",
            table(
                ["API score", "Names", "Called Korean (include)"],
                [
                    [k, f"{v['names']:,}", f"{v['called_korean_include']:,}"]
                    for k, v in g["by_grok_score"].items()
                ],
            ),
            "",
            f"Speed: {speed['inference_seconds']:,.0f} s for the whole list, "
            f"{speed['names_per_second']:,} names per second on {speed['hardware']}.",
        ]

    out += [
        "",
        "## Reading these numbers",
        "",
        "- Both test sets come from the same sources, the same synthesis and the same labeling rules "
        "as the training data. Where a rule is wrong, the score does not show it.",
        "- Most rows are synthetic, and class 2 has only a handful of real people. Scores on real "
        "overseas-Korean names are not measured here.",
        "- The shared test set is balanced 1:1:1. Where non-Korean names dominate, precision is lower.",
        "- Surname-first names with a Western given name (`Lee Vicki`) are outside the data.",
        "",
        "## Files",
        "",
        "Each `<test>-<policy>/` folder holds `metrics.json`, the error lists (`errors.jsonl`, "
        "`false_negatives.jsonl`, `false_positives.jsonl`, `ERRORS.md`, `errors_summary.json`) and, "
        "locally only, `predictions.jsonl` and `truth.jsonl`.",
        "",
    ]
    (folder / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    print(f"written: {folder / 'REPORT.md'}")


if __name__ == "__main__":
    main()
