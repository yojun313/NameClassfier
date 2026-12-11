"""Write the summary the web app shows on its Results page.

    uv run python tools/build_web_results.py

Reads, for each method, the shared-test evaluation in
results/<method>/evaluation/shared-test-include/ (metrics.json is tracked; predictions.jsonl and
truth.jsonl are kept locally, not in Git) and writes web/static/results.json: metrics, confusion
matrix, accuracy by kind of name, and every misclassified name. The output is small and is
committed, so the web app needs no prediction files.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/static/results.json"
# id, display name, author, kind of output. The web app reads these from the output file.
METHODS = [
    ("qwen3_lora", "Qwen3-0.6B + LoRA", "Yojun Moon", "probabilities"),
    ("svm", "Linear SVM", "Minsu Kim", "margins"),
    ("charlm", "Character n-gram LM", "Mose Kim", "probabilities"),
]
KINDS = {
    "class0_real_person": "real people",
    "class0_generated_source": "synthetic personas",
    "class1_real_person": "real people",
    "class1_generated_source": "synthetic, romanized",
    "class2_from_sources": "found in the sources",
    "class2_synthetic_combination": "synthetic combinations",
}
PREFIX = "test_3class_"


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def metrics(folder):
    """Three-class metrics of one evaluation; probability metrics are null for the SVM."""
    data = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    out = {"rows": data["rows"]}
    for key, value in data["metrics"].items():
        if key.startswith(PREFIX):
            out[key[len(PREFIX) :]] = value if value is None else round(value, 6)
    return out


def method_summary(method, output):
    evaluation = ROOT / "results" / method / "evaluation"
    shared = evaluation / "shared-test-include"
    truth = {row["text"]: row for row in read_jsonl(shared / "truth.jsonl")}
    field = "margin_class" if output == "margins" else "p_class"
    confusion = [[0] * 3 for _ in range(3)]
    kinds, kind_right, errors = Counter(), Counter(), []
    for p in read_jsonl(shared / "predictions.jsonl"):
        row = truth[p["text"]]
        true, pred = p["true_class"], p["predicted_class"]
        confusion[true][pred] += 1
        key = (true, KINDS[row["stratum"]])
        kinds[key] += 1
        kind_right[key] += true == pred
        if true != pred:
            errors.append(
                {
                    "name": p["text"],
                    "true": true,
                    "pred": pred,
                    # [P(0), P(1), P(2)], or the three SVM margins
                    "v": [round(p[f"{field}{c}"], 3) for c in range(3)],
                    "kind": KINDS[row["stratum"]],
                    "country": row.get("country") or "",
                }
            )
    return {
        "shared": metrics(shared),
        "internal": metrics(evaluation / "internal-test-include"),
        "confusion": confusion,
        "by_kind": [
            {
                "class": c,
                "kind": k,
                "rows": n,
                "accuracy": round(kind_right[(c, k)] / n, 4),
            }
            for (c, k), n in sorted(kinds.items())
        ],
        "errors": sorted(errors, key=lambda e: (e["true"], e["pred"], e["name"])),
    }


def main():
    models = {}
    for method, name, author, output in METHODS:
        summary = method_summary(method, output)
        models[method] = {"name": name, "author": author, "output": output, **summary}
        print(f"{method}: {len(summary['errors'])} errors")
    counts = {sum(map(sum, m["confusion"])) for m in models.values()}
    per_class = {
        m["shared"][f"count_class{c}"] for m in models.values() for c in range(3)
    }
    if len(counts) != 1 or len(per_class) != 1:
        raise SystemExit("The methods were not evaluated on the same test set.")
    data = {
        "test_set": {
            "name": "shared test set",
            "rows": counts.pop(),
            "per_class": per_class.pop(),
        },
        "models": models,
    }
    OUT.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
