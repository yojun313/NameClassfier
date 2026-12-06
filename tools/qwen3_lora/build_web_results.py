"""Write the summary the web app shows on its Results page.

    uv run python tools/qwen3_lora/build_web_results.py

Reads the per-name predictions of the shared-test evaluation (kept locally, not in Git) and writes
web/static/results.json: metrics, confusion matrix, accuracy by kind of name, and every
misclassified name. The output is small and is committed, so the web app needs no prediction files.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "results/qwen3_lora/evaluation"
TEST = ROOT / "testsets/shared-test-set/test.jsonl"
OUT = ROOT / "web/static/results.json"
KINDS = {
    "class0_real_person": "real people",
    "class0_generated_source": "synthetic personas",
    "class1_real_person": "real people",
    "class1_generated_source": "synthetic, romanized",
    "class2_from_sources": "found in the sources",
    "class2_synthetic_combination": "synthetic combinations",
}


def metrics(name):
    return json.loads((EVAL / name / "metrics.json").read_text(encoding="utf-8"))[
        "metrics"
    ]


def main():
    rows = {}
    with TEST.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["text"]] = row
    confusion = [[0] * 3 for _ in range(3)]
    kinds, kind_right, errors = Counter(), Counter(), []
    with (EVAL / "shared-test-include/predictions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            row = rows[p["text"]]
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
                        "p": [round(p[f"p_class{c}"], 4) for c in range(3)],
                        "kind": KINDS[row["stratum"]],
                        "source": row["source"],
                        "country": row.get("country") or "",
                    }
                )
    shared, internal = metrics("shared-test-include"), metrics("internal-test-include")
    pick = lambda m, prefix: {
        k[len(prefix) :]: round(v, 6) for k, v in m.items() if k.startswith(prefix)
    }
    summary = {
        "test_set": {
            "name": "shared test set",
            "rows": sum(map(sum, confusion)),
            "per_class": 10000,
        },
        "shared": pick(shared, "test_3class_"),
        "internal": {"rows": 421232, **pick(internal, "test_3class_")},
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
    OUT.write_text(
        json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(
        f"{OUT.relative_to(ROOT)}: {len(errors)} errors, {OUT.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    main()
