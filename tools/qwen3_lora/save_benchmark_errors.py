"""Backfill common-benchmark mistakes from existing predictions; no GPU required."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/qwen3_lora"))
from benchmark_errors import digest, export_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir")
    parser.add_argument(
        "--benchmark", default=str(ROOT / "testsets/binary-benchmark.jsonl")
    )
    parser.add_argument("--text-field", default="name")
    parser.add_argument("--score-field", default="label")
    args = parser.parse_args()
    benchmark = Path(args.benchmark).resolve()
    sha = digest(benchmark)
    folders = (
        [Path(args.evaluation_dir).resolve()]
        if args.evaluation_dir
        else sorted(
            p.parent
            for p in (ROOT / "results/qwen3_lora/evaluation").glob("*/metrics.json")
        )
    )
    for folder in folders:
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if metrics["test_sha256"] != sha:
            if args.evaluation_dir:
                raise ValueError("Selected evaluation is not this common benchmark")
            continue
        status = folder / "evaluation.json"
        if status.exists() and json.loads(status.read_text())["status"] != "completed":
            continue
        result = export_errors(folder, benchmark, args.text_field, args.score_field)
        c = result["confusion_matrix"]
        print(f"{folder}: {result['error_rows']} mistakes (FN={c['fn']}, FP={c['fp']})")


if __name__ == "__main__":
    main()
