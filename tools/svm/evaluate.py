"""Score a trained SVM on the shared test set, the internal test split and the binary benchmark.

    uv run --group svm python tools/svm/evaluate.py --model runs/svm/model.joblib

Writes metrics.json and shared_test_errors.csv next to the model (or to --out). Run it once, after
the model is fixed; the shared test set is not for choosing settings.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import svm  # noqa: E402
from svm.text import batches, binary, metric  # noqa: E402


def projections(y, pred):
    """Binary decisions from the predicted class: include = class 1 or 2, exclude = class 1."""
    return {
        "include": binary(y != 0, pred != 0),
        "exclude": binary(y == 1, pred == 1),
    }


def score_split(bundle, path, by=()):
    rows = [r for batch in batches(path) for r in batch]
    start = time.time()
    m = svm.margins(bundle, [r["text"] for r in rows])
    seconds = time.time() - start
    y = np.array([r["pattern_class"] for r in rows])
    pred = bundle["classifier"].classes_[m.argmax(axis=1)]
    result = {
        "all": metric(y, pred),
        "binary": projections(y, pred),
        "errors": int(np.sum(y != pred)),
        "seconds": round(seconds, 1),
    }
    real = np.array([not r.get("is_synthetic", False) for r in rows])
    result["real"] = metric(y[real], pred[real])
    result["synthetic"] = metric(y[~real], pred[~real])
    for field in by:
        values = np.array([str(r.get(field)) for r in rows])
        result[f"by_{field}"] = {
            v: metric(y[values == v], pred[values == v]) for v in sorted(set(values))
        }
    return result, rows, m, pred


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=ROOT / "runs/svm/model.joblib")
    parser.add_argument(
        "--data", type=Path, default=ROOT / "datasets/korean-name-patterns"
    )
    parser.add_argument(
        "--test-set", type=Path, default=ROOT / "testsets/shared-test-set/test.jsonl"
    )
    parser.add_argument(
        "--benchmark", type=Path, default=ROOT / "testsets/binary-benchmark.jsonl"
    )
    parser.add_argument("--out", type=Path, help="default: the model's folder")
    args = parser.parse_args()
    out = args.out or args.model.parent
    out.mkdir(parents=True, exist_ok=True)
    bundle = svm.load(args.model)

    metrics = {}
    shared, rows, m, pred = score_split(bundle, args.test_set, by=("stratum",))
    metrics["shared_test"] = shared
    print(
        f"shared test: macro F1 {shared['all']['macro_f1']:.4f}, {shared['errors']} errors",
        flush=True,
    )

    with (out / "shared_test_errors.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "line",
                "name",
                "true",
                "predicted",
                "margin0",
                "margin1",
                "margin2",
                "stratum",
            ]
        )
        for i, (r, mm, p) in enumerate(zip(rows, m, pred), 1):
            if p != r["pattern_class"]:
                writer.writerow(
                    [
                        i,
                        r["text"],
                        r["pattern_class"],
                        int(p),
                        *(f"{v:.4f}" for v in mm),
                        r.get("stratum"),
                    ]
                )

    internal = args.data / "test.jsonl"
    if internal.exists():
        metrics["internal_test"] = score_split(bundle, internal, by=("source",))[0]
        print(
            f"internal test: macro F1 {metrics['internal_test']['all']['macro_f1']:.4f}",
            flush=True,
        )

    if args.benchmark.exists():
        bench = [
            json.loads(s)
            for s in args.benchmark.read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
        p = svm.predict(bundle, [r["name"] for r in bench])
        y = np.array([r["label"] for r in bench], bool)
        metrics["binary_benchmark"] = {
            "positive": "class 1 (Korean); the benchmark has no class 2",
            "exclude": binary(y, p == 1),
            "include": binary(y, p != 0),
            "predicted_classes": {str(k): int(np.sum(p == k)) for k in range(3)},
        }
        print(
            f"binary benchmark: F1 {metrics['binary_benchmark']['exclude']['f1']:.4f}",
            flush=True,
        )

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
