"""Export binary pattern mistakes from saved predictions without inference."""

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import shutil
import unicodedata


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def records(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def export_errors(
    output,
    benchmark,
    text_field="name",
    score_field="label",
    threshold=0.5,
    run_id=None,
):
    output, benchmark = Path(output), Path(benchmark)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    bench_sha, pred_sha = digest(benchmark), digest(output / "predictions.jsonl")
    if metrics["test_sha256"] != bench_sha:
        raise ValueError("Evaluation benchmark hash mismatch")
    filenames = [
        "errors.jsonl",
        "false_negatives.jsonl",
        "false_positives.jsonl",
        "ERRORS.md",
    ]
    marker = output / "errors_summary.json"
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if (
            old["benchmark_sha256"],
            old["predictions_sha256"],
            old["threshold"],
            old["text_field"],
            old["score_field"],
        ) != (bench_sha, pred_sha, threshold, text_field, score_field):
            raise ValueError("Existing error export uses different inputs")
        for filename in filenames:
            if digest(output / filename) != old["files"][filename]["sha256"]:
                raise ValueError(f"Error file changed: {filename}")
        return old
    if any((output / n).exists() for n in filenames):
        raise FileExistsError("Preserve existing/partial error files before export")
    staging = output / ".benchmark-errors-building"
    staging.mkdir(exist_ok=False)
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    total = 0
    run_id = run_id or output.parents[1].name
    try:
        with ExitStack() as stack:
            files = {
                n: stack.enter_context((staging / n).open("w", encoding="utf-8"))
                for n in filenames
                if n.endswith(".jsonl")
            }
            for index, (truth, pred) in enumerate(
                zip_longest(records(benchmark), records(output / "predictions.jsonl")),
                1,
            ):
                if truth is None or pred is None:
                    raise ValueError("Benchmark/prediction row counts differ")
                text, expected, score = (
                    truth[text_field],
                    truth[score_field],
                    pred["predicted_score"],
                )
                if isinstance(expected, bool) or expected not in (0, 1):
                    raise ValueError(f"Row {index}: expected binary pattern label")
                if (
                    not isinstance(text, str)
                    or " ".join(unicodedata.normalize("NFC", text).split())
                    != pred["text"]
                    or pred["pattern_score"] != expected
                ):
                    raise ValueError(
                        f"Row {index}: prediction name/order/label mismatch"
                    )
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                ):
                    raise ValueError(f"Row {index}: invalid score")
                predicted = int(score >= threshold)
                key = (
                    "tp"
                    if expected == predicted == 1
                    else "tn"
                    if expected == predicted == 0
                    else "fn"
                    if expected == 1
                    else "fp"
                )
                counts[key] += 1
                total += 1
                if expected != predicted:
                    row = {
                        **truth,
                        "benchmark_row_index": index,
                        "text": text,
                        "true_label": int(expected),
                        "predicted_label": predicted,
                        "predicted_score": float(score),
                        "threshold": threshold,
                        "error_type": key.upper(),
                        "model_run": run_id,
                        "evaluation_id": output.name,
                    }
                    if "logit" in pred:
                        row["logit"] = pred["logit"]
                    line = json.dumps(row, ensure_ascii=False) + "\n"
                    files["errors.jsonl"].write(line)
                    files[
                        "false_negatives.jsonl"
                        if key == "fn"
                        else "false_positives.jsonl"
                    ].write(line)
        if not total or total != metrics["rows"]:
            raise ValueError("Row count differs from saved metrics")
        if threshold == 0.5:
            for key, count in counts.items():
                saved = metrics["metrics"].get("test_" + key)
                if saved is not None and saved != count:
                    raise ValueError("Confusion matrix differs from saved metrics")
        if (
            digest(benchmark) != bench_sha
            or digest(output / "predictions.jsonl") != pred_sha
        ):
            raise ValueError("Input changed during export")
        wrong = counts["fn"] + counts["fp"]
        (staging / "ERRORS.md").write_text(
            f"# {run_id}: test-set errors\n\nEvaluation: `{output.name}`\n\n"
            f"Reference file: `{benchmark.name}`\n\nDecision: a score ≥ {threshold:g} is the positive (Korean name-pattern) class.\n\n"
            f"{wrong:,} of {total:,} names are wrong ({wrong / total * 100:.4f}%).\n\n"
            f"- [All errors](errors.jsonl): {wrong:,}\n"
            f"- [False negatives](false_negatives.jsonl): {counts['fn']:,} (true 1, predicted 0)\n"
            f"- [False positives](false_positives.jsonl): {counts['fp']:,} (true 0, predicted 1)\n"
            "- [Provenance and hashes](errors_summary.json)\n\n"
            "Each row keeps the original reference fields, the predicted label and score, the error type, "
            "the run ID and the evaluation ID. `benchmark_row_index` counts non-empty records of the reference "
            "file from 1. Rows are in the original order; an error is a disagreement in the binary decision.\n",
            encoding="utf-8",
        )
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_run": run_id,
            "evaluation_id": output.name,
            "benchmark_path": str(benchmark.resolve()),
            "benchmark_sha256": bench_sha,
            "predictions_sha256": pred_sha,
            "text_field": text_field,
            "score_field": score_field,
            "threshold": threshold,
            "total_rows": total,
            "error_rows": wrong,
            "error_rate": wrong / total,
            "confusion_matrix": counts,
            "files": {n: {"sha256": digest(staging / n)} for n in filenames},
        }
        (staging / "errors_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for filename in filenames + ["errors_summary.json"]:
            (staging / filename).replace(output / filename)
        return result
    finally:
        shutil.rmtree(staging)
