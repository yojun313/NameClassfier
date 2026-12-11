"""Write an evaluation in the layout of src/qwen3_lora/evaluate.py, for the methods without a GPU.

One folder per test set and policy, `<run>/evaluation/<test>-<policy>/`:

  metrics.json       binary metrics of the policy, three-class metrics, file hashes
  predictions.jsonl  one row per name: binary truth, score, class probabilities, predicted class
  truth.jsonl        the test rows with `policy_label`, row-aligned with predictions.jsonl

The field names and the metric definitions are those of the Qwen evaluation, so
tools/qwen3_lora/save_benchmark_errors.py and the result viewer read all three methods.

A model with class probabilities is scored like Qwen: include = P(1) + P(2), exclude = P(1),
positive at 0.5. A model with margins only (the SVM) is scored by its predicted class: the score
is 1 or 0, the margins are saved as `margin_class*`, and the metrics that need probabilities are null.
"""

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np

NUM_CLASSES = 3
POLICIES = {"include": (1, 2), "exclude": (1,)}
TEST_SETS = {"shared-test": "shared test set", "internal-test": "internal test split"}


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def group_key(text):
    canonical = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def binary_counts(truth, predicted):
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))

    def div(a, b):
        return a / b if b else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "accuracy": div(tp + tn, len(truth)),
        "specificity": div(tn, tn + fp),
    }


def policy_decision(policy, predicted, probabilities):
    """Binary score of a policy: a probability sum, or 1/0 from the predicted class."""
    if probabilities is None:
        return np.isin(predicted, POLICIES[policy]).astype(float)
    return np.clip(probabilities[:, list(POLICIES[policy])].sum(axis=1), 0.0, 1.0)


def class_metrics(y, predicted, probabilities):
    """Three-class metrics plus both binary policy views, with the keys of the Qwen evaluation."""
    metrics = {
        "accuracy": float(np.mean(predicted == y)),
        "cross_entropy": None
        if probabilities is None
        else float(
            -np.mean(np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1)))
        ),
    }
    f1s = []
    for c in range(NUM_CLASSES):
        counts = binary_counts(y == c, predicted == c)
        metrics[f"count_class{c}"] = int(np.sum(y == c))
        for key in ("precision", "recall", "f1"):
            metrics[f"{key}_class{c}"] = counts[key]
        if metrics[f"count_class{c}"]:
            f1s.append(counts["f1"])
    metrics["macro_f1"] = float(np.mean(f1s))
    metrics["confusion_matrix"] = [
        [int(np.sum((y == t) & (predicted == p))) for p in range(NUM_CLASSES)]
        for t in range(NUM_CLASSES)
    ]
    for policy, positive in POLICIES.items():
        decided = policy_decision(policy, predicted, probabilities) >= 0.5
        for key, value in binary_counts(np.isin(y, positive), decided).items():
            metrics[f"{key}_{policy}"] = value
    return metrics


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_evaluation(
    evaluation_dir, test_name, test_file, source_rows, probabilities=None, margins=None
):
    """Write `<evaluation_dir>/<test_name>-include` and `-exclude`. Returns the three-class metrics.

    Give `probabilities` (rows x 3, summing to 1) or `margins` (rows x 3, larger wins).
    """
    if (probabilities is None) == (margins is None):
        raise ValueError("Give probabilities or margins, not both")
    values = np.asarray(probabilities if margins is None else margins, dtype=float)
    if values.shape != (len(source_rows), NUM_CLASSES):
        raise ValueError("Prediction and input counts differ")
    if probabilities is not None:
        probabilities = values
    predicted = values.argmax(axis=1)
    y = np.array([row["pattern_class"] for row in source_rows], dtype=np.int64)
    texts = [normalize_text(row["text"]) for row in source_rows]
    groups = [row.get("group_id", group_key(t)) for row, t in zip(source_rows, texts)]
    unique_names = len({group_key(t) for t in texts})
    source_sha = sha256_file(test_file)
    three = class_metrics(y, predicted, probabilities)
    value_name = "p_class" if margins is None else "margin_class"

    for policy, positive in POLICIES.items():
        output = Path(evaluation_dir) / f"{test_name}-{policy}"
        output.mkdir(parents=True, exist_ok=True)
        truth = np.isin(y, positive)
        scores = policy_decision(policy, predicted, probabilities)
        metrics = {
            "test_" + k: v for k, v in binary_counts(truth, scores >= 0.5).items()
        }
        clipped = np.clip(scores, 1e-15, 1 - 1e-15)
        soft = probabilities is not None
        metrics["test_soft_bce"] = (
            float(-np.mean(np.where(truth, np.log(clipped), np.log(1 - clipped))))
            if soft
            else None
        )
        metrics["test_mae"] = float(np.mean(np.abs(scores - truth))) if soft else None
        metrics["test_brier"] = float(np.mean((scores - truth) ** 2)) if soft else None
        metrics.update(
            {"test_3class_" + k: v for k, v in three.items() if k != "confusion_matrix"}
        )

        truth_path = (output / "truth.jsonl").resolve()
        write_jsonl(
            truth_path,
            (
                {**row, "text": text, "policy_label": int(label)}
                for row, text, label in zip(source_rows, texts, truth)
            ),
        )

        def prediction_rows():
            for i, text in enumerate(texts):
                row = {
                    "text": text,
                    "pattern_score": int(truth[i]),
                    "group_id": groups[i],
                    "true_class": int(y[i]),
                    "predicted_score": float(scores[i]),
                }
                if soft:
                    row["logit"] = float(np.log(clipped[i]) - np.log1p(-clipped[i]))
                row["absolute_error"] = abs(float(scores[i]) - int(truth[i]))
                for c in range(NUM_CLASSES):
                    row[f"{value_name}{c}"] = float(values[i, c])
                row["predicted_class"] = int(predicted[i])
                yield row

        write_jsonl(output / "predictions.jsonl", prediction_rows())
        if soft:
            policy_score = "P(1)+P(2)" if policy == "include" else "P(1)"
        else:
            policy_score = (
                "1 if the predicted class is "
                + ("1 or 2" if policy == "include" else "1")
                + ", else 0"
            )
        write_json(
            output / "metrics.json",
            {
                "metrics": metrics,
                "rows": len(texts),
                "test_sha256": sha256_file(truth_path),
                "test_path": str(truth_path),
                "text_field": "text",
                "score_field": "policy_label",
                "source_test_path": str(Path(test_file).resolve()),
                "source_test_sha256": source_sha,
                "source_score_field": "pattern_class",
                "task": "korean_name_pattern_3class",
                "policy": policy,
                "policy_score": policy_score,
                "three_class": three,
                "unique_name_groups": unique_names,
                "score_calibrated": False,
            },
        )
    return three
