"""Evaluate a saved 3-class name-pattern model and publish one binary policy view.

The saved predictions keep all three class probabilities. `predicted_score` and `pattern_score`
are the binary view of the chosen policy, so the existing error export and result viewer apply:
  include  score = P(1) + P(2), positive = class 1 or 2
  exclude  score = P(1),        positive = class 1
A binary test file (the common benchmark) keeps its own 0/1 labels under either policy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
)

from common import (
    group_key,
    normalize_text,
    read_records,
    sha256_file,
    write_json,
    write_jsonl,
)
from train import (
    NUM_CLASSES,
    POLICIES,
    ClassCollator,
    ClassDataset,
    ClassTrainer,
    binary_counts,
    class_metrics,
    policy_score,
    read_class_records,
    softmax,
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--policy", choices=sorted(POLICIES), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--text-field", default="text")
    parser.add_argument(
        "--score-field",
        default="pattern_class",
        help="'pattern_class' (0/1/2) for dataset splits; a 0/1 field for a binary benchmark",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Accepted for CLI compatibility; always saved",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    folder = Path(args.model_dir)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    if config.get("num_labels") != NUM_CLASSES:
        raise ValueError("Model is not a 3-class name-pattern model")
    test_sha = sha256_file(args.test_file)
    three_class = args.score_field == "pattern_class"
    positive = POLICIES[args.policy]
    source_rows = list(read_records(args.test_file))
    rows = []
    for index, row in enumerate(source_rows, 1):
        label = row.get(args.score_field)
        allowed = (0, 1, 2) if three_class else (0, 1)
        if isinstance(label, bool) or label not in allowed:
            raise ValueError(
                f"Row {index}: '{args.score_field}' must be one of {allowed}"
            )
        text = normalize_text(row.get(args.text_field))
        binary = int(label in positive) if three_class else int(label)
        item = {
            "text": text,
            "pattern_score": binary,
            "group_id": row.get("group_id", group_key(text)),
        }
        if three_class:
            item["true_class"] = int(label)
        rows.append(item)
    if not rows:
        raise ValueError("Empty test file")
    test_groups = {r["group_id"] for r in rows}
    test_names = {group_key(r["text"]) for r in rows}
    for split in ("train", "validation"):
        source = Path(config["arguments"][f"{split}_file"])
        if not source.exists():
            raise FileNotFoundError(
                f"Need original {split} split at {source} to check test isolation"
            )
        if sha256_file(source) != config[f"{split}_sha256"]:
            raise ValueError(f"Original {split} split has changed since training")
        original = read_class_records(source)
        if test_groups & {r["group_id"] for r in original} or test_names & {
            group_key(r["text"]) for r in original
        }:
            raise ValueError(f"Test groups overlap with {split}")
        del original
    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.padding_side = "right"
    # Labels are only carried through the collator; metrics are computed below from probabilities.
    dataset = ClassDataset(
        rows, tokenizer, config["max_length"], label_key="pattern_score"
    )
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"],
        revision=config["base_revision"],
        num_labels=NUM_CLASSES,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        pad_token_id=tokenizer.pad_token_id,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, folder)
    trainer = ClassTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_eval_batch_size=args.batch_size,
            label_names=["labels"],
            report_to="none",
            eval_accumulation_steps=16,
            bf16=dtype == torch.bfloat16,
        ),
        data_collator=ClassCollator(tokenizer),
        processing_class=tokenizer,
    )
    probabilities = softmax(trainer.predict(dataset).predictions)
    if len(probabilities) != len(rows):
        raise ValueError("Prediction and input counts differ")
    scores = np.clip(policy_score(probabilities, args.policy), 0.0, 1.0)
    truth = np.array([r["pattern_score"] for r in rows], dtype=bool)
    binary = binary_counts(truth, scores >= 0.5)
    clipped = np.clip(scores, 1e-15, 1 - 1e-15)
    metrics = {"test_" + k: v for k, v in binary.items()}
    metrics["test_soft_bce"] = float(
        -np.mean(np.where(truth, np.log(clipped), np.log(1 - clipped)))
    )
    metrics["test_mae"] = float(np.mean(np.abs(scores - truth)))
    metrics["test_brier"] = float(np.mean((scores - truth) ** 2))
    three = None
    if three_class:
        three = class_metrics(probabilities, [r["true_class"] for r in rows])
        metrics.update(
            {"test_3class_" + k: v for k, v in three.items() if k != "confusion_matrix"}
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if sha256_file(args.test_file) != test_sha:
        raise ValueError("Test file changed during evaluation")
    test_path, text_field, score_field = (
        Path(args.test_file).resolve(),
        args.text_field,
        args.score_field,
    )
    truth_sha = test_sha
    if three_class:
        # Binary truth of this policy, row-aligned with the split, for the error export and viewer.
        test_path, text_field, score_field = (
            (output / "truth.jsonl").resolve(),
            "text",
            "policy_label",
        )
        write_jsonl(
            test_path,
            (
                {**source, "text": row["text"], "policy_label": row["pattern_score"]}
                for source, row in zip(source_rows, rows)
            ),
        )
        truth_sha = sha256_file(test_path)
    write_json(
        output / "metrics.json",
        {
            "metrics": metrics,
            "rows": len(rows),
            "test_sha256": truth_sha,
            "test_path": str(test_path),
            "text_field": text_field,
            "score_field": score_field,
            "source_test_path": str(Path(args.test_file).resolve()),
            "source_test_sha256": test_sha,
            "source_score_field": args.score_field,
            "task": "korean_name_pattern_3class",
            "policy": args.policy,
            "policy_score": "P(1)+P(2)" if args.policy == "include" else "P(1)",
            "three_class": three,
            "unique_name_groups": len(test_names),
            "score_calibrated": False,
        },
    )
    write_jsonl(
        output / "predictions.jsonl",
        (
            {
                **row,
                "predicted_score": float(score),
                "logit": float(np.log(c) - np.log1p(-c)),
                "absolute_error": abs(float(score) - row["pattern_score"]),
                "p_class0": float(p[0]),
                "p_class1": float(p[1]),
                "p_class2": float(p[2]),
                "predicted_class": int(p.argmax()),
            }
            for row, score, c, p in zip(rows, scores, clipped, probabilities)
        ),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
