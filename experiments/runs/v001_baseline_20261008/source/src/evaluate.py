"""Evaluate held-out linguistic pattern labels with a saved classifier."""

import argparse
import json
from pathlib import Path

import torch
import numpy as np
from peft import PeftModel
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
)

from common import read_labeled_records, sha256_file, write_json, write_jsonl
from train_classifier import (
    PatternCollator,
    PatternDataset,
    SoftBCETrainer,
    compute_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--output-dir", default="reports/pattern-test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save per-record scores and errors for result analysis",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    folder = Path(args.model_dir)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    rows = read_labeled_records(args.test_file)
    test_groups = {r["group_id"] for r in rows}
    if len(test_groups) != len(rows):
        raise ValueError("Duplicate test groups; use prepare_data.py")
    for split in ("train", "validation"):
        source = Path(config["arguments"][f"{split}_file"])
        if not source.exists():
            raise FileNotFoundError(
                f"Need original {split} split at {source} to check test isolation"
            )
        if sha256_file(source) != config[f"{split}_sha256"]:
            raise ValueError(f"Original {split} split has changed since training")
        if test_groups & {r["group_id"] for r in read_labeled_records(source)}:
            raise ValueError(f"Test groups overlap with {split}")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.padding_side = "right"
    dataset = PatternDataset(rows, tokenizer, config["max_length"])
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"],
        revision=config["base_revision"],
        num_labels=1,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        pad_token_id=tokenizer.pad_token_id,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, folder)
    trainer = SoftBCETrainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_eval_batch_size=args.batch_size,
            label_names=["labels"],
            report_to="none",
            eval_accumulation_steps=16,
            bf16=dtype == torch.bfloat16,
        ),
        data_collator=PatternCollator(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    predictions = None
    if args.save_predictions:
        predictions = trainer.predict(dataset, metric_key_prefix="test")
        metrics = predictions.metrics
    else:
        metrics = trainer.evaluate(dataset, metric_key_prefix="test")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "metrics.json",
        {
            "metrics": metrics,
            "rows": len(rows),
            "test_sha256": sha256_file(args.test_file),
            "score_calibrated": False,
        },
    )
    if predictions is not None and trainer.is_world_process_zero():
        logits = np.asarray(predictions.predictions, dtype=np.float64).reshape(-1)
        scores = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        if len(scores) != len(rows):
            raise ValueError("Prediction and input counts differ")
        write_jsonl(
            output / "predictions.jsonl",
            (
                {
                    **row,
                    "predicted_score": float(score),
                    "logit": float(logit),
                    "absolute_error": abs(float(score) - row["pattern_score"]),
                }
                for row, score, logit in zip(rows, scores, logits)
            ),
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
