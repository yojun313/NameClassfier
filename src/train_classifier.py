"""Qwen3 + LoRA + a scalar head, with torchrun/Trainer DDP."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import read_labeled_records, sha256_file, write_json


class PatternDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        for start in range(0, len(rows), 2048):
            batch = rows[start : start + 2048]
            encoded = tokenizer(
                [r["text"] for r in batch],
                add_special_tokens=False,
                truncation=False,
                padding=False,
            )
            for i, row in enumerate(batch):
                ids = encoded["input_ids"][i]
                if not ids or len(ids) > max_length:
                    raise ValueError(
                        f"Group {row['group_id']}: {len(ids)} tokens; "
                        f"expected 1..{max_length}. Increase --max-length."
                    )
                if any(token in tokenizer.all_special_ids for token in ids):
                    raise ValueError("Input contains a tokenizer control token")
                self.items.append(
                    {
                        "input_ids": ids,
                        "attention_mask": encoded["attention_mask"][i],
                        "labels": row["pattern_score"],
                    }
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class PatternCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, rows):
        features = [{k: v for k, v in row.items() if k != "labels"} for row in rows]
        batch = self.tokenizer.pad(
            features, padding=True, pad_to_multiple_of=8, return_tensors="pt"
        )
        batch["labels"] = torch.tensor(
            [row["labels"] for row in rows], dtype=torch.float32
        )
        return batch


class SoftBCETrainer(Trainer):
    def __init__(
        self,
        *args,
        low_loss_weight=1.0,
        middle_loss_weight=1.0,
        high_loss_weight=1.0,
        mse_coefficient=0.0,
        loss_weight_normalizer=1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pattern_loss_weights = (
            low_loss_weight,
            middle_loss_weight,
            high_loss_weight,
        )
        self.mse_coefficient = mse_coefficient
        self.loss_weight_normalizer = loss_weight_normalizer
        # compute_loss uses a minibatch mean, so Trainer handles accumulation scaling.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        targets = inputs["labels"].float().view(-1)
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits.float().view(-1)
        # Evaluation always uses the original unweighted BCE for comparison with v1.
        per_item = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if model.training:
            low = targets <= 0.1 + 1e-6
            high = targets >= 0.9 - 1e-6
            lw, mw, hw = self.pattern_loss_weights
            weights = torch.where(low, lw, torch.where(high, hw, mw))
            if self.mse_coefficient:
                per_item = (
                    per_item
                    + self.mse_coefficient * (logits.sigmoid() - targets).square()
                )
            # Fixed train-distribution mean keeps DDP/accumulation scaling consistent;
            # normalizing by each minibatch's random weight sum would change the objective.
            loss = (per_item * weights).mean() / self.loss_weight_normalizer
        else:
            loss = per_item.mean()
        return (loss, outputs) if return_outputs else loss


def compute_metrics(prediction):
    z = np.asarray(prediction.predictions, dtype=np.float64).reshape(-1)
    y = np.asarray(prediction.label_ids, dtype=np.float64).reshape(-1)
    p = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    # np.logaddexp is a stable soft BCE; MSE here measures label fit, not calibration.
    metrics = {
        "mae": float(np.mean(np.abs(p - y))),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "soft_bce": float(np.mean(np.logaddexp(0, z) - y * z)),
    }
    # Float32 labels such as 0.9 can round slightly below the decimal threshold.
    low, high = y <= 0.1 + 1e-6, y >= 0.9 - 1e-6
    for name, mask in [("low", low), ("middle", ~(low | high)), ("high", high)]:
        metrics[f"{name}_count"] = int(mask.sum())
        if mask.any():
            metrics[f"{name}_mae"] = float(np.mean(np.abs(p[mask] - y[mask])))
    available = [
        metrics[f"{name}_mae"]
        for name in ("low", "middle", "high")
        if f"{name}_mae" in metrics
    ]
    metrics["macro_mae"] = float(np.mean(available))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--validation-file", required=True)
    parser.add_argument("--output-dir", default="artifacts/qwen3-pattern")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument(
        "--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto"
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--low-loss-weight", type=float, default=1.0)
    parser.add_argument("--middle-loss-weight", type=float, default=1.0)
    parser.add_argument("--high-loss-weight", type=float, default=1.0)
    parser.add_argument("--mse-coefficient", type=float, default=0.0)
    parser.add_argument(
        "--selection-metric",
        choices=["soft_bce", "mae", "middle_mae", "macro_mae"],
        default="soft_bce",
    )
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    args = parser.parse_args()
    if (
        min(
            args.batch_size,
            args.eval_batch_size,
            args.gradient_accumulation,
            args.max_length,
            args.lora_rank,
        )
        < 1
        or args.epochs <= 0
        or args.learning_rate <= 0
    ):
        parser.error(
            "Batch sizes, length, rank, epochs and learning rate must be positive"
        )
    if any(
        not math.isfinite(w) or w <= 0
        for w in (args.low_loss_weight, args.middle_loss_weight, args.high_loss_weight)
    ):
        parser.error("Loss weights must be finite and positive")
    if not math.isfinite(args.mse_coefficient) or args.mse_coefficient < 0:
        parser.error("mse-coefficient must be finite and nonnegative")
    if args.early_stopping_patience < 1:
        parser.error("early-stopping-patience must be positive")
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    if args.model != "Qwen/Qwen3-0.6B-Base":
        parser.error("This implementation is configured for Qwen/Qwen3-0.6B-Base")
    missing_files = [
        str(Path(path).resolve())
        for path in (args.train_file, args.validation_file)
        if not Path(path).is_file()
    ]
    if missing_files:
        parser.error(
            "Training data is not ready. Missing files:\n"
            + "\n".join(missing_files)
            + "\nPrepare splits from the annotated source JSON:\n"
            "uv run python src/prepare_data.py --input pcss.llm_names.json "
            "--text-field name --score-field score --skip-missing-scores "
            "--conflict-policy exclude --output-dir data/pattern_splits_full\n"
            "Then pass data/pattern_splits_full/train.jsonl and validation.jsonl "
            "as the training inputs. If splits already exist, use their actual paths."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required. Install the matching CUDA build of PyTorch."
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    bf16_ok = all(
        torch.cuda.get_device_capability(i)[0] >= 8
        for i in range(torch.cuda.device_count())
    )
    precision = (
        ("bf16" if bf16_ok else "fp16") if args.precision == "auto" else args.precision
    )
    if precision == "bf16" and not bf16_ok:
        raise RuntimeError("Not all visible GPUs support BF16; choose --precision fp16")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
        raise FileExistsError(
            "Nonempty output directory; choose a new one or resume explicitly"
        )
    set_seed(args.seed)
    train_rows = read_labeled_records(args.train_file)
    validation_rows = read_labeled_records(args.validation_file)
    train_groups = {r["group_id"] for r in train_rows}
    val_groups = {r["group_id"] for r in validation_rows}
    if train_groups & val_groups:
        raise ValueError("Train/validation contain overlapping normalized name groups")
    if len(train_groups) != len(train_rows) or len(val_groups) != len(validation_rows):
        raise ValueError("Duplicate normalized groups; use prepare_data.py first")
    if len(train_rows) < world_size * args.batch_size:
        raise ValueError(
            "Training set is too small for one complete DDP batch; lower --batch-size"
        )

    train_bin_counts = {"low": 0, "middle": 0, "high": 0}
    for row in train_rows:
        q = row["pattern_score"]
        train_bin_counts["low" if q <= 0.1 else "high" if q >= 0.9 else "middle"] += 1
    loss_weights = {
        "low": args.low_loss_weight,
        "middle": args.middle_loss_weight,
        "high": args.high_loss_weight,
    }
    loss_weight_normalizer = sum(
        train_bin_counts[k] * loss_weights[k] for k in train_bin_counts
    ) / len(train_rows)
    if args.selection_metric == "middle_mae" and not any(
        0.1 < r["pattern_score"] < 0.9 for r in validation_rows
    ):
        raise ValueError("middle_mae selection requires middle labels in validation")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = PatternDataset(train_rows, tokenizer, args.max_length)
    validation_dataset = PatternDataset(validation_rows, tokenizer, args.max_length)
    del train_rows, validation_rows
    # FP16 autocast needs FP32 trainable weights for GradScaler; don't load FP16 here.
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=args.revision,
        num_labels=1,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        pad_token_id=tokenizer.pad_token_id,
    )
    resolved_revision = getattr(base.config, "_commit_hash", None)
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["score"],
            bias="none",
        ),
    )
    arguments = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        weight_decay=0.01,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        dataloader_drop_last=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=args.selection_metric,
        greater_is_better=False,
        label_names=["labels"],
        logging_steps=25,
        eval_accumulation_steps=16,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = SoftBCETrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=PatternCollator(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        low_loss_weight=args.low_loss_weight,
        middle_loss_weight=args.middle_loss_weight,
        high_loss_weight=args.high_loss_weight,
        mse_coefficient=args.mse_coefficient,
        loss_weight_normalizer=loss_weight_normalizer,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ],
    )
    if trainer.is_world_process_zero():
        model.print_trainable_parameters()
        print(
            f"GPUs={world_size}, precision={precision}, effective batch="
            f"{world_size * args.batch_size * args.gradient_accumulation}"
        )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output / "final"))
    trainer.save_state()
    metrics = trainer.evaluate()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / "final")
        metadata = {
            "task": "korean_linguistic_name_pattern",
            "base_model": args.model,
            "base_revision": resolved_revision or args.revision,
            "max_length": args.max_length,
            "score_calibrated": False,
            "precision": precision,
            "world_size": world_size,
            "arguments": vars(args),
            "train_sha256": sha256_file(args.train_file),
            "validation_sha256": sha256_file(args.validation_file),
            "train_metrics": result.metrics,
            "validation_metrics": metrics,
            "training_objective": {
                "loss": "weighted_soft_bce_plus_mse",
                "weights": loss_weights,
                "mse_coefficient": args.mse_coefficient,
                "weight_normalizer": loss_weight_normalizer,
                "train_bin_counts": train_bin_counts,
                "selection_metric": args.selection_metric,
                "evaluation_loss": "unweighted_soft_bce",
            },
            "peak_vram_gib_rank0": torch.cuda.max_memory_allocated() / 1024**3,
        }
        write_json(output / "final" / "run_config.json", metadata)
        print(f"Saved adapter, classification head and tokenizer to {output / 'final'}")


if __name__ == "__main__":
    main()
