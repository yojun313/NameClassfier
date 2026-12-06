"""Qwen3 + LoRA + a 3-class head for Korean name patterns, with torchrun/Trainer DDP.

Classes: 0 non-Korean, 1 Korean, 2 Korean surname + Western given name.
Binary views of the same model:
  include policy  score = P(1) + P(2)   positive = class 1 or 2
  exclude policy  score = P(1)          positive = class 1
"""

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

from common import group_key, normalize_text, read_records, sha256_file, write_json

NUM_CLASSES = 3
CLASS_NAMES = ["non_korean", "korean", "korean_surname_western_given"]
POLICIES = {"include": (1, 2), "exclude": (1,)}
SELECTION_METRICS = [
    "macro_f1",
    "accuracy",
    "cross_entropy",
    "f1_include",
    "f1_exclude",
    "f1_class2",
]


def read_class_records(path, text_field="text", label_field="pattern_class"):
    rows = []
    for index, row in enumerate(read_records(path), 1):
        label = row.get(label_field)
        if isinstance(label, bool) or label not in (0, 1, 2):
            raise ValueError(f"{path}:{index}: '{label_field}' must be 0, 1 or 2")
        text = normalize_text(row.get(text_field))
        group = row.get("group_id", group_key(text))
        if not isinstance(group, str) or not group:
            raise ValueError(f"{path}:{index}: group_id must be a nonempty string")
        rows.append({"text": text, "pattern_class": int(label), "group_id": group})
    if not rows:
        raise ValueError(f"No labeled records in {path}")
    return rows


class ClassDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length, label_key="pattern_class"):
        self.items = []
        special = set(tokenizer.all_special_ids)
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
                        f"Group {row['group_id']}: {len(ids)} tokens; expected 1..{max_length}. Increase --max-length."
                    )
                if any(token in special for token in ids):
                    raise ValueError("Input contains a tokenizer control token")
                self.items.append(
                    {
                        "input_ids": ids,
                        "attention_mask": encoded["attention_mask"][i],
                        "labels": row[label_key],
                    }
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ClassCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, rows):
        features = [{k: v for k, v in row.items() if k != "labels"} for row in rows]
        batch = self.tokenizer.pad(
            features, padding=True, pad_to_multiple_of=8, return_tensors="pt"
        )
        batch["labels"] = torch.tensor(
            [row["labels"] for row in rows], dtype=torch.long
        )
        return batch


class ClassTrainer(Trainer):
    def __init__(
        self, *args, class_weights=(1.0, 1.0, 1.0), loss_weight_normalizer=1.0, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.loss_weight_normalizer = loss_weight_normalizer
        # compute_loss uses a minibatch mean, so Trainer handles accumulation scaling.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        targets = inputs["labels"].long().view(-1)
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits.float().view(-1, NUM_CLASSES)
        per_item = F.cross_entropy(logits, targets, reduction="none")
        if model.training:
            # Fixed train-distribution mean keeps DDP/accumulation scaling consistent.
            weights = self.class_weights.to(per_item.device)[targets]
            loss = (per_item * weights).mean() / self.loss_weight_normalizer
        else:
            # Evaluation always reports the unweighted cross entropy.
            loss = per_item.mean()
        return (loss, outputs) if return_outputs else loss


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64).reshape(-1, NUM_CLASSES)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_counts(truth, predicted):
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))
    div = lambda a, b: a / b if b else 0.0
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


def policy_score(probabilities, policy):
    return probabilities[:, list(POLICIES[policy])].sum(axis=1)


def class_metrics(probabilities, labels):
    """Three-class metrics plus both binary policy views at threshold 0.5."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    predicted = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": float(np.mean(predicted == y)),
        "cross_entropy": float(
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
        counts = binary_counts(
            np.isin(y, positive), policy_score(probabilities, policy) >= 0.5
        )
        for key, value in counts.items():
            metrics[f"{key}_{policy}"] = value
    return metrics


def compute_metrics(prediction):
    metrics = class_metrics(softmax(prediction.predictions), prediction.label_ids)
    metrics.pop(
        "confusion_matrix"
    )  # Trainer logs scalars only; the evaluator saves the matrix.
    return metrics


def parse_weights(value):
    try:
        weights = [float(x) for x in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "class weights must be three comma-separated numbers"
        )
    if len(weights) != NUM_CLASSES or any(
        not math.isfinite(w) or w <= 0 for w in weights
    ):
        raise argparse.ArgumentTypeError(
            "class weights must be three finite positive numbers"
        )
    return weights


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--validation-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument(
        "--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto"
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument(
        "--class-weights",
        type=parse_weights,
        default=[1.0, 1.0, 1.0],
        help="Training loss weights for classes 0,1,2, e.g. 1,1,2",
    )
    parser.add_argument(
        "--selection-metric", choices=SELECTION_METRICS, default="macro_f1"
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
    if args.early_stopping_patience < 1 or args.workers < 0:
        parser.error(
            "early-stopping-patience must be positive; workers must be nonnegative"
        )
    if args.model != "Qwen/Qwen3-0.6B-Base":
        parser.error("This implementation is configured for Qwen/Qwen3-0.6B-Base")
    missing = [
        str(Path(p).resolve())
        for p in (args.train_file, args.validation_file)
        if not Path(p).is_file()
    ]
    if missing:
        parser.error(
            "Training data is not ready. Missing files:\n" + "\n".join(missing)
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
    train_rows = read_class_records(args.train_file)
    validation_rows = read_class_records(args.validation_file)
    if {r["group_id"] for r in train_rows} & {r["group_id"] for r in validation_rows}:
        raise ValueError("Train/validation contain overlapping name groups")
    if any(
        len({group_key(r["text"]) for r in rows}) != len(rows)
        for rows in (train_rows, validation_rows)
    ):
        raise ValueError(
            "Duplicate normalized names; prepare a deduplicated dataset version"
        )
    if len(train_rows) < world_size * args.batch_size:
        raise ValueError(
            "Training set is too small for one complete DDP batch; lower --batch-size"
        )
    class_counts = [
        sum(r["pattern_class"] == c for r in train_rows) for c in range(NUM_CLASSES)
    ]
    if not all(class_counts):
        raise ValueError(f"Every class needs training rows; counts={class_counts}")
    loss_weight_normalizer = sum(
        n * w for n, w in zip(class_counts, args.class_weights)
    ) / len(train_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = ClassDataset(train_rows, tokenizer, args.max_length)
    validation_dataset = ClassDataset(validation_rows, tokenizer, args.max_length)
    del train_rows, validation_rows
    # FP16 autocast needs FP32 trainable weights for GradScaler; don't load FP16 here.
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=args.revision,
        num_labels=NUM_CLASSES,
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
        greater_is_better=args.selection_metric != "cross_entropy",
        label_names=["labels"],
        logging_steps=25,
        eval_accumulation_steps=16,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = ClassTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=ClassCollator(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        class_weights=args.class_weights,
        loss_weight_normalizer=loss_weight_normalizer,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ],
    )
    if trainer.is_world_process_zero():
        model.print_trainable_parameters()
        print(
            f"GPUs={world_size}, precision={precision}, effective batch="
            f"{world_size * args.batch_size * args.gradient_accumulation}, train class counts={class_counts}"
        )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output / "final"))
    trainer.save_state()
    metrics = trainer.evaluate()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / "final")
        metadata = {
            "task": "korean_name_pattern_3class",
            "num_labels": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "binary_policies": {
                "include": "score = P(1) + P(2)",
                "exclude": "score = P(1)",
            },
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
                "loss": "weighted_cross_entropy",
                "class_weights": args.class_weights,
                "weight_normalizer": loss_weight_normalizer,
                "train_class_counts": class_counts,
                "selection_metric": args.selection_metric,
                "evaluation_loss": "unweighted_cross_entropy",
            },
            "peak_vram_gib_rank0": torch.cuda.max_memory_allocated() / 1024**3,
        }
        write_json(output / "final" / "run_config.json", metadata)
        print(f"Saved adapter, classification head and tokenizer to {output / 'final'}")


if __name__ == "__main__":
    main()
