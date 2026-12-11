#!/usr/bin/env python3
"""Classify romanized names by Korean naming pattern.

Classes
  0  non-Korean                               Wei Zhang, Susan Gilbert
  1  Korean                                   Kim Minsoo, Min-soo Kim
  2  Western given name + Korean surname      David Kim, Daniel Minsoo Kim

Binary decision (threshold 0.5 by default)
  include   P(1) + P(2)   overseas-style names count as Korean
  exclude   P(1)          only Korean-style names count

Examples
  python predict.py "Kim Minsoo" "David Kim" "Wei Zhang"
  python predict.py --file names.txt --json
  python predict.py --eval testsets/shared-test-set/test.jsonl
  python predict.py                      # interactive

The model is read from --model, then $NAME_PATTERN_MODEL, then ./models/<name> if it exists,
and otherwise downloaded from the Hugging Face Hub.
"""

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HUB_REPO = "yojun313/korean-name-pattern-classification"
HUB_SUBFOLDER = (
    "qwen3_lora"  # the Hub repo holds the three methods of the project, one per folder
)
LOCAL_DIR = (
    Path(__file__).resolve().parent / "models" / HUB_REPO.split("/")[1] / HUB_SUBFOLDER
)
LABELS = ["non-Korean", "Korean", "Western given + Korean surname"]
MAX_TOKENS = 64


def resolve_model(explicit=None):
    if explicit:
        return explicit
    if os.environ.get("NAME_PATTERN_MODEL"):
        return os.environ["NAME_PATTERN_MODEL"]
    here = Path(__file__).resolve().parent
    if (here / "config.json").is_file():  # running inside a clone of the model repo
        return str(here)
    if (LOCAL_DIR / "config.json").is_file():
        return str(LOCAL_DIR)
    return HUB_REPO


def normalize(name):
    return " ".join(unicodedata.normalize("NFC", name).split())


class NameClassifier:
    def __init__(self, model=None, device=None):
        source = resolve_model(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = (
            torch.bfloat16
            if str(self.device).startswith("cuda") and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        where = {"subfolder": HUB_SUBFOLDER} if source == HUB_REPO else {}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **where)
        self.tokenizer.padding_side = (
            "right"  # the classifier reads the last non-padding token
        )
        if (Path(source) / "adapter_config.json").is_file():
            # A training output folder (LoRA adapter, not merged): load the base model with
            # three classes first, then the adapter.
            from peft import PeftModel

            run = json.loads((Path(source) / "run_config.json").read_text())
            base = AutoModelForSequenceClassification.from_pretrained(
                run["base_model"],
                revision=run["base_revision"],
                num_labels=3,
                dtype=dtype,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            self.model = PeftModel.from_pretrained(base, source)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                source, dtype=dtype, **where
            )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def probabilities(self, names, batch_size=256):
        """Return one [P(0), P(1), P(2)] list per name."""
        names = [normalize(n) for n in names]
        out = []
        for start in range(0, len(names), batch_size):
            batch = self.tokenizer(
                names[start : start + batch_size],
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**batch).logits.float()
            out += torch.softmax(logits, dim=-1).cpu().tolist()
        return out

    def classify(self, names, policy="include", threshold=0.5):
        results = []
        for name, p in zip(names, self.probabilities(names)):
            score = p[1] + p[2] if policy == "include" else p[1]
            cls = max(range(3), key=p.__getitem__)
            results.append(
                {
                    "name": normalize(name),
                    "class": cls,
                    "label": LABELS[cls],
                    "p0": round(p[0], 4),
                    "p1": round(p[1], 4),
                    "p2": round(p[2], 4),
                    "score": round(score, 4),
                    "korean": score >= threshold,
                }
            )
        return results


def print_table(rows, policy):
    width = max(len(r["name"]) for r in rows)
    print(f"{'name':<{width}}  class  P(0)    P(1)    P(2)    {policy:<7}  label")
    for r in rows:
        mark = "yes" if r["korean"] else "no"
        print(
            f"{r['name']:<{width}}  {r['class']:>5}  {r['p0']:.4f}  {r['p1']:.4f}  {r['p2']:.4f}  {mark:<7}  {r['label']}"
        )


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def evaluate(classifier, path, threshold):
    names, truth = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                names.append(row.get("text") or row["name"])
                truth.append(
                    int(
                        row["pattern_class"]
                        if "pattern_class" in row
                        else row["label3"]
                    )
                )
    probs = classifier.probabilities(names)
    pred = [max(range(3), key=p.__getitem__) for p in probs]
    matrix = [[0] * 3 for _ in range(3)]
    for t, p in zip(truth, pred):
        matrix[t][p] += 1
    class_f1 = [
        f1(
            matrix[c][c],
            sum(matrix[r][c] for r in range(3)) - matrix[c][c],
            sum(matrix[c]) - matrix[c][c],
        )
        for c in range(3)
    ]
    print(f"{len(names):,} names from {path}")
    print(f"accuracy  {sum(matrix[c][c] for c in range(3)) / len(names):.4f}")
    print(
        f"macro F1  {sum(class_f1) / 3:.4f}   per class: "
        + "  ".join(f"{v:.4f}" for v in class_f1)
    )
    print("confusion matrix (rows: true, columns: predicted)")
    for c in range(3):
        print(f"  true {c}  " + "  ".join(f"{v:>7,}" for v in matrix[c]))
    for policy, positive in (("include", (1, 2)), ("exclude", (1,))):
        tp = fp = fn = 0
        for t, p in zip(truth, probs):
            said = (p[1] + p[2] if policy == "include" else p[1]) >= threshold
            is_pos = t in positive
            tp += said and is_pos
            fp += said and not is_pos
            fn += is_pos and not said
        print(
            f"{policy} policy  precision {tp / (tp + fp):.4f}  recall {tp / (tp + fn):.4f}  "
            f"F1 {f1(tp, fp, fn):.4f}  (FP {fp}, FN {fn})"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="names to classify")
    parser.add_argument("--file", help="text file with one name per line")
    parser.add_argument(
        "--eval",
        metavar="JSONL",
        help="labeled file with 'text' and 'pattern_class' fields",
    )
    parser.add_argument("--model", help="local directory or Hugging Face repo id")
    parser.add_argument("--policy", choices=["include", "exclude"], default="include")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument(
        "--json", action="store_true", help="print one JSON object per name"
    )
    args = parser.parse_args()

    classifier = NameClassifier(args.model, args.device)
    if args.eval:
        evaluate(classifier, args.eval, args.threshold)
        return
    names = list(args.names)
    if args.file:
        names += [
            line.strip() for line in open(args.file, encoding="utf-8") if line.strip()
        ]
    if not names:
        print("Type a name and press Enter (empty line to quit).")
        while True:
            try:
                name = input("> ").strip()
            except EOFError:
                break
            if not name:
                break
            print_table(
                classifier.classify([name], args.policy, args.threshold), args.policy
            )
        return
    rows = classifier.classify(names, args.policy, args.threshold)
    if args.json:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
    else:
        print_table(rows, args.policy)


if __name__ == "__main__":
    sys.exit(main())
