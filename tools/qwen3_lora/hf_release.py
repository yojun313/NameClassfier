"""Package the Qwen3 + LoRA model for the Hugging Face Hub.

    uv run python tools/qwen3_lora/hf_release.py export   # build hf_export/qwen3_lora/ and check it

`export` merges the LoRA adapter into Qwen3-0.6B-Base, so the published model loads with plain
`transformers` and needs no PEFT code. The original adapter is copied to `adapter/` as well.
All three methods go to one Hub repo, one folder each; `tools/hf_release.py upload` builds the
three folders and pushes them together.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from predict import HUB_REPO, NameClassifier  # noqa: E402
from release_common import (  # noqa: E402
    GITHUB,
    LIMITATIONS,
    TASK,
    copy_results,
    dataset_sentence,
    results_section,
)

RUN = ROOT / "results/qwen3_lora"
ADAPTER = RUN / "model/final"
EXPORT = ROOT / "hf_export" / "qwen3_lora"
TEST_SET = ROOT / "testsets/shared-test-set/test.jsonl"
ID2LABEL = {0: "non_korean", 1: "korean", 2: "western_given_korean_surname"}

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
library_name: transformers
pipeline_tag: text-classification
language:
- en
- ko
tags:
- name-classification
- korean
- romanization
- lora
---

# Korean name-pattern classifier (Qwen3-0.6B + LoRA)

{task}
For this model: include is `P(1) + P(2) >= 0.5`, exclude is `P(1) >= 0.5`.

## Quick start

```bash
git clone https://huggingface.co/{repo}
cd {name}/qwen3_lora
pip install -r requirements.txt
python predict.py "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"
```

```
name        class  P(0)    P(1)    P(2)    include  label
Kim Minsoo      1  0.0000  1.0000  0.0000  yes      Korean
David Kim       2  0.0000  0.0000  1.0000  yes      Western given + Korean surname
Wei Zhang       0  1.0000  0.0000  0.0000  no       non-Korean
S. W. Park      1  0.0000  1.0000  0.0000  yes      Korean
```

`python predict.py` without arguments starts an interactive prompt; `--file names.txt` reads one
name per line; `--policy exclude` switches the binary rule; `--json` prints JSON lines.

From Python:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="qwen3_lora")
model = AutoModelForSequenceClassification.from_pretrained(
    repo, subfolder="qwen3_lora", dtype=torch.float32
).eval()

names = ["Kim Minsoo", "David Kim", "Wei Zhang"]
batch = tokenizer(names, add_special_tokens=False, padding=True, return_tensors="pt")
with torch.inference_mode():
    probs = torch.softmax(model(**batch).logits, dim=-1)
print(probs)   # columns: P(0), P(1), P(2)
```

Two details matter: pass `add_special_tokens=False`, and keep right padding (the default in this
repo's tokenizer config). The classifier reads the last non-padding token.

{results}
These numbers come from the LoRA adapter as trained. The weights in this repository are the
adapter merged into the base model and stored in bf16; `release_check.json` records how closely
the two agree on the first 2,000 test names.

## Training

- Base model: `Qwen/Qwen3-0.6B-Base`, frozen. LoRA rank 16, alpha 32, dropout 0.05 on the q, k, v
  and o projections, plus a linear 3-class head on the last token.
- Data: {dataset}.
  Sources are Wikidata, official athlete lists, synthetic personas, romanized synthetic Korean
  names (including rare surnames such as Namgung and Jegal, older spellings, spaced syllables and
  initials), and synthesized "Western given name + Korean surname" combinations. 7.1% of the names
  belong to real people. Labels come from the source and from dictionary rules, not from a model.
- 3 epochs, AdamW, learning rate 1e-4, cosine schedule, batch 64 per GPU on 2 GPUs, bf16,
  4 h 34 min. The checkpoint with the best validation macro F1 (epoch 3) is the released one.

{limitations}
## Files

| File | Content |
|---|---|
| `model.safetensors`, `config.json` | merged model (bf16) |
| `tokenizer*.json`, `vocab.json`, `merges.txt` | tokenizer |
| `adapter/` | the LoRA adapter and head as trained |
| `predict.py`, `requirements.txt` | command-line classifier |
| `release_check.json` | agreement between adapter and merged weights |
| `results/` | training record, metrics and evaluation report |

Code, data description and error lists: {github}
"""


def load_adapter_model():
    config = json.loads((ADAPTER / "run_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    tokenizer.padding_side = "right"
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"],
        revision=config["base_revision"],
        num_labels=3,
        dtype=torch.float32,
        pad_token_id=tokenizer.pad_token_id,
    )
    return PeftModel.from_pretrained(base, ADAPTER), tokenizer, config


@torch.inference_mode()
def adapter_probabilities(model, tokenizer, names, batch_size=64):
    out = []
    for start in range(0, len(names), batch_size):
        batch = tokenizer(
            names[start : start + batch_size],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        out += torch.softmax(model(**batch).logits.float(), dim=-1).tolist()
    return out


def export(args):
    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    EXPORT.mkdir(parents=True)
    peft_model, tokenizer, config = load_adapter_model()
    peft_model.eval()

    rows = [json.loads(line) for line in TEST_SET.open(encoding="utf-8")][
        : args.check_rows
    ]
    names = [row["text"] for row in rows]
    before = adapter_probabilities(peft_model, tokenizer, names)

    merged = peft_model.merge_and_unload()
    merged.config.id2label = ID2LABEL
    merged.config.label2id = {v: k for k, v in ID2LABEL.items()}
    merged.config.problem_type = "single_label_classification"
    merged.config.use_cache = True
    merged.to(torch.bfloat16).save_pretrained(EXPORT, safe_serialization=True)
    tokenizer.save_pretrained(EXPORT)

    shutil.copytree(
        ADAPTER,
        EXPORT / "adapter",
        ignore=shutil.ignore_patterns(
            "training_args.bin",
            "README.md",
            "tokenizer*",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ),
    )
    run_config = EXPORT / "adapter/run_config.json"
    run_config.write_text(
        run_config.read_text(encoding="utf-8").replace(str(ROOT) + "/", ""),
        encoding="utf-8",
    )
    copy_results("qwen3_lora", EXPORT)
    shutil.copy2(ROOT / "predict.py", EXPORT / "predict.py")
    (EXPORT / "requirements.txt").write_text(
        "torch>=2.2\ntransformers>=4.56\nsafetensors\n", encoding="utf-8"
    )
    (EXPORT / "README.md").write_text(
        MODEL_CARD.replace("{repo}", args.repo)
        .replace("{name}", args.repo.split("/")[1])
        .replace("{task}", TASK)
        .replace("{results}", results_section("qwen3_lora"))
        .replace("{dataset}", dataset_sentence("qwen3_lora"))
        .replace("{limitations}", LIMITATIONS)
        .replace("{github}", GITHUB),
        encoding="utf-8",
    )

    # The published weights are bf16; make sure they still agree with the adapter.
    after = NameClassifier(str(EXPORT), "cpu").probabilities(names)
    top = lambda p: max(range(3), key=p.__getitem__)
    same = sum(top(a) == top(b) for a, b in zip(before, after))
    truth = [row["pattern_class"] for row in rows]
    check = {
        "rows": len(rows),
        "test_file": str(TEST_SET.relative_to(ROOT)),
        "same_predicted_class": same,
        "max_probability_difference": round(
            max(abs(x - y) for a, b in zip(before, after) for x, y in zip(a, b)), 6
        ),
        "adapter_accuracy": round(
            sum(top(p) == t for p, t in zip(before, truth)) / len(rows), 4
        ),
        "merged_accuracy": round(
            sum(top(p) == t for p, t in zip(after, truth)) / len(rows), 4
        ),
        "base_model": config["base_model"],
        "base_revision": config["base_revision"],
    }
    (EXPORT / "release_check.json").write_text(
        json.dumps(check, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(check, indent=2))
    if same < len(rows) * 0.995:
        raise SystemExit("Merged model disagrees with the adapter; not safe to upload.")
    print(f"Export ready: {EXPORT}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["export"])
    parser.add_argument("--repo", default=HUB_REPO, help="Hugging Face repo id")
    parser.add_argument(
        "--check-rows",
        type=int,
        default=2000,
        help="test rows used to compare adapter and merged model",
    )
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
