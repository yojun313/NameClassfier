"""Package the trained model for the Hugging Face Hub and upload it.

    uv run python tools/qwen3_lora/hf_release.py export            # build hf_export/ and check it
    uv run python tools/qwen3_lora/hf_release.py upload            # export if needed, then push
    uv run python tools/qwen3_lora/hf_release.py upload --private  # first push as a private repo

`export` merges the LoRA adapter into Qwen3-0.6B-Base, so the published model loads with plain
`transformers` and needs no PEFT code. The original adapter is copied to `adapter/` as well.
`upload` uses the token from `hf auth login` or the HF_TOKEN environment variable.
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
from predict import HUB_REPO, NameClassifier  # noqa: E402

RUN = ROOT / "results/qwen3_lora"
ADAPTER = RUN / "model/final"
EXPORT = ROOT / "hf_export"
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

Takes a romanized personal name and says which naming pattern it follows.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Kim Minsoo, Min-soo Kim |
| 2 | Western given name + Korean surname (surname last) | David Kim, Daniel Minsoo Kim |

The label describes how the name is written. It is not a statement about a person's nationality
or ethnicity.

Class 2 is kept separate so that the caller can decide what counts as Korean:

- include policy: `P(1) + P(2) >= 0.5` (overseas-style names count)
- exclude policy: `P(1) >= 0.5` (only Korean-style names count)

## Quick start

```bash
git clone https://huggingface.co/{repo}
cd {name}
pip install -r requirements.txt
python predict.py "Kim Minsoo" "David Kim" "Wei Zhang"
```

```
name        class  P(0)    P(1)    P(2)    include  label
Kim Minsoo      1  0.0000  1.0000  0.0000  yes      Korean
David Kim       2  0.0002  0.0001  0.9998  yes      Western given + Korean surname
Wei Zhang       0  1.0000  0.0000  0.0000  no       non-Korean
```

`python predict.py` without arguments starts an interactive prompt; `--file names.txt` reads one
name per line; `--policy exclude` switches the binary rule; `--json` prints JSON lines.

From Python:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=torch.float32).eval()

names = ["Kim Minsoo", "David Kim", "Wei Zhang"]
batch = tokenizer(names, add_special_tokens=False, padding=True, return_tensors="pt")
with torch.inference_mode():
    probs = torch.softmax(model(**batch).logits, dim=-1)
print(probs)   # columns: P(0), P(1), P(2)
```

Two details matter: pass `add_special_tokens=False`, and keep right padding (the default in this
repo's tokenizer config). The classifier reads the last non-padding token.

## Results

Shared test set: 30,000 names, 10,000 per class, no name or name group shared
with the training data.

| Metric | Value |
|---|---:|
| Accuracy | 0.9959 |
| Macro F1 | 0.9959 |
| F1, class 0 / 1 / 2 | 0.9964 / 0.9965 / 0.9950 |
| Include policy: precision / recall / F1 | 0.9993 / 0.9972 / 0.9982 |
| Exclude policy: precision / recall / F1 | 0.9943 / 0.9988 / 0.9966 |

Confusion matrix (rows: true class, columns: predicted):

| | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,986 | 12 | 2 |
| 1 | 10 | 9,988 | 2 |
| 2 | 49 | 47 | 9,904 |

These numbers come from the LoRA adapter as trained. The weights in this repository are the
adapter merged into the base model and stored in bf16; on the same 30,000 names they differ from
the adapter on one name (123 errors instead of 122). `release_check.json` records the comparison
made when the release was built.

## Training

- Base model: `Qwen/Qwen3-0.6B-Base`, frozen. LoRA rank 16, alpha 32, dropout 0.05 on the q, k, v
  and o projections, plus a linear 3-class head on the last token.
- Data: 3,883,091 training names (2,210,152 / 1,543,719 / 129,220 for classes 0 / 1 / 2).
  Sources are Wikidata, official athlete lists, synthetic personas, romanized synthetic Korean
  names, and synthesized "Western given name + Korean surname" combinations. 7.8% of the names
  belong to real people. Labels come from the source and from dictionary rules, not from a model.
- 3 epochs, AdamW, learning rate 1e-4, cosine schedule, batch 64 per GPU on 2 GPUs, bf16,
  4 h 09 min. The checkpoint with the best validation macro F1 (epoch 2) is the released one.

## Limitations

- 79% of the test set is synthetic and its labels follow the same rules as the training data, so
  the scores above are not what to expect on names from another source.
- The test set is balanced 1:1:1. Where non-Korean names dominate, precision will be lower.
- Only 11 real people are in class 2 of the test set. Performance on real overseas-Korean names
  is unknown.
- Class 2 covers "given name + surname" order only. A name written surname-first with a Western
  given name ("Lee Vicki") is outside the training data.
- Errors cluster on Western given names that resemble Korean syllables (Mirna, Mirta) and on
  short surnames shared across cultures.
- A name alone cannot establish who someone is. Do not use the output to make decisions about
  individuals.

## Files

| File | Content |
|---|---|
| `model.safetensors`, `config.json` | merged model (bf16) |
| `tokenizer*.json`, `vocab.json`, `merges.txt` | tokenizer |
| `adapter/` | the LoRA adapter and head as trained |
| `predict.py`, `requirements.txt` | command-line classifier |
| `release_check.json` | agreement between adapter and merged weights |

Code, data description and evaluation reports: https://github.com/yojun313/NameClassfier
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
    EXPORT.mkdir()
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
    shutil.copy2(ROOT / "predict.py", EXPORT / "predict.py")
    (EXPORT / "requirements.txt").write_text(
        "torch>=2.2\ntransformers>=4.56\nsafetensors\n", encoding="utf-8"
    )
    (EXPORT / "README.md").write_text(
        MODEL_CARD.replace("{repo}", args.repo).replace(
            "{name}", args.repo.split("/")[1]
        ),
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


def upload(args):
    from huggingface_hub import HfApi

    if not (EXPORT / "model.safetensors").is_file():
        export(args)
    api = HfApi()
    user = api.whoami()["name"]  # fails with a clear message when not logged in
    print(f"Uploading {EXPORT} to {args.repo} as {user}")
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(EXPORT),
        repo_id=args.repo,
        repo_type="model",
        commit_message=args.message,
    )
    print(f"Done: https://huggingface.co/{args.repo}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["export", "upload"])
    parser.add_argument("--repo", default=HUB_REPO, help="Hugging Face repo id")
    parser.add_argument(
        "--private", action="store_true", help="create the repo as private"
    )
    parser.add_argument("--message", default="Upload Korean name-pattern classifier")
    parser.add_argument(
        "--check-rows",
        type=int,
        default=2000,
        help="test rows used to compare adapter and merged model",
    )
    args = parser.parse_args()
    {"export": export, "upload": upload}[args.command](args)


if __name__ == "__main__":
    main()
