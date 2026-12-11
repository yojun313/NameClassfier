"""Build the Hub release of all three methods and upload it as one repository.

    uv run python tools/hf_release.py export            # build hf_export/ (three folders and the card)
    uv run python tools/hf_release.py upload            # export, then push
    uv run python tools/hf_release.py upload --private  # first push as a private repo

The Hub repo holds one folder per method (`qwen3_lora/`, `svm/`, `charlm/`), each with its model,
its `predict.py`, its card and its `results/`. `upload` uses the token from `hf auth login` or
HF_TOKEN and replaces the content of the repo: files that are not in the new export are deleted
there, so the Hub always holds the latest models only.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from release_common import (  # noqa: E402
    GITHUB,
    LIMITATIONS,
    METHODS,
    NAMES,
    REPO,
    TASK,
    metrics,
    upload,
)

EXPORT = ROOT / "hf_export"
GROUPS = {"qwen3_lora": [], "svm": ["--group", "svm"], "charlm": ["--group", "charlm"]}
ABOUT = {
    "qwen3_lora": "Qwen3-0.6B-Base with a LoRA adapter (rank 16) and a 3-class head, by Yojun Moon. "
    "Merged weights, loads with plain `transformers`. Gives probabilities.",
    "svm": "Linear SVM on character TF-IDF, surname-role features and six style-profile scores, by "
    "Minsu Kim. CPU only, about 10 MB. Gives margins, not probabilities.",
    "charlm": "One character 7-gram language model per class plus per-word scores and a logistic "
    "regression, by Mose Kim. CPU only, about 400 MB. Gives probabilities.",
}

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
pipeline_tag: text-classification
language:
- en
- ko
tags:
- name-classification
- korean
- romanization
- lora
- svm
- n-gram
---

# Korean name-pattern classification

Three models for one task, trained on the same data and scored on the same test set.

{task}
## Models

| Folder | Model | Macro F1 | Errors | Include recall | Exclude precision |
|---|---|---:|---:|---:|---:|
{rows}

Macro F1 and errors are three-class, on the shared test set: 30,000 names, 10,000 per class, no
name or name group shared with the training data. Recall and precision are those of the two
binary policies. Each folder has its own card with the full table, the confusion matrix and
`results/evaluation/REPORT.md`.

{about}

## Quick start

```bash
git clone https://huggingface.co/{repo}
cd {name}

# Qwen3 + LoRA (GPU or CPU)
pip install -r qwen3_lora/requirements.txt
python qwen3_lora/predict.py "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"

# Linear SVM (CPU)
pip install -r svm/requirements.txt
python svm/predict.py "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"

# Character n-gram language model (CPU)
pip install -r charlm/requirements.txt
python charlm/predict.py --words "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"
```

The Qwen model also loads straight from the Hub:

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

Pass `add_special_tokens=False` and keep right padding: the classifier reads the last non-padding
token. `svm/model.joblib` and `charlm/model.pkl` are Python pickles; unpickling runs code, so load
them only from a source you trust.

{limitations}
Code, data description, paper and error lists: {github}
"""


def export(args):
    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    for method in METHODS:
        subprocess.run(
            [
                "uv",
                "run",
                *GROUPS[method],
                "python",
                f"tools/{method}/hf_release.py",
                "export",
                "--repo",
                args.repo,
            ],
            cwd=ROOT,
            check=True,
        )
        # Only the card at the top of the repo carries Hub metadata.
        card = EXPORT / method / "README.md"
        card.write_text(
            re.sub(
                r"\A---\n.*?\n---\n+", "", card.read_text(encoding="utf-8"), flags=re.S
            ),
            encoding="utf-8",
        )
    rows = []
    for method in METHODS:
        inc, exc = (
            metrics(method, "shared-test-include"),
            metrics(method, "shared-test-exclude"),
        )
        t = inc["three_class"]
        wrong = inc["rows"] - sum(t["confusion_matrix"][i][i] for i in range(3))
        rows.append(
            f"| [`{method}/`]({method}/) | {NAMES[method]} | {t['macro_f1']:.4f} | {wrong} | "
            f"{inc['metrics']['test_recall']:.4f} | {exc['metrics']['test_precision']:.4f} |"
        )
    (EXPORT / "README.md").write_text(
        CARD.replace("{task}", TASK)
        .replace("{rows}", "\n".join(rows))
        .replace("{about}", "\n".join(f"- `{m}/`: {ABOUT[m]}" for m in METHODS))
        .replace("{repo}", args.repo)
        .replace("{name}", args.repo.split("/")[1])
        .replace("{limitations}", LIMITATIONS)
        .replace("{github}", GITHUB),
        encoding="utf-8",
    )
    print(f"Export ready: {EXPORT}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["export", "upload"])
    parser.add_argument("--repo", default=REPO, help="Hugging Face repo id")
    parser.add_argument(
        "--private", action="store_true", help="create the repo as private"
    )
    parser.add_argument("--message", default="Upload Korean name-pattern classifiers")
    args = parser.parse_args()
    export(args)
    if args.command == "upload":
        upload(EXPORT, args.repo, args.private, args.message)


if __name__ == "__main__":
    main()
