"""Package the character n-gram LM for the Hugging Face Hub and upload it.

    uv run --group charlm python tools/charlm/hf_release.py export   # build hf_export/charlm/ and check it

The export holds the fitted model (a pickle), the `charlm` package it needs, `predict.py`, the
card and the result files. All three methods go to one Hub repo, one folder each;
`tools/hf_release.py upload` builds the three folders and pushes them together.
"""

import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from release_common import (  # noqa: E402
    GITHUB,
    LIMITATIONS,
    REPO,
    TASK,
    copy_results,
    dataset_sentence,
    results_section,
)

MODEL = ROOT / "results/charlm/model/model.pkl"
EXPORT = ROOT / "hf_export" / "charlm"
EXAMPLES = ["Kim Minsoo", "David Kim", "Wei Zhang", "S. W. Park"]

CARD = """---
license: apache-2.0
library_name: scikit-learn
pipeline_tag: text-classification
language:
- en
- ko
tags:
- name-classification
- korean
- romanization
- n-gram
---

# Korean name-pattern classifier (character n-gram language model)

By Mose Kim. No neural network and no pretraining: one character 7-gram language model per class
(interpolated Kneser-Ney), a score for every word (Korean-word model against foreign-word model),
and a multinomial logistic regression fitted on the validation split that turns these into three
probabilities. It trains on a CPU in a few minutes.

{task}
For this model: include is `P(1) + P(2) >= 0.5`, exclude is `P(1) >= 0.5`.

## Quick start

```bash
git clone https://huggingface.co/{repo}
cd {name}/charlm
pip install -r requirements.txt
python predict.py --words "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"
```

```
{example}
```

`--words` also prints the per-word scores (positive = Korean-like word). From Python:

```python
import pickle
from charlm import NamePatternClassifier  # the package in this repo; needed to unpickle

clf = pickle.load(open("model.pkl", "rb"))
print(clf.predict_proba(["Kim Minsoo", "David Kim"]))   # columns: P(0), P(1), P(2)
```

`model.pkl` is a Python pickle. Unpickling runs code, so load it only from a source you trust. It
was written with Python {python}, numpy {numpy}, scikit-learn {sklearn} and pandas {pandas}.

{results}
## Training

- Data: {dataset}, the same dataset as the other two methods of the project.
- Settings chosen on the validation split only: n = 7 for the whole-name models, a mixture of
  class-0 models, n = 7 for the per-word scores (`results/selected_config.json`).

{limitations}
## Files

| File | Content |
|---|---|
| `model.pkl` | the fitted classifier (about 400 MB) |
| `charlm/` | the Python package the pickle needs |
| `predict.py`, `requirements.txt` | command-line classifier |
| `results/` | settings, metrics and evaluation report |

Code, data description and error lists: {github}
"""


def export(args):
    import numpy
    import pandas
    import sklearn

    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    EXPORT.mkdir(parents=True)
    shutil.copy2(MODEL, EXPORT / "model.pkl")
    shutil.copytree(
        ROOT / "src/charlm",
        EXPORT / "charlm",
        ignore=shutil.ignore_patterns("__pycache__", "README.md"),
    )
    shutil.copy2(ROOT / "tools/charlm/predict.py", EXPORT / "predict.py")
    (EXPORT / "requirements.txt").write_text(
        f"numpy>=2.0\nscipy>=1.10\npandas>=2.0\nscikit-learn=={sklearn.__version__}\n",
        encoding="utf-8",
    )
    copy_results("charlm", EXPORT)
    # Run the exported copy on its own, as a user of the Hub repo would.
    example = subprocess.run(
        [sys.executable, "predict.py", "--words", *EXAMPLES],
        cwd=EXPORT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.rstrip()
    print(example)
    with open(EXPORT / "model.pkl", "rb") as f:
        sys.path.insert(0, str(EXPORT))
        classes = pickle.load(f).predict_proba(EXAMPLES).argmax(1).tolist()
    if classes != [1, 2, 0, 1]:
        raise SystemExit(f"Unexpected classes for the examples: {classes}")
    for cache in EXPORT.rglob("__pycache__"):
        shutil.rmtree(cache)
    (EXPORT / "README.md").write_text(
        CARD.replace("{repo}", args.repo)
        .replace("{name}", args.repo.split("/")[1])
        .replace("{task}", TASK)
        .replace("{example}", example)
        .replace("{results}", results_section("charlm"))
        .replace("{dataset}", dataset_sentence("charlm"))
        .replace("{limitations}", LIMITATIONS)
        .replace("{github}", GITHUB)
        .replace("{python}", sys.version.split()[0])
        .replace("{numpy}", numpy.__version__)
        .replace("{sklearn}", sklearn.__version__)
        .replace("{pandas}", pandas.__version__),
        encoding="utf-8",
    )
    print(f"Export ready: {EXPORT}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["export"])
    parser.add_argument("--repo", default=REPO, help="Hugging Face repo id")
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
