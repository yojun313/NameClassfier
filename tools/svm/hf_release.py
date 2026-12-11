"""Package the linear SVM for the Hugging Face Hub and upload it.

    uv run --group svm python tools/svm/hf_release.py export   # build hf_export/svm/ and check it

The export holds the fitted model (a joblib pickle), the `svm` package it needs, `predict.py`, the
card and the result files. All three methods go to one Hub repo, one folder each;
`tools/hf_release.py upload` builds the three folders and pushes them together.
"""

import argparse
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

MODEL = ROOT / "results/svm/model/model.joblib"
EXPORT = ROOT / "hf_export" / "svm"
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
- svm
---

# Korean name-pattern classifier (linear SVM)

By Minsu Kim. No neural network and no pretraining: a linear SVM on sparse features. The feature
vector is the character TF-IDF of the whole name, a second TF-IDF block for the words next to a
known Korean surname in first or last position, and six style-profile scores that say how Korean,
Chinese-sphere or Western those words look. It trains on a CPU in about ten minutes.

{task}
This model gives margins, not probabilities: include is "predicted class 1 or 2", exclude is
"predicted class 1".

## Quick start

```bash
git clone https://huggingface.co/{repo}
cd {name}/svm
pip install -r requirements.txt
python predict.py "Kim Minsoo" "David Kim" "Wei Zhang" "S. W. Park"
```

```
{example}
```

The three numbers are raw SVM margins, one per class; the largest wins. From Python:

```python
import svm   # the package in this repo; needed to load the model

bundle = svm.load("model.joblib")
print(svm.predict(bundle, ["Kim Minsoo", "David Kim"]))   # classes
print(svm.margins(bundle, ["Kim Minsoo", "David Kim"]))   # margins, one column per class
```

`model.joblib` is a Python pickle. Unpickling runs code, so load it only from a source you trust. It
was written with Python {python}, numpy {numpy}, scikit-learn {sklearn} and scipy {pandas}.

{results}
## Training

- Data: {dataset}, the same dataset as the other two methods of the project.
- `LinearSVC(C=1, class_weight="balanced")` on 332,778 features; character TF-IDF is `char_wb` 1-4
  with 100,000 terms. Training rows get their style-profile scores from 3-fold cross-fitting.
- The style-profile scores were designed after studying the errors of earlier SVM versions on the
  shared test set, so for this model that set is not a blind test.

{limitations}
## Files

| File | Content |
|---|---|
| `model.joblib` | vectorizer and classifier (about 10 MB) |
| `svm/` | the Python package the model needs |
| `predict.py`, `requirements.txt` | command-line classifier |
| `results/` | settings, metrics and evaluation report |

Code, data description and error lists: {github}
"""


def export(args):
    import numpy
    import scipy
    import sklearn

    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    EXPORT.mkdir(parents=True)
    shutil.copy2(MODEL, EXPORT / "model.joblib")
    shutil.copytree(
        ROOT / "src/svm",
        EXPORT / "svm",
        ignore=shutil.ignore_patterns("__pycache__", "README.md"),
    )
    shutil.copy2(ROOT / "tools/svm/predict.py", EXPORT / "predict.py")
    (EXPORT / "requirements.txt").write_text(
        f"numpy>=2.0\nscipy>=1.10\njoblib>=1.3\nscikit-learn=={sklearn.__version__}\n",
        encoding="utf-8",
    )
    copy_results("svm", EXPORT)
    # Run the exported copy on its own, as a user of the Hub repo would.
    example = subprocess.run(
        [sys.executable, "predict.py", *EXAMPLES],
        cwd=EXPORT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.rstrip()
    print(example)
    sys.path.insert(0, str(EXPORT))
    import svm

    classes = svm.predict(svm.load(EXPORT / "model.joblib"), EXAMPLES).tolist()
    if classes != [1, 2, 0, 1]:
        raise SystemExit(f"Unexpected classes for the examples: {classes}")
    for cache in EXPORT.rglob("__pycache__"):
        shutil.rmtree(cache)
    (EXPORT / "README.md").write_text(
        CARD.replace("{repo}", args.repo)
        .replace("{name}", args.repo.split("/")[1])
        .replace("{task}", TASK)
        .replace("{example}", example)
        .replace("{results}", results_section("svm"))
        .replace("{dataset}", dataset_sentence("svm"))
        .replace("{limitations}", LIMITATIONS)
        .replace("{github}", GITHUB)
        .replace("{python}", sys.version.split()[0])
        .replace("{numpy}", numpy.__version__)
        .replace("{sklearn}", sklearn.__version__)
        .replace("{pandas}", scipy.__version__),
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
