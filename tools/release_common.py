"""Pieces shared by the three Hub release scripts (tools/<method>/hf_release.py)."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/yojun313/NameClassfier"
REPO = (
    "yojun313/korean-name-pattern-classification"  # one Hub repo, one folder per method
)
METHODS = ("qwen3_lora", "svm", "charlm")
NAMES = {
    "qwen3_lora": "Qwen3-0.6B + LoRA",
    "charlm": "character n-gram language model",
    "svm": "linear SVM",
}

TASK = """Takes a romanized personal name and says which naming pattern it follows.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Kim Minsoo, Min-soo Kim, S. W. Park |
| 2 | Western given name + Korean surname (surname last) | David Kim, Daniel Minsoo Kim |

The label describes how the name is written. It is not a statement about a person's nationality
or ethnicity.

Class 2 is kept separate so that the caller can decide what counts as Korean:

- include policy: classes 1 and 2 count (overseas-style names included)
- exclude policy: class 1 only
"""

LIMITATIONS = """## Limitations

- 79% of the test set is synthetic and its labels follow the same rules as the training data, so
  the scores above are not what to expect on names from another source.
- The test set is balanced 1:1:1. Where non-Korean names dominate, precision will be lower.
- Only 11 real people are in class 2 of the test set. Performance on real overseas-Korean names
  is unknown.
- Class 2 covers "given name + surname" order only. A name written surname-first with a Western
  given name ("Lee Vicki") is outside the training data.
- Errors cluster on a few Western given names seen in training only inside non-Korean names
  (Paulina, Yessenia) or that resemble Korean syllables (Mirna), and on Taiwanese and Chinese
  names with a surname shared with Korean (Lee, Lim, Song).
- A name alone cannot establish who someone is. Do not use the output to make decisions about
  individuals.
"""


def metrics(method, evaluation):
    path = ROOT / f"results/{method}/evaluation/{evaluation}/metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_sentence(method):
    d = json.loads((ROOT / f"results/{method}/dataset.json").read_text())
    m = json.loads((ROOT / d["manifest_path"]).read_text(encoding="utf-8"))
    labels = m["splits"]["train"]["labels"]
    return (
        f"{d['splits']['train']['rows']:,} training names "
        f"({labels['0']:,} / {labels['1']:,} / {labels['2']:,} for classes 0 / 1 / 2)"
    )


def results_section(method):
    """Markdown: shared-test metrics, confusion matrix and the PCSS check of one method."""
    inc, exc = (
        metrics(method, "shared-test-include"),
        metrics(method, "shared-test-exclude"),
    )
    t, a, b = inc["three_class"], inc["metrics"], exc["metrics"]
    cm = t["confusion_matrix"]
    out = f"""## Results

Shared test set: 30,000 names, 10,000 per class, no name or name group shared with the training
data.

| Metric | Value |
|---|---:|
| Accuracy | {t["accuracy"]:.4f} |
| Macro F1 | {t["macro_f1"]:.4f} |
| F1, class 0 / 1 / 2 | {t["f1_class0"]:.4f} / {t["f1_class1"]:.4f} / {t["f1_class2"]:.4f} |
| Include policy: precision / recall / F1 | {a["test_precision"]:.4f} / {a["test_recall"]:.4f} / {a["test_f1"]:.4f} |
| Exclude policy: precision / recall / F1 | {b["test_precision"]:.4f} / {b["test_recall"]:.4f} / {b["test_f1"]:.4f} |

Confusion matrix (rows: true class, columns: predicted):

| | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | {cm[0][0]:,} | {cm[0][1]:,} | {cm[0][2]:,} |
| 1 | {cm[1][0]:,} | {cm[1][1]:,} | {cm[1][2]:,} |
| 2 | {cm[2][0]:,} | {cm[2][1]:,} | {cm[2][2]:,} |
"""
    pcss = ROOT / f"results/{method}/evaluation/pcss/summary.json"
    if pcss.exists():
        d = json.loads(pcss.read_text())
        g, speed = d["grok"]["include"], d["speed"]
        out += f"""
On the {d["names"]:,} author names of a real bibliography service (PCSS, built on DBLP) the model
makes the same include-policy decision as the external LLM API the service uses now on
{g["share_same"]:.2%} of the {g["names"]:,} names that have such a score. Those scores are not ground truth,
so this is agreement, not accuracy. Speed on that run: {speed["names_per_second"]:,} names per second on
{speed["hardware"]}.
"""
    others = [
        f"{NAMES[m]} (`../{m}/`) {metrics(m, 'shared-test-include')['three_class']['macro_f1']:.4f}"
        for m in METHODS
        if m != method
    ]
    out += (
        "\nThe same task with the other two methods of the project (macro F1 on the same test set): "
        + ", ".join(others)
        + ".\nThe full report is in `results/evaluation/REPORT.md`.\n"
    )
    return out


def copy_results(method, export):
    """Copy the tracked result files (no model, no per-name predictions) to <export>/results."""
    shutil.copytree(
        ROOT / f"results/{method}",
        export / "results",
        # No per-name file leaves the machine: only summaries and reports are published.
        ignore=shutil.ignore_patterns(
            "model", "*.jsonl", "*.csv", "ERRORS.md", "errors_summary.json"
        ),
    )
    readme = export / "results/README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8")
        + f"\nThis is a copy without the model and the per-name error lists; those are in {GITHUB}"
        f" under `results/{method}/`.\n",
        encoding="utf-8",
    )


def upload(export, repo, private=False, message="Upload model"):
    """Push the folder and delete every file of the repo that is not in it: the Hub holds the
    latest model only."""
    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]  # fails with a clear message when not logged in
    print(f"Uploading {export} to {repo} as {user}")
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(export),
        repo_id=repo,
        repo_type="model",
        commit_message=message,
        delete_patterns="*",
    )
    print(f"Done: https://huggingface.co/{repo}")
