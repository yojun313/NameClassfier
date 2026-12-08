# Korean name-pattern classifier

A small model that reads a romanized personal name and says which naming pattern it follows.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Kim Minsoo, Min-soo Kim |
| 2 | Western given name + Korean surname (surname last) | David Kim, Daniel Minsoo Kim |

```
$ uv run python predict.py "Kim Minsoo" "David Kim" "Wei Zhang" "Kim Wilson"
name        class  P(0)    P(1)    P(2)    include  label
Kim Minsoo      1  0.0000  1.0000  0.0000  yes      Korean
David Kim       2  0.0002  0.0001  0.9998  yes      Western given + Korean surname
Wei Zhang       0  1.0000  0.0000  0.0000  no       non-Korean
Kim Wilson      0  0.9998  0.0002  0.0001  no       non-Korean
```

The model is Qwen3-0.6B-Base with a LoRA adapter and a 3-class head. On a held-out test set of
30,000 names it reaches a macro F1 of 0.9959.

- Model on the Hugging Face Hub: [`yojun313/korean-name-pattern-qwen3-0.6b`](https://huggingface.co/yojun313/korean-name-pattern-qwen3-0.6b)
- Paper: [`docs/PAPER_EN.pdf`](docs/PAPER_EN.pdf) (Korean original: [`docs/PAPER_KO.md`](docs/PAPER_KO.md))
- Slides: [`presentations/CSED490E_NameClassifier_Final.pdf`](presentations/CSED490E_NameClassifier_Final.pdf)
- Evaluation report: [`results/qwen3_lora/evaluation/REPORT.md`](results/qwen3_lora/evaluation/REPORT.md)

## Contents

- [Why this exists](#why-this-exists)
- [Quick start](#quick-start)
- [Using the classifier](#using-the-classifier)
- [Results](#results)
- [Data](#data)
- [Training and evaluation](#training-and-evaluation)
- [Web app](#web-app)
- [Publishing the model](#publishing-the-model)
- [Character n-gram language model](#character-n-gram-language-model)
- [Linear SVM](#linear-svm)
- [Repository layout](#repository-layout)
- [Comparison with other methods](#comparison-with-other-methods)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

## Why this exists

[PCSS](https://pcss.postech.ac.kr) (POSTECH Computer Scientist Search) looks for Korean researchers
among DBLP authors. It sends each author name to an external LLM API and a person reviews the
candidates that come back. This project replaces that API call with a local model that sees only
the name string.

Two decisions shaped the task.

Recall comes first. A name the model misses is never reviewed by anyone, while a false alarm is
simply removed by the reviewer.

"David Kim" is not forced into either side. Someone looking for overseas Korean researchers wants
that name; someone looking for Korean-style names does not. So it gets its own class, and the
yes/no decision is made afterwards from the three probabilities:

| Policy | Score | Counts as Korean |
|---|---|---|
| `include` | P(1) + P(2) | classes 1 and 2 |
| `exclude` | P(1) | class 1 only |

Both use a threshold of 0.5, which can be changed.

The output describes how a name is written. It is not a statement about anyone's nationality or
ethnicity.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The Python environment takes about 6 GB on Linux (CUDA build of PyTorch) and the model 1.2 GB.

```bash
git clone https://github.com/yojun313/NameClassfier.git
cd NameClassfier
./setup.sh
```

`setup.sh` does three things: installs the Python dependencies into `.venv/`, downloads the model
(1.2 GB) from the Hugging Face Hub into `models/`, and classifies five sample names so you can see
that it works. The model is public, so no token is needed.

A GPU is used when one is available. CPU is fine for interactive use and for a few thousand names.
On Linux the lock file installs the CUDA 12.6 build of PyTorch; on macOS and Windows it installs
the default build.

### Without this repository

The Hub repo is self-contained. It has the weights, the same `predict.py` and a `requirements.txt`:

```bash
git clone https://huggingface.co/yojun313/korean-name-pattern-qwen3-0.6b
cd korean-name-pattern-qwen3-0.6b
pip install -r requirements.txt
python predict.py "David Kim"
```

## Using the classifier

```bash
uv run python predict.py "Jihoon Park" "Grace Lee" "Thomas Ye"   # names as arguments
uv run python predict.py                                         # interactive prompt
uv run python predict.py --file names.txt                        # one name per line
uv run python predict.py --file names.txt --json                 # JSON lines
uv run python predict.py --policy exclude "David Kim"            # only class 1 counts as Korean
uv run python predict.py --threshold 0.3 "Mirna Kang"            # favor recall
```

| Option | Meaning |
|---|---|
| `--policy include\|exclude` | which binary rule fills the yes/no column (default `include`) |
| `--threshold` | cut-off for the binary rule (default 0.5) |
| `--model` | a local directory or a Hub repo id; defaults to `models/` if present, else the Hub |
| `--device cpu\|cuda` | override device selection |
| `--eval FILE` | score a labeled JSONL file instead of classifying names |

From Python:

```python
from predict import NameClassifier

clf = NameClassifier()
clf.classify(["Kim Minsoo", "David Kim"], policy="include")
# [{'name': 'Kim Minsoo', 'class': 1, 'label': 'Korean', 'p0': 0.0, 'p1': 1.0, 'p2': 0.0,
#   'score': 1.0, 'korean': True}, ...]

clf.probabilities(["Wei Zhang"])  # [[P(0), P(1), P(2)]]
```

Or with `transformers` alone:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "yojun313/korean-name-pattern-qwen3-0.6b"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(
    repo, dtype=torch.float32
).eval()

batch = tokenizer(
    ["Kim Minsoo", "David Kim"],
    add_special_tokens=False,
    padding=True,
    return_tensors="pt",
)
with torch.inference_mode():
    probs = torch.softmax(model(**batch).logits, dim=-1)  # columns: P(0), P(1), P(2)
```

Keep `add_special_tokens=False` and right padding. The classifier reads the last non-padding token,
and that is how it was trained.

## Results

All numbers are on the shared test set: 30,000 names, 10,000 per class, sharing no name and no
name group with the training data. The file is in the repository, so you can check them yourself
(several minutes on CPU, much faster on a GPU):

```bash
uv run python predict.py --eval testsets/shared-test-set/test.jsonl
```

| Metric | Value |
|---|---:|
| Accuracy | 0.9959 |
| Macro F1 | 0.9959 |
| F1, class 0 / 1 / 2 | 0.9964 / 0.9965 / 0.9950 |
| Include policy: precision / recall / F1 | 0.9993 / 0.9972 / 0.9982 |
| Exclude policy: precision / recall / F1 | 0.9943 / 0.9988 / 0.9966 |

| true \ predicted | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,986 | 12 | 2 |
| 1 | 10 | 9,988 | 2 |
| 2 | 49 | 47 | 9,904 |

These are the scores of the LoRA adapter as trained. The published model is that adapter merged
into the base model and stored in bf16; `predict.py --eval` on it prints the same table except for
one more class-2 name read as class 0 (123 errors instead of 122).

### Where it goes wrong

96 of the 122 errors are class 2. They are not spread evenly: of the 79 errors on synthetic
class-2 names, 68 come from four given names.

| Given name | Errors | Predicted as | Example |
|---|---:|---|---|
| Mirta | 24 | Korean | Mirta Kim |
| Mirna | 24 | Korean | Mirna Kang |
| Hope | 13 | non-Korean | Hope An |
| Yessenia | 7 | non-Korean | Yessenia Oh |

Mirta and Mirna look like the Korean given names Mira and Mina. None of the given names in the
synthetic class-2 part of the test set appear in class 2 of the training data, so this part of the
test measures how well the model handles a Western name it has not seen in that role.

By kind of name:

| Class | Kind | Names | Accuracy |
|---:|---|---:|---:|
| 0 | real people | 5,000 | 0.9978 |
| 0 | synthetic personas | 5,000 | 0.9994 |
| 1 | real people | 1,205 | 0.9950 |
| 1 | synthetic, romanized | 8,795 | 0.9993 |
| 2 | found in the sources | 224 | 0.9241 |
| 2 | synthetic combinations | 9,776 | 0.9919 |

The low figure for class-2 names found in the sources is partly a labeling problem. Of the 17
errors there, about 10 are Vietnamese, Cambodian or Indian names such as "Cuc Lim" and
"Kalpeshkumar Baik" that the rules labeled class 2; the model says class 0, which looks correct.

The full breakdown, including the internal test split (421,232 names, macro F1 0.9964), is in
[`results/qwen3_lora/evaluation/REPORT.md`](results/qwen3_lora/evaluation/REPORT.md). The misclassified names of each
evaluation are listed under `results/qwen3_lora/evaluation/<evaluation>/`.

## Data

The dataset has 4,788,667 names.

| Source | Type | Names | Label basis |
|---|---|---:|---|
| Wikidata | real people | 268,974 | nationality |
| Official athlete lists (World Aquatics, World Rowing) | real people | 105,597 | nationality field |
| NVIDIA synthetic personas, by country | synthetic | 2,406,132 | persona country |
| Synthetic Korean names, romanized | synthetic | 1,859,438 | Korean source name |
| Western given name + Korean surname | synthetic | 148,526 | combination rule |

| Split | Total | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|---:|
| train | 3,883,091 | 2,210,152 | 1,543,719 | 129,220 |
| validation | 484,344 | 276,787 | 191,939 | 15,618 |
| internal test | 421,232 | 266,844 | 146,856 | 7,532 |
| shared test set | 30,000 | 10,000 | 10,000 | 10,000 |

How it was put together:

- Real people are the core, but they are only 7.8% of the names. Real Korean names were scarce, so
  each synthetic Korean name was written in about twelve romanizations: surname spelling
  (Gang / Kang), given-name style (Gwanho / Gwan-ho / Gwan Ho), and name order.
- All spellings of one name are linked into a name group, and a group never crosses a split.
  Otherwise one spelling would be trained on and another tested.
- Labels come from the source (Korean or foreign) and from two dictionaries, Korean surnames and
  Western given names. No model labeled anything.
- The sources contained only 3,844 class-2 names, so 148,526 were synthesized by combining Western
  given names with Korean surnames.
- Class 2 is given-name-first only. A surname-first class 2 ("Lee Vicki") has the same shape as a
  foreign name whose first word happens to spell a Korean surname ("Kim Wilson", class 0), which
  gave identical-looking names different labels. 28,822 such names were removed.

The training data is about 4.6 GB and is not in the Git repository. The repository has the shared
test set, the labeling rules and dictionaries, and the documents that describe the rest:

| Document | Content |
|---|---|
| [`datasets/korean-name-patterns/README.md`](datasets/korean-name-patterns/README.md) | dataset card: sources, counts per class and rule, how class 2 was synthesized |
| [`datasets/korean-name-patterns/VALIDATION.md`](datasets/korean-name-patterns/VALIDATION.md) | label checks and what they found |
| [`datasets/label_policy/README.md`](datasets/label_policy/README.md) | labeling rules and dictionaries |
| [`testsets/shared-test-set/README.md`](testsets/shared-test-set/README.md) | how the shared test set was drawn and how to use it |

## Training and evaluation

Both commands need the dataset files under `datasets/korean-name-patterns/`.

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --standalone --nproc_per_node=2 src/qwen3_lora/train.py \
  --train-file datasets/korean-name-patterns/train.jsonl \
  --validation-file datasets/korean-name-patterns/validation.jsonl \
  --output-dir runs/my_run/model \
  --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --max-length 64 --batch-size 64 --eval-batch-size 64 --epochs 3 --learning-rate 0.0001 \
  --lora-rank 16 --precision bf16 --seed 42 --selection-metric macro_f1 --early-stopping-patience 2
```

| Setting | Value |
|---|---|
| Base model | Qwen3-0.6B-Base, frozen |
| Adapter | LoRA rank 16, alpha 32, dropout 0.05 on the q, k, v, o projections |
| Head | linear layer on the last token, 3 classes |
| Optimizer | AdamW, learning rate 1e-4, cosine schedule, 3% warmup |
| Batch | 64 per GPU on 2 GPUs, bf16 |
| Epochs | 3; the checkpoint with the best validation macro F1 is kept |

The released model took 4 h 09 min and about 5 GiB of memory per GPU. Validation macro F1 after
each epoch was 0.99474, 0.99576 and 0.99533, so the epoch-2 checkpoint is the one published. The
settings are also in [`configs/qwen3_lora/training.json`](configs/qwen3_lora/training.json).

```bash
uv run python src/qwen3_lora/evaluate.py \
  --model-dir runs/my_run/model/final \
  --test-file testsets/shared-test-set/test.jsonl \
  --output-dir runs/my_run/evaluation/shared-include \
  --policy include
```

`src/qwen3_lora/evaluate.py` runs on the adapter as saved by training. It refuses to run if the test file
shares a name or a name group with the training data, and it writes metrics and per-name
predictions. `predict.py --eval` is the lighter check on the published model.

## Web app

`web/` is a small site for the model: classify pasted names or a `.txt` / `.csv` file, switch the
policy and threshold, download the table, browse the test-set results and every misclassified
name, and call the same JSON API from scripts.

```bash
uv run --group web python web/app.py                      # http://localhost:8000
docker compose -f web/docker-compose.yml up -d --build    # on another server, nothing else needed
```

The Docker image holds only `predict.py` and `web/` with CPU PyTorch, and downloads the model from
the Hub on first start. Settings, GPU use, systemd and an nginx example are in
[`web/README.md`](web/README.md).

## Publishing the model

```bash
hf auth login                                   # or: export HF_TOKEN=...
uv run python tools/qwen3_lora/hf_release.py upload        # add --private for a private first push
```

The script merges the adapter into the base model, writes the model card, copies `predict.py`,
compares the merged model with the adapter on 2,000 test names, and uploads the folder
`hf_export/`. `export` instead of `upload` builds and checks the folder without pushing. To publish
under another account, pass `--repo <user>/<name>` and change `HUB_REPO` in `predict.py`.

## Character n-gram language model

By Mose Kim. Code in [`src/charlm/`](src/charlm/), scripts in [`tools/charlm/`](tools/charlm/), results in
[`results/charlm/`](results/charlm/). It solves the same task with no neural network
and no pretraining, as a check on how much of the problem a fine-tuned language model is really
needed for.

For each class there is a character 7-gram language model (interpolated Kneser-Ney), and the name
is scored under all three. That alone is pulled toward the longer Western part of a name like
"Isaac Jang", so every word is also scored separately, Korean-word model against foreign-word
model: `isaac` gets -20.1 and `jang` +6.3. A multinomial logistic regression fitted on the
validation split turns the two whole-name ratios and seven per-word features into three
probabilities.

| | Macro F1 | F1 class 2 |
|---|---:|---:|
| Whole-name language models only | 0.9774 | 0.9668 |
| + per-word scores (final) | 0.9896 | 0.9857 |

On the shared test set the final model makes 312 errors (confusion matrix rows 0 / 1 / 2:
9,965 17 18 / 12 9,979 9 / 212 44 9,744). Under the include policy recall is 0.9891, under the
exclude policy precision is 0.9940. On the binary benchmark of 30,550 real people it reaches
F1 0.9683. Fitting on 3.9 million names takes about 16 seconds on a CPU and scoring 10,000 names
about 0.3 seconds.

```bash
uv run --group charlm python tests/charlm/test_ngram_lm.py             # no data needed
uv run --group charlm python tools/charlm/run_experiment.py final    # needs the dataset
uv run --group charlm python tools/charlm/predict.py --words "Isaac Jang"
```

The trained model (about 400 MB) is not in Git yet and will be published separately; until then
`predict.py` needs a local run of `final`. Details, the selection of settings and per-name
predictions are in [`src/charlm/README.md`](src/charlm/README.md) and
[`results/charlm/`](results/charlm/).

## Linear SVM

By Minsu Kim. Code in [`src/svm/`](src/svm/), scripts in [`tools/svm/`](tools/svm/), results in
[`results/svm/`](results/svm/). A linear SVM on sparse features, built up from a plain character
TF-IDF baseline by adding features where the baseline kept failing.

The feature vector has three parts. The first is the character TF-IDF of the whole name. The
second depends on surname position: if the first or last word is a known Korean surname, the
remaining words get their own TF-IDF block, so "Kim Wilson" and "Wilson Kim" no longer look alike.
The third is six style-profile scores from three small character models counted on train (Korean
words, words from Chinese-sphere sources, Western given names of class-2 names). They say how
Korean, Chinese-sphere or Western the words next to the surname look. Training rows are scored
with 3-fold cross-fitting so that no row is scored by a model that counted it.

| Added to the surname-role model | Test macro F1 | Errors |
|---|---:|---:|
| nothing | 0.9909 | 273 |
| style-profile scores (final) | 0.9955 | 135 |

On the shared test set the final model makes 135 errors (confusion matrix rows 0 / 1 / 2:
9,984 11 5 / 14 9,985 1 / 12 92 9,896). Most are class-2 names read as Korean, so under the
exclude policy precision is the lowest of the three methods (0.9898). Under the include policy
recall is 0.9987. The scores were designed after studying earlier versions' errors on the shared
test set, so for this model it is not a blind test.

```bash
uv run --group svm python tests/svm/test_features.py           # no data needed
uv run --group svm python tools/svm/train.py                   # needs the dataset; CPU
uv run --group svm python tools/svm/predict.py "Isaac Jang"
```

The trained model is not in Git. Details, the variant comparison and the caveats are in
[`src/svm/README.md`](src/svm/README.md); the full report is
[`docs/svm_report_ko.pdf`](docs/svm_report_ko.pdf) (in Korean).

## Repository layout

Code, tools and results are grouped by method under shared top-level folders.

```
predict.py                 command-line classifier for the Qwen3 + LoRA model, also importable
setup.sh                   install, download the model, smoke test
src/
  qwen3_lora/              train.py, evaluate.py and helpers
  charlm/                  character n-gram language model package (Mose Kim)
  svm/                     linear SVM features and model loading (Minsu Kim)
tools/
  data/                    labeling rules, class-2 synthesis, shared test set construction
  qwen3_lora/              model export and upload, error-list export
  charlm/                  run_experiment.py (tune, words, final) and predict.py
  svm/                     train.py, evaluate.py and predict.py
  build_slides.py          generates the presentation
tests/
  charlm/                  checks of the n-gram language model
  svm/                     checks of the SVM features
configs/
  qwen3_lora/              training settings of the released model
results/
  qwen3_lora/              settings, metrics, error lists and evaluation report
  charlm/                  metrics, validation tables and per-name predictions
  svm/                     metrics and settings of the final SVM
datasets/                  labeling rules, dataset card and manifests (data files are not in Git)
testsets/                  shared test set
web/                       web app: FastAPI server, static page, Dockerfile, deployment examples
presentations/             slides (pptx, pdf) and speaker scripts
docs/                      paper, character n-gram LM and SVM reports (in Korean)
```

## Comparison with other methods

The team trained two models without pretraining on the same data and evaluated them on the same
test set:

| Method | Macro F1 | Errors | Training |
|---|---:|---:|---|
| Qwen3-0.6B + LoRA (Yojun Moon) | 0.9959 | 122 | 2 GPUs, 4 h 09 min |
| Linear SVM with style-profile scores (Minsu Kim) | 0.9955 | 135 | CPU, about 10 min |
| Character n-gram language model (Mose Kim) | 0.9896 | 312 | CPU, 16 s |

The gap between the first two is 13 names out of 30,000. All three make most of their errors in
class 2, but on different names. The paper and the slides go through the comparison.

## Limitations

- 79% of the test set is synthetic, and its labels follow the same rules as the training data.
  The scores above say how well the model learned those rules, not how it will do on names from
  elsewhere.
- The test set is balanced 1:1:1. DBLP is mostly non-Korean names, so precision will be lower there.
- Only 11 real people are in class 2 of the test set. How well real overseas-Korean names are
  handled is unknown.
- Class 2 covers the "given name + surname" order only. "Lee Vicki" is outside the training data.
- Short surnames shared across cultures (Lim, Chung, Song) sit near the labeling threshold, and the
  Western given-name dictionary contains some names from other cultures.
- It has not been evaluated on real DBLP names or against the API it is meant to replace.
- A name cannot establish who someone is. Use the output to shortlist candidates for review, not to
  make decisions about individuals.

## Acknowledgements

Course project for CSED490E, Introduction to Natural Language Processing, at POSTECH, by Mose Kim,
Yojun Moon and Minsu Kim. Yojun Moon built the dataset, the shared test set and the Qwen3 + LoRA
model; Mose Kim built the character n-gram language model; Minsu Kim built the linear SVM. The base model is
[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0).
