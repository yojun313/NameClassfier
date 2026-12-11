# Character n-gram language model

Work by Mose Kim. The same three-class task as the rest of the repository, solved without a
neural network: one character language model per class, a per-word score, and a small logistic
regression on top. It trains on a CPU in a few minutes.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Jihoon Kim, Kim Minsoo, S. W. Park |
| 2 | Western given name + Korean surname (surname last) | Isaac Jang, Daniel Minsoo Kim |

The output describes how a name is written. It does not verify anyone's nationality or ethnicity.

## Results

Shared test set, 30,000 names:

| Model | Macro F1 | F1 class 0 | F1 class 1 | F1 class 2 |
|---|---:|---:|---:|---:|
| Whole-name language models only | 0.9736 | 0.9740 | 0.9854 | 0.9614 |
| + per-word scores (final) | 0.9892 | 0.9878 | 0.9942 | 0.9856 |

| true \ predicted | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,951 | 32 | 17 |
| 1 | 7 | 9,988 | 5 |
| 2 | 189 | 73 | 9,738 |

- Include policy (classes 1 and 2 positive): precision 0.9975, recall 0.9902, F1 0.9939.
- Exclude policy (class 1 positive): precision 0.9898, recall 0.9987, F1 0.9942.
- Internal test split (462,902 names): macro F1 0.9866.
- Binary benchmark of 30,550 real people from Wikidata, with class 1 as positive: precision 0.9327,
  recall 0.9933, F1 0.9620 (202 false positives, 19 misses).
- All 4,112,253 PCSS author names: same include-policy decision as the scores PCSS uses now on
  98.75% of the 616,508 names that have one; 3,387 names per second on one CPU process.
- CPU only. Fitting on 4.3 million names takes under 3 minutes.

The trained model is on the Hub:
[`yojun313/korean-name-pattern-classification`](https://huggingface.co/yojun313/korean-name-pattern-classification/tree/main/charlm) (folder `charlm/`).
The evaluation report, in the same layout as the other two methods, is
[`results/charlm/evaluation/REPORT.md`](../../results/charlm/evaluation/REPORT.md).

## How it works

```
"Isaac Jang" -- normalize --> "isaac jang"
       |
       |-- 1. Whole-name LMs: one character 7-gram LM (Kneser-Ney) per class
       |      log P(name | class 0, 1, 2) -> two log-likelihood ratios
       |      (class 0 is a mixture of Chinese-sphere, Japanese and other sub-models)
       |
       |-- 2. Per-word scores: a Korean-word LM against a foreign-word LM
       |      for each word, log P(word | Korean) - log P(word | foreign)
       |      isaac -21.6, jang +6.2 -> max, min, mean, first, last, number of Korean-like words,
       |      number of words (7 features)
       |
       '-- 3. Calibration: multinomial logistic regression on the 9 features, fitted on validation
              -> P(0)=0.04  P(1)=0.00  P(2)=0.96
```

Step 2 is what makes class 2 work. Scored as one string, a name is pulled toward its longer
Western part. Scored word by word, the shape "one foreign word, one Korean word" is visible
directly.

## Running it

The dependencies are a separate group in the top-level `pyproject.toml`. From the repository root:

```bash
uv run --group charlm python tests/charlm/test_ngram_lm.py    # no data needed
```

With the dataset under `datasets/korean-name-patterns/`:

```bash
uv run --group charlm python tools/charlm/run_experiment.py tune    # stage 1: n, class-0 mixture, dedup
uv run --group charlm python tools/charlm/run_experiment.py words   # stage 2: per-word scores and their n
uv run --group charlm python tools/charlm/run_experiment.py final   # fit, calibrate, evaluate once
uv run --group charlm python tools/charlm/predict.py --words "Isaac Jang" "Vladimir Park"
```

```
Isaac Jang      P(0)=0.042  P(1)=0.000  P(2)=0.958  ->  2 Western given + Korean surname   words: isaac(-21.6) jang(+6.2)
Vladimir Park   P(0)=0.670  P(1)=0.000  P(2)=0.330  ->  0 non-Korean   words: vladimir(-42.4) park(+6.4)
```

`final` writes to `runs/charlm/`: the model to `model/model.pkl` (which `predict.py` reads) and one
folder per test set and policy to `evaluation/`, in the same format as the Qwen evaluation. The trained model is about 400 MB
and is not in Git; the released one is on the Hub and `predict.py` reads it from
`results/charlm/model/model.pkl`. Without `uv`, `pip install -r requirements.txt`
inside this folder works as well. Other data locations can be given with `--data`, `--common` and
`--benchmark`.

## How settings were chosen

- Every choice used the validation split only. Validation is cut in two by name group; the
  calibration is fitted on one half and scored on the other, then the halves swap. The criterion
  is macro F1; within 0.0005, the lower log loss wins, then the smaller n.
- The internal test split, the shared test set and the binary benchmark were scored once, after
  the settings were fixed.
- Character n-gram orders 4 to 8 were compared. Orders 6 and 7 were within 0.0005, and 7 had the
  lower log loss. The class-0 mixture beat a single class-0 model at every order.
- Replacing the logistic regression with gradient boosting lowered validation macro F1, and
  splitting the word model into four cultures gained only 0.0007, so neither was adopted.

## Files

```
charlm/
  ngram_lm.py        interpolated Kneser-Ney character LM in numpy (each n-gram packed into one int64)
  classifier.py      WholeNameLMs, PerWordScores, NamePatternClassifier
  normalize.py       name normalization (strip accents, lowercase, Ji-hoon -> jihoon)
```

Elsewhere in the repository: `tools/charlm/` (`run_experiment.py`: tune -> words -> final;
`predict.py`; `hf_release.py`), `tests/charlm/` (checks the numpy LM against a dictionary-based
reference implementation).

| File in `results/charlm/` | Content |
|---|---|
| `evaluation/REPORT.md` | evaluation report |
| `evaluation/<test>-<policy>/` | `metrics.json` and error lists of one evaluation |
| `evaluation/summary.json` | breakdowns, the whole-name-only ablation and the binary benchmark |
| `selected_config.json` | the settings chosen on validation (`n=7`, `words_n=7`, mixture, no dedup) |
| `val_tuning.csv`, `val_tuning_words.csv` | validation comparison tables of stages 1 and 2 |

## Limitations

- 79% of the shared test set is synthetic and labeled by the same rules as the training data. Only
  11 real people are in class 2.
- The shared test set is balanced 1:1:1, so precision will be lower where non-Korean names dominate.
- Surname-first overseas-Korean spellings ("Lee Vicki") are outside the data.
- The weakest case is a two-word "Western given name + Korean surname": Vladimir Park is read as
  class 0, Ron Son as class 1.

## References

- Kneser and Ney (1995). Improved Backing-off for M-gram Language Modeling. ICASSP.
- Chen and Goodman (1999). An Empirical Study of Smoothing Techniques for Language Modeling.
  Computer Speech & Language.
