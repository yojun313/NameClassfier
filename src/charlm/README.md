# Character n-gram language model

Work by Mose Kim. The same three-class task as the rest of the repository, solved without a
neural network: one character language model per class, a per-word score, and a small logistic
regression on top. It trains on a CPU in about 16 seconds.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Jihoon Kim, Kim Minsoo |
| 2 | Western given name + Korean surname (surname last) | Isaac Jang, Daniel Minsoo Kim |

The output describes how a name is written. It does not verify anyone's nationality or ethnicity.

## Results

Shared test set, 30,000 names:

| Model | Macro F1 | F1 class 0 | F1 class 1 | F1 class 2 |
|---|---:|---:|---:|---:|
| Whole-name language models only | 0.9774 | 0.9759 | 0.9894 | 0.9668 |
| + per-word scores (final) | 0.9896 | 0.9872 | 0.9959 | 0.9857 |

| true \ predicted | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,965 | 17 | 18 |
| 1 | 12 | 9,979 | 9 |
| 2 | 212 | 44 | 9,744 |

- Include policy (classes 1 and 2 positive): precision 0.9982, recall 0.9891, F1 0.9936.
- Exclude policy (class 1 positive): precision 0.9940, recall 0.9979, F1 0.9960.
- Internal test split (421,232 names): macro F1 0.9854.
- Binary benchmark of 30,550 real people from Wikidata, with class 1 as positive: precision 0.9520,
  recall 0.9851, F1 0.9683. Most of the 140 false positives are Chinese-sphere names.
- CPU only. Fitting the language models on 3.9 million names takes about 16 seconds, and scoring
  10,000 names about 0.3 seconds.

The method, the selection of settings and the error analysis are written up in
[`docs/charlm_report_ko.pdf`](../../docs/charlm_report_ko.pdf) (in Korean).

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
       |      isaac -20.1, jang +6.3 -> max, min, mean, first, last, number of Korean-like words,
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
Isaac Jang      P(0)=0.043  P(1)=0.000  P(2)=0.957  ->  2 Western given + Korean surname   words: isaac(-20.1) jang(+6.3)
Vladimir Park   P(0)=0.790  P(1)=0.000  P(2)=0.210  ->  0 non-Korean   words: vladimir(-40.2) park(+6.4)
```

`predict.py` needs `results/qwen3_lora/model.pkl`, which `final` writes. The trained model is about 400 MB
and is not in Git; it will be published separately. Without `uv`, `pip install -r requirements.txt`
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
scripts/
  run_experiment.py  tune -> words -> final
  predict.py         classify names with a trained model
tests/
  test_ngram_lm.py   checks the numpy LM against a dictionary-based reference implementation
  reference_dict_lm.py
results/             metrics, validation comparison tables and per-name predictions of the final run
docs/                final report (PDF, Korean)
```

| File in `results/qwen3_lora/` | Content |
|---|---|
| `final_metrics.json` | metrics, confusion matrices and breakdowns for the internal test split, the shared test set and the binary benchmark |
| `selected_config.json` | the settings chosen on validation (`n=7`, `words_n=7`, mixture, no dedup) |
| `val_tuning.csv`, `val_tuning_words.csv` | validation comparison tables of stages 1 and 2 |
| `common_predictions.csv` | per-name predictions and probabilities on the shared test set |
| `benchmark_predictions.csv` | predictions on the binary benchmark |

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
