# Linear SVM with style-profile scores

Work by Minsu Kim. The same three-class task as the rest of the repository, solved with a linear
SVM on sparse character features. No neural network and no pretraining, and it trains on a CPU.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Jihoon Kim, Kim Minsoo |
| 2 | Western given name + Korean surname (surname last) | Isaac Jang, Daniel Minsoo Kim |

The output describes how a name is written. It does not verify anyone's nationality or ethnicity.

## Results

Shared test set, 30,000 names (10,000 per class):

| Macro F1 | Accuracy | F1 class 0 | F1 class 1 | F1 class 2 | Errors |
|---:|---:|---:|---:|---:|---:|
| 0.9955 | 0.9955 | 0.9979 | 0.9941 | 0.9945 | 135 |

| true \ predicted | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,984 | 11 | 5 |
| 1 | 14 | 9,985 | 1 |
| 2 | 12 | 92 | 9,896 |

- Include policy (classes 1 and 2 positive): precision 0.9992, recall 0.9987, F1 0.9990.
- Exclude policy (class 1 positive): precision 0.9898, recall 0.9985, F1 0.9941. Most false
  positives are class-2 names read as Korean (92).
- An SVM gives margins, not probabilities, so the binary numbers come from the predicted class.
- Validation macro F1: 0.9953 (484,344 names).

Numbers and settings are in [`results/svm/final_metrics.json`](../../results/svm/final_metrics.json).
The full write-up, with the comparison of variants and the error analysis, is
[`docs/svm_report_ko.pdf`](../../docs/svm_report_ko.pdf) (in Korean).

## How it works

```
"Isaac Jang" -- normalize --> "isaac jang"
       |
       |-- 1. Whole name: character TF-IDF (char_wb 1-4 grams, 100,000 terms)
       |
       |-- 2. Surname roles: is the first or the last word a known Korean surname?
       |      "jang" is, so the rest ("isaac") gets its own TF-IDF block; the same for a surname
       |      in first position. Plus first/last-word prefixes and suffixes and four role flags.
       |
       |-- 3. Style-profile scores: three character 4-gram models counted from train
       |        K  words of Korean names         C  words of Chinese-sphere sources
       |        W  given names of class-2 names
       |      six numbers: K - C with the first or last word removed, and, when the last word
       |      is a surname, how Western / Korean / Chinese-sphere the other words look
       |
       '-- 4. LinearSVC (C = 1, balanced class weights), one-vs-rest, largest margin wins
```

Steps 1 and 2 give 332,772 features, step 3 adds 6. The surname list comes from the class-2
synthesis records in train, and the C model uses the source country (CN, HK, TW, MO) of training
rows. At prediction time the input is the name string alone.

The scores in step 3 are computed from label statistics, so scoring the training rows with a
model counted on the same rows would leak. Training rows are scored with 3-fold cross-fitting:
rows of the same name group, and rows sharing a Western given name, are linked and kept in one
fold, and each row is scored by the models counted on the other two folds. Validation, test and
new names use the models counted on all of train.

### What the scores added

Shared test set, same data and SVM settings; the variant was chosen by validation macro F1 before
the test set was scored:

| Added to the role model | Validation macro F1 | Test macro F1 | Errors |
|---|---:|---:|---:|
| nothing | 0.99286 | 0.99088 | 273 |
| K - C scores (2) | 0.99401 | 0.99463 | 161 |
| mixed-name scores (4) | 0.99435 | 0.99513 | 146 |
| both (6, final) | 0.99528 | 0.99550 | 135 |

Most of the gain is on synthetic class-2 names (228 errors down to 95). Errors on real people
went from 26 to 21, and on names from Chinese-sphere sources from 14 to 10.

## Running it

The dependencies are a separate group in the top-level `pyproject.toml`. From the repository root:

```bash
uv run --group svm python tests/svm/test_features.py           # no data needed
```

With the dataset under `datasets/korean-name-patterns/`:

```bash
uv run --group svm python tools/svm/train.py                   # writes runs/svm/model.joblib
uv run --group svm python tools/svm/evaluate.py                # shared test, internal test, benchmark
uv run --group svm python tools/svm/predict.py "Isaac Jang" "Kim Minsoo"
```

`train.py` streams the 3.9 million training names and writes a training matrix of about 3.5 GB
to disk, which it deletes after fitting (`--keep-cache` keeps it). On a Linux server the whole run
takes about 10 minutes, of which the SVM fit is about 2.5.

It pins the BLAS/OpenMP thread count to 2, as in the original run, because liblinear's weights
change slightly with the thread count. On a 1-in-50 sample of train this code gives exactly the
same weights as Minsu Kim's original experiment scripts. A full retrain on Linux gave validation
macro F1 0.99526 (original 0.99528) and 136 errors on the shared test set (original 135): one
class-0 name went to class 1, the rest of the confusion matrix is the same. The original was
trained on Windows, and that small difference is expected across platforms.

The trained model is not in Git. `tools/svm/predict.py --model` also reads model files written by
the original experiment code.

## Caveats

- The style-profile scores were designed after looking at the errors of earlier SVM versions on
  the shared test set. The variant was chosen on validation and leakage inside training is blocked
  by cross-fitting, but the shared test set is not a blind test for this model.
- The C model is built from the source country of training rows, which is more supervision than
  the other two methods in this repository use (they see only the name and the three-class label).
- Only 11 real people are in class 2 of the shared test set; the model gets all 11 and makes one
  false class-2 call on real names.
