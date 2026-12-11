# Linear SVM with style-profile scores

Work by Minsu Kim. The same three-class task as the rest of the repository, solved with a linear
SVM on sparse character features. No neural network and no pretraining, and it trains on a CPU.

| Class | Meaning | Examples |
|---|---|---|
| 0 | non-Korean | Wei Zhang, Susan Gilbert, Kim Wilson |
| 1 | Korean | Jihoon Kim, Kim Minsoo, S. W. Park |
| 2 | Western given name + Korean surname (surname last) | Isaac Jang, Daniel Minsoo Kim |

The output describes how a name is written. It does not verify anyone's nationality or ethnicity.

## Results

Shared test set, 30,000 names (10,000 per class):

| Macro F1 | Accuracy | F1 class 0 | F1 class 1 | F1 class 2 | Errors |
|---:|---:|---:|---:|---:|---:|
| 0.9927 | 0.9927 | 0.9971 | 0.9905 | 0.9904 | 220 |

| true \ predicted | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 9,971 | 24 | 5 |
| 1 | 5 | 9,993 | 2 |
| 2 | 24 | 160 | 9,816 |

- Include policy (classes 1 and 2 positive): precision 0.9986, recall 0.9986, F1 0.9986.
- Exclude policy (class 1 positive): precision 0.9819, recall 0.9993, F1 0.9905. Most false
  positives are class-2 names read as Korean (160).
- An SVM gives margins, not probabilities, so the binary numbers come from the predicted class.
- Validation macro F1: 0.9933 (534,030 names). Internal test split (462,902 names): 0.9923.
- Binary benchmark of 30,550 real people, class 1 as positive: precision 0.9410, recall 0.9957,
  F1 0.9676.
- All 4,112,253 PCSS author names: same include-policy decision as the scores PCSS uses now on
  99.12% of the 616,508 names that have one; 15,213 names per second on one CPU process.

The trained model is on the Hub:
[`yojun313/korean-name-pattern-classification`](https://huggingface.co/yojun313/korean-name-pattern-classification/tree/main/svm) (folder `svm/`).
The evaluation report, in the same layout as the other two methods, is
[`results/svm/evaluation/REPORT.md`](../../results/svm/evaluation/REPORT.md); the training record
is in `results/svm/training_validation.json` and `training_prepare.json`.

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


## Running it

The dependencies are a separate group in the top-level `pyproject.toml`. From the repository root:

```bash
uv run --group svm python tests/svm/test_features.py           # no data needed
```

With the dataset under `datasets/korean-name-patterns/`:

```bash
uv run --group svm python tools/svm/train.py                   # writes runs/svm/model/model.joblib
uv run --group svm python tools/svm/evaluate.py                # writes runs/svm/evaluation/
uv run --group svm python tools/svm/predict.py "Isaac Jang" "Kim Minsoo"
```

`train.py` streams the 4.3 million training names and writes a training matrix of about 3.5 GB
to disk, which it deletes after fitting (`--keep-cache` keeps it). On a Linux server the whole run
takes about 10 minutes, of which the SVM fit is about 2.5.

It pins the BLAS/OpenMP thread count to 2, as in the original run, because liblinear's weights
change slightly with the thread count. On a 1-in-50 sample of the training data this code gives
exactly the same weights as Minsu Kim's original experiment scripts.

The trained model is not in Git; `tools/svm/predict.py` reads the released one from
`results/svm/model/model.joblib`, and `--model` also reads model files written by the original
experiment code.

## Caveats

- The style-profile scores were designed after looking at the errors of earlier SVM versions on
  the shared test set. The variant was chosen on validation and leakage inside training is blocked
  by cross-fitting, but the shared test set is not a blind test for this model.
- The C model is built from the source country of training rows, which is more supervision than
  the other two methods in this repository use (they see only the name and the three-class label).
- Only 11 real people are in class 2 of the shared test set; the model gets all 11 and makes no
  false class-2 call on real names.
