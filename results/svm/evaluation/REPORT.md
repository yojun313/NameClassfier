# Evaluation report: linear SVM

Written by `tools/evaluation_report.py` from the files in this folder. Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname. Binary decisions: include counts classes 1 and 2 as Korean, exclude counts class 1 only; the threshold is 0.5.

The SVM gives margins, not probabilities. Its binary decisions come from the predicted class, and the metrics that need probabilities are not reported.

## Binary results

| Evaluation | Rows | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared-test-include` | 30,000 | 0.9986 | 0.9986 | 0.9986 | 19,971 | 29 | 29 | 9,971 |
| `shared-test-exclude` | 30,000 | 0.9819 | 0.9993 | 0.9905 | 9,993 | 184 | 7 | 19,816 |
| `internal-test-include` | 462,902 | 0.9976 | 0.9994 | 0.9985 | 195,943 | 475 | 115 | 266,369 |
| `internal-test-exclude` | 462,902 | 0.9974 | 0.9994 | 0.9984 | 187,194 | 495 | 119 | 275,094 |

## Three-class results

| Test set | Rows | Accuracy | Macro F1 | F1 class 0 | F1 class 1 | F1 class 2 |
|---|---:|---:|---:|---:|---:|---:|
| Shared test set | 30,000 | 0.9927 | 0.9927 | 0.9971 | 0.9905 | 0.9904 |
| Internal test split | 462,902 | 0.9983 | 0.9923 | 0.9989 | 0.9984 | 0.9797 |

| Test set | Class | Rows | Precision | Recall |
|---|---:|---:|---:|---:|
| Shared test set | 0 | 10,000 | 0.9971 | 0.9971 |
| Shared test set | 1 | 10,000 | 0.9819 | 0.9993 |
| Shared test set | 2 | 10,000 | 0.9993 | 0.9816 |
| Internal test split | 0 | 266,844 | 0.9996 | 0.9982 |
| Internal test split | 1 | 187,313 | 0.9974 | 0.9994 |
| Internal test split | 2 | 8,745 | 0.9806 | 0.9788 |

Confusion matrix, shared test set (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 9,971 | 24 | 5 |
| True 1 | 5 | 9,993 | 2 |
| True 2 | 24 | 160 | 9,816 |

Confusion matrix, internal test split (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 266,369 | 331 | 144 |
| True 1 | 94 | 187,194 | 25 |
| True 2 | 21 | 164 | 8,560 |

## Shared test set by kind of name

| Class | Kind | Rows | Accuracy | Errors |
|---:|---|---:|---:|---:|
| 0 | Synthetic source | 5,000 | 0.9982 | 9 |
| 0 | Real people | 5,000 | 0.9960 | 20 |
| 1 | Synthetic source | 8,795 | 0.9992 | 7 |
| 1 | Real people | 1,205 | 1.0000 | 0 |
| 2 | Found in the sources | 224 | 0.9643 | 8 |
| 2 | Synthetic combination | 9,776 | 0.9820 | 176 |

Synthetic class-2 names by form:

| Form | Rows | Accuracy | Errors |
|---|---:|---:|---:|
| Given name + surname (Johnny Song) | 4,903 | 0.9729 | 133 |
| Given name + uppercase surname (David KIM) | 361 | 0.9751 | 9 |
| Given name + Korean given name + surname (Marc Sunbok Lee) | 2,397 | 0.9946 | 13 |
| Given name + initial + surname (Calvin M. Jang) | 1,354 | 0.9874 | 17 |
| Korean given name + given name + surname (Minsoo Daniel Kim) | 761 | 0.9947 | 4 |

## Class-2 errors by Western given name (shared test set)

The synthetic class-2 rows use 175 Western given names that are in no training row of class 2. 176 of these rows are wrong, on 12 of the names; the 8 names below account for 172.

| Given name | Rows | Read as 0 | Read as 1 | Examples |
|---|---:|---:|---:|---|
| `autumn` | 58 | 1 | 47 | Autumn C. Yoo, Autumn D. Cheon, Autumn GANG |
| `pilar` | 37 | 1 | 32 | Pilar Pak, Pilar Na, Pilar Park |
| `dillon` | 42 | 0 | 33 | Dillon No, Dillon Kwak, Dillon Moon |
| `reina` | 42 | 0 | 28 | Reina S. Suh, Reina JANG, Reina Ahn |
| `keri` | 43 | 0 | 14 | Keri Jung, Keri IM, Keri Sol Bang |
| `jalen` | 55 | 11 | 0 | Jalen Lim, Jalen Lee, Jalen Chun |
| `ileana` | 55 | 0 | 3 | Ileana Geum, Ileana Eo, Ileana Bak |
| `chelsea` | 68 | 0 | 2 | Chelsea Gwon, Chelsea Gang |

## Internal test split

| Class | Labeling rule | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | `F0_foreign_source` | 266,285 | 0.9984 |
| 0 | `F1_foreign_source_overlapping_surname_western_given` | 307 | 0.9837 |
| 0 | `F3_foreign_source_western_plus_other_given` | 252 | 0.8651 |
| 1 | `A1_synthetic_korean_spelling` | 40,457 | 0.9988 |
| 1 | `K1_korean_source` | 146,856 | 0.9995 |
| 2 | `A2_synthetic_western_given_korean_surname` | 8,524 | 0.9798 |
| 2 | `F2_foreign_source_korean_surname_western_given` | 206 | 0.9369 |
| 2 | `K2_korean_source_western_given` | 15 | 1.0000 |

| Class | Rows from | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | real people | 30,905 | 0.9953 |
| 0 | synthetic | 235,939 | 0.9986 |
| 1 | real people | 1,117 | 0.9937 |
| 1 | synthetic | 186,196 | 0.9994 |
| 2 | real people | 17 | 0.9412 |
| 2 | synthetic | 8,728 | 0.9789 |

Rows added for Korean spelling coverage (`tools/data/add_korean_coverage.py`):

| Style | Rows | Accuracy |
|---|---:|---:|
| `initials` | 6,056 | 1.0000 |
| `rare_surname` | 6,319 | 0.9987 |
| `respelled` | 28,082 | 0.9986 |
| `western_given` | 1,213 | 0.9604 |

## All PCSS author names

The model was run over the 4,112,253 author names in PCSS (`tools/pcss_run.py`). 616,508 of them have a score from the external LLM API that PCSS uses now (Korean when the score is 0.5 or more). Those scores are not ground truth, so agreement is not accuracy, and the disagreements were not reviewed by a person.

| Predicted class | Names | Share |
|---|---:|---:|
| 0 | 3,964,854 | 96.42% |
| 1 | 135,380 | 3.29% |
| 2 | 12,019 | 0.29% |

| Policy | Same decision as the API | Both Korean | API only | Model only | Neither |
|---|---:|---:|---:|---:|---:|
| include | 99.12% | 26,169 | 966 | 4,468 | 584,905 |
| exclude | 99.00% | 24,385 | 2,750 | 3,438 | 585,935 |

| API score | Names | Called Korean (include) |
|---|---:|---:|
| 0 | 574,465 | 1,723 |
| 0.05-0.45 | 14,908 | 2,745 |
| 0.5-0.65 | 1,822 | 1,103 |
| 0.85-0.98 | 7,836 | 7,603 |
| 1 | 17,477 | 17,463 |

Speed: 270 s for the whole list, 15,213 names per second on CPU (x86_64), 32 cores.

## Reading these numbers

- Both test sets come from the same sources, the same synthesis and the same labeling rules as the training data. Where a rule is wrong, the score does not show it.
- Most rows are synthetic, and class 2 has only a handful of real people. Scores on real overseas-Korean names are not measured here.
- The shared test set is balanced 1:1:1. Where non-Korean names dominate, precision is lower.
- Surname-first names with a Western given name (`Lee Vicki`) are outside the data.

## Files

Each `<test>-<policy>/` folder holds `metrics.json`, the error lists (`errors.jsonl`, `false_negatives.jsonl`, `false_positives.jsonl`, `ERRORS.md`, `errors_summary.json`) and, locally only, `predictions.jsonl` and `truth.jsonl`.
