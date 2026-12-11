# Evaluation report: Qwen3-0.6B-Base + LoRA

Written by `tools/evaluation_report.py` from the files in this folder. Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname. Binary decisions: include counts classes 1 and 2 as Korean, exclude counts class 1 only; the threshold is 0.5.

## Binary results

| Evaluation | Rows | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared-test-include` | 30,000 | 0.9992 | 0.9950 | 0.9971 | 19,901 | 16 | 99 | 9,984 |
| `shared-test-exclude` | 30,000 | 0.9935 | 0.9993 | 0.9964 | 9,993 | 65 | 7 | 19,935 |
| `internal-test-include` | 462,902 | 0.9987 | 0.9988 | 0.9988 | 195,827 | 247 | 231 | 266,597 |
| `internal-test-exclude` | 462,902 | 0.9986 | 0.9992 | 0.9989 | 187,161 | 263 | 152 | 275,326 |

## Three-class results

| Test set | Rows | Accuracy | Macro F1 | F1 class 0 | F1 class 1 | F1 class 2 |
|---|---:|---:|---:|---:|---:|---:|
| Shared test set | 30,000 | 0.9944 | 0.9944 | 0.9942 | 0.9964 | 0.9925 |
| Internal test split | 462,902 | 0.9988 | 0.9957 | 0.9991 | 0.9989 | 0.9891 |

| Test set | Class | Rows | Precision | Recall |
|---|---:|---:|---:|---:|
| Shared test set | 0 | 10,000 | 0.9900 | 0.9984 |
| Shared test set | 1 | 10,000 | 0.9934 | 0.9993 |
| Shared test set | 2 | 10,000 | 0.9998 | 0.9854 |
| Internal test split | 0 | 266,844 | 0.9991 | 0.9991 |
| Internal test split | 1 | 187,313 | 0.9986 | 0.9992 |
| Internal test split | 2 | 8,745 | 0.9947 | 0.9836 |

Confusion matrix, shared test set (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 9,984 | 15 | 1 |
| True 1 | 6 | 9,993 | 1 |
| True 2 | 95 | 51 | 9,854 |

Confusion matrix, internal test split (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 266,597 | 205 | 42 |
| True 1 | 148 | 187,161 | 4 |
| True 2 | 84 | 59 | 8,602 |

## Shared test set by kind of name

| Class | Kind | Rows | Accuracy | Errors |
|---:|---|---:|---:|---:|
| 0 | Synthetic source | 5,000 | 0.9990 | 5 |
| 0 | Real people | 5,000 | 0.9978 | 11 |
| 1 | Synthetic source | 8,795 | 0.9993 | 6 |
| 1 | Real people | 1,205 | 0.9992 | 1 |
| 2 | Found in the sources | 224 | 0.9196 | 18 |
| 2 | Synthetic combination | 9,776 | 0.9869 | 128 |

Synthetic class-2 names by form:

| Form | Rows | Accuracy | Errors |
|---|---:|---:|---:|
| Given name + surname (Johnny Song) | 4,903 | 0.9808 | 94 |
| Given name + uppercase surname (David KIM) | 361 | 0.9806 | 7 |
| Given name + Korean given name + surname (Marc Sunbok Lee) | 2,397 | 0.9929 | 17 |
| Given name + initial + surname (Calvin M. Jang) | 1,354 | 0.9941 | 8 |
| Korean given name + given name + surname (Minsoo Daniel Kim) | 761 | 0.9974 | 2 |

## Class-2 errors by Western given name (shared test set)

The synthetic class-2 rows use 175 Western given names that are in no training row of class 2. 128 of these rows are wrong, on 13 of the names; the 8 names below account for 123.

| Given name | Rows | Read as 0 | Read as 1 | Examples |
|---|---:|---:|---:|---|
| `mirna` | 35 | 1 | 33 | Mirna Kang, Mirna Iryong Lim, Mirna Jo |
| `paulina` | 45 | 27 | 2 | Paulina Kim, Paulina Hur, Paulina M. Lim |
| `yessenia` | 37 | 24 | 0 | Yessenia J. Lim, Yessenia Kang, Yessenia Yura Her |
| `marcelino` | 30 | 11 | 0 | Marcelino Baik, Marcelino Son, Marcelino Song |
| `junior` | 42 | 0 | 8 | Junior Ko, Junior Sukhyeon Lim, Junior Jung |
| `india` | 35 | 2 | 5 | India B. Kim, India Jo, India Ham |
| `autumn` | 58 | 6 | 0 | Autumn Hyeon, Autumn Suk, Autumn Chung |
| `latonya` | 37 | 4 | 0 | Ran Latonya Hong, Latonya Lee, Latonya Kang |

## Internal test split

| Class | Labeling rule | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | `F0_foreign_source` | 266,285 | 0.9991 |
| 0 | `F1_foreign_source_overlapping_surname_western_given` | 307 | 0.9967 |
| 0 | `F3_foreign_source_western_plus_other_given` | 252 | 0.9524 |
| 1 | `A1_synthetic_korean_spelling` | 40,457 | 0.9985 |
| 1 | `K1_korean_source` | 146,856 | 0.9994 |
| 2 | `A2_synthetic_western_given_korean_surname` | 8,524 | 0.9850 |
| 2 | `F2_foreign_source_korean_surname_western_given` | 206 | 0.9320 |
| 2 | `K2_korean_source_western_given` | 15 | 0.9333 |

| Class | Rows from | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | real people | 30,905 | 0.9973 |
| 0 | synthetic | 235,939 | 0.9993 |
| 1 | real people | 1,117 | 0.9955 |
| 1 | synthetic | 186,196 | 0.9992 |
| 2 | real people | 17 | 0.9412 |
| 2 | synthetic | 8,728 | 0.9837 |

Rows added for Korean spelling coverage (`tools/data/add_korean_coverage.py`):

| Style | Rows | Accuracy |
|---|---:|---:|
| `initials` | 6,056 | 1.0000 |
| `rare_surname` | 6,319 | 0.9987 |
| `respelled` | 28,082 | 0.9982 |
| `western_given` | 1,213 | 0.9736 |

## All PCSS author names

The model was run over the 4,112,253 author names in PCSS (`tools/pcss_run.py`). 616,508 of them have a score from the external LLM API that PCSS uses now (Korean when the score is 0.5 or more). Those scores are not ground truth, so agreement is not accuracy, and the disagreements were not reviewed by a person.

| Predicted class | Names | Share |
|---|---:|---:|
| 0 | 3,971,234 | 96.57% |
| 1 | 130,636 | 3.18% |
| 2 | 10,383 | 0.25% |

| Policy | Same decision as the API | Both Korean | API only | Model only | Neither |
|---|---:|---:|---:|---:|---:|
| include | 99.33% | 26,108 | 1,027 | 3,092 | 586,281 |
| exclude | 99.19% | 24,407 | 2,728 | 2,236 | 587,137 |

| API score | Names | Called Korean (include) |
|---|---:|---:|
| 0 | 574,465 | 1,061 |
| 0.05-0.45 | 14,908 | 2,031 |
| 0.5-0.65 | 1,822 | 1,064 |
| 0.85-0.98 | 7,836 | 7,598 |
| 1 | 17,477 | 17,446 |

Speed: 303 s for the whole list, 13,590 names per second on 2 x NVIDIA A100 80GB PCIe, used in parallel.

## Reading these numbers

- Both test sets come from the same sources, the same synthesis and the same labeling rules as the training data. Where a rule is wrong, the score does not show it.
- Most rows are synthetic, and class 2 has only a handful of real people. Scores on real overseas-Korean names are not measured here.
- The shared test set is balanced 1:1:1. Where non-Korean names dominate, precision is lower.
- Surname-first names with a Western given name (`Lee Vicki`) are outside the data.

## Files

Each `<test>-<policy>/` folder holds `metrics.json`, the error lists (`errors.jsonl`, `false_negatives.jsonl`, `false_positives.jsonl`, `ERRORS.md`, `errors_summary.json`) and, locally only, `predictions.jsonl` and `truth.jsonl`.
