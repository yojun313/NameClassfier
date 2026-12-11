# Evaluation report: character n-gram language model

Written by `tools/evaluation_report.py` from the files in this folder. Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname. Binary decisions: include counts classes 1 and 2 as Korean, exclude counts class 1 only; the threshold is 0.5.

## Binary results

| Evaluation | Rows | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared-test-include` | 30,000 | 0.9975 | 0.9902 | 0.9939 | 19,804 | 49 | 196 | 9,951 |
| `shared-test-exclude` | 30,000 | 0.9898 | 0.9987 | 0.9942 | 9,987 | 103 | 13 | 19,897 |
| `internal-test-include` | 462,902 | 0.9961 | 0.9986 | 0.9974 | 195,790 | 763 | 268 | 266,081 |
| `internal-test-exclude` | 462,902 | 0.9975 | 0.9985 | 0.9980 | 187,039 | 476 | 274 | 275,113 |

## Three-class results

| Test set | Rows | Accuracy | Macro F1 | F1 class 0 | F1 class 1 | F1 class 2 |
|---|---:|---:|---:|---:|---:|---:|
| Shared test set | 30,000 | 0.9892 | 0.9892 | 0.9878 | 0.9942 | 0.9856 |
| Internal test split | 462,902 | 0.9974 | 0.9866 | 0.9981 | 0.9980 | 0.9637 |

| Test set | Class | Rows | Precision | Recall |
|---|---:|---:|---:|---:|
| Shared test set | 0 | 10,000 | 0.9807 | 0.9951 |
| Shared test set | 1 | 10,000 | 0.9896 | 0.9988 |
| Shared test set | 2 | 10,000 | 0.9977 | 0.9738 |
| Internal test split | 0 | 266,844 | 0.9990 | 0.9972 |
| Internal test split | 1 | 187,313 | 0.9974 | 0.9986 |
| Internal test split | 2 | 8,745 | 0.9495 | 0.9784 |

Confusion matrix, shared test set (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 9,951 | 32 | 17 |
| True 1 | 7 | 9,988 | 5 |
| True 2 | 189 | 73 | 9,738 |

Confusion matrix, internal test split (rows: true class, columns: predicted class):

|  | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 266,084 | 421 | 339 |
| True 1 | 148 | 187,049 | 116 |
| True 2 | 128 | 61 | 8,556 |

## Shared test set by kind of name

| Class | Kind | Rows | Accuracy | Errors |
|---:|---|---:|---:|---:|
| 0 | Synthetic source | 5,000 | 0.9972 | 14 |
| 0 | Real people | 5,000 | 0.9930 | 35 |
| 1 | Synthetic source | 8,795 | 0.9989 | 10 |
| 1 | Real people | 1,205 | 0.9983 | 2 |
| 2 | Found in the sources | 224 | 0.9107 | 20 |
| 2 | Synthetic combination | 9,776 | 0.9752 | 242 |

Synthetic class-2 names by form:

| Form | Rows | Accuracy | Errors |
|---|---:|---:|---:|
| Given name + surname (Johnny Song) | 4,903 | 0.9594 | 199 |
| Given name + uppercase surname (David KIM) | 361 | 0.9584 | 15 |
| Given name + Korean given name + surname (Marc Sunbok Lee) | 2,397 | 0.9987 | 3 |
| Given name + initial + surname (Calvin M. Jang) | 1,354 | 0.9889 | 15 |
| Korean given name + given name + surname (Minsoo Daniel Kim) | 761 | 0.9869 | 10 |

## Class-2 errors by Western given name (shared test set)

The synthetic class-2 rows use 175 Western given names that are in no training row of class 2. 242 of these rows are wrong, on 50 of the names; the 8 names below account for 144.

| Given name | Rows | Read as 0 | Read as 1 | Examples |
|---|---:|---:|---:|---|
| `ron` | 36 | 0 | 35 | Ron Cheon, Ron H. Han, Ron Heo |
| `autumn` | 58 | 25 | 0 | Autumn Cho, Autumn Hwang, Autumn Jeong |
| `lora` | 35 | 0 | 24 | Lora Minhwa Seong, Lora Mun, Lora SEO |
| `vladimir` | 34 | 22 | 0 | Vladimir CHOE, Vladimir Yun, Vladimir Yoo |
| `penelope` | 30 | 11 | 0 | Penelope Moon, Penelope Kim, Penelope Seong |
| `esteban` | 55 | 10 | 0 | Esteban Choi, Esteban Chung, Esteban Han |
| `dillon` | 42 | 9 | 0 | Dillon Hong, Dillon Woo, Dillon Oh |
| `pilar` | 37 | 8 | 0 | Pilar Pak, Pilar Kim, Pilar Ha |

## Internal test split

| Class | Labeling rule | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | `F0_foreign_source` | 266,285 | 0.9974 |
| 0 | `F1_foreign_source_overlapping_surname_western_given` | 307 | 0.8208 |
| 0 | `F3_foreign_source_western_plus_other_given` | 252 | 0.9008 |
| 1 | `A1_synthetic_korean_spelling` | 40,457 | 0.9987 |
| 1 | `K1_korean_source` | 146,856 | 0.9985 |
| 2 | `A2_synthetic_western_given_korean_surname` | 8,524 | 0.9801 |
| 2 | `F2_foreign_source_korean_surname_western_given` | 206 | 0.9223 |
| 2 | `K2_korean_source_western_given` | 15 | 0.8000 |

| Class | Rows from | Rows | Accuracy |
|---:|---|---:|---:|
| 0 | real people | 30,905 | 0.9938 |
| 0 | synthetic | 235,939 | 0.9976 |
| 1 | real people | 1,117 | 0.9946 |
| 1 | synthetic | 186,196 | 0.9986 |
| 2 | real people | 17 | 1.0000 |
| 2 | synthetic | 8,728 | 0.9783 |

Rows added for Korean spelling coverage (`tools/data/add_korean_coverage.py`):

| Style | Rows | Accuracy |
|---|---:|---:|
| `initials` | 6,056 | 1.0000 |
| `rare_surname` | 6,319 | 0.9983 |
| `respelled` | 28,082 | 0.9986 |
| `western_given` | 1,213 | 0.9918 |

## All PCSS author names

The model was run over the 4,112,253 author names in PCSS (`tools/pcss_run.py`). 616,508 of them have a score from the external LLM API that PCSS uses now (Korean when the score is 0.5 or more). Those scores are not ground truth, so agreement is not accuracy, and the disagreements were not reviewed by a person.

| Predicted class | Names | Share |
|---|---:|---:|
| 0 | 3,951,288 | 96.09% |
| 1 | 141,480 | 3.44% |
| 2 | 19,485 | 0.47% |

| Policy | Same decision as the API | Both Korean | API only | Model only | Neither |
|---|---:|---:|---:|---:|---:|
| include | 98.75% | 26,303 | 832 | 6,880 | 582,493 |
| exclude | 98.84% | 24,415 | 2,720 | 4,401 | 584,972 |

| API score | Names | Called Korean (include) |
|---|---:|---:|
| 0 | 574,465 | 3,191 |
| 0.05-0.45 | 14,908 | 3,689 |
| 0.5-0.65 | 1,822 | 1,210 |
| 0.85-0.98 | 7,836 | 7,628 |
| 1 | 17,477 | 17,465 |

Speed: 1,214 s for the whole list, 3,387 names per second on CPU (x86_64), 32 cores.

## Reading these numbers

- Both test sets come from the same sources, the same synthesis and the same labeling rules as the training data. Where a rule is wrong, the score does not show it.
- Most rows are synthetic, and class 2 has only a handful of real people. Scores on real overseas-Korean names are not measured here.
- The shared test set is balanced 1:1:1. Where non-Korean names dominate, precision is lower.
- Surname-first names with a Western given name (`Lee Vicki`) are outside the data.

## Files

Each `<test>-<policy>/` folder holds `metrics.json`, the error lists (`errors.jsonl`, `false_negatives.jsonl`, `false_positives.jsonl`, `ERRORS.md`, `errors_summary.json`) and, locally only, `predictions.jsonl` and `truth.jsonl`.
