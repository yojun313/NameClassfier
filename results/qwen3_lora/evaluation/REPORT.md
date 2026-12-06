# Evaluation report

This document summarizes the four evaluations in this folder (`internal-test-include`, `internal-test-exclude`, `shared-test-include`, `shared-test-exclude`).

- Written: 2026-12-04
- Model: Qwen3-0.6B-Base + LoRA (rank 16) + 3-class head
- Data: `korean-name-patterns` (after the 2026-12-04 revisions)
- Threshold: 0.5 for all binary decisions
- Code and data: https://github.com/yojun313/NameClassfier

## 1. Summary

- Shared test set (30,000 rows): F1 0.9982 under the include policy, F1 0.9966 under the exclude policy, three-class accuracy 0.9959.
- Internal test split (421,232 rows): F1 0.9989 under the include policy, F1 0.9989 under the exclude policy, three-class accuracy 0.9990.
- Classes 0 and 1 are almost never wrong. On the shared test set the model missed 14 and 12 of 10,000 rows, respectively.
- Errors are concentrated in class 2. Of the 122 three-class errors on the shared test set, 96 are in class 2. Of those, 68 come from four Western given names (`Mirta`, `Mirna`, `Hope`, `Yessenia`).
- Class 2 rows from real sources have a lower recall of 92%. However, about 10 of the 17 errors are Vietnamese, Cambodian or Indian names that carry a class 2 label, so the label is wrong, not the model.
- The `Kim Wilson` type is judged as intended. On the internal test split, 51 of 52 class 0 names in "Korean surname spelling + Western word" order were judged as class 0.
- These figures are not performance in a real deployment. Both test sets have the same sources and the same rule-based labels as the training data, and are mostly synthetic. The binary benchmark (`testsets/binary-benchmark.jsonl`) has not been evaluated yet.

## 2. Evaluation setup

| Evaluation ID | Test set | Rows | Policy | Score | Classes counted as positive |
|---|---|---:|---|---|---|
| `internal-test-include` | Internal test split | 421,232 | Include | P(1) + P(2) | 1, 2 |
| `internal-test-exclude` | Internal test split | 421,232 | Exclude | P(1) | 1 |
| `shared-test-include` | Shared test set | 30,000 | Include | P(1) + P(2) | 1, 2 |
| `shared-test-exclude` | Shared test set | 30,000 | Exclude | P(1) | 1 |

- Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname.
- The model is the same in every evaluation. Only the policy score computed from the same probabilities differs. The three-class metrics are therefore identical in the two evaluations of the same test set.
- The internal test split has the original class ratio (0: 63.3%, 1: 34.9%, 2: 1.8%). The shared test set is set to 10,000 rows per class.

## 3. Binary results

| Evaluation | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared-test-include` | 0.9993 | 0.9972 | 0.9982 | 0.9976 | 19,943 | 14 | 57 | 9,986 |
| `shared-test-exclude` | 0.9943 | 0.9988 | 0.9966 | 0.9977 | 9,988 | 57 | 12 | 19,943 |
| `internal-test-include` | 0.9985 | 0.9992 | 0.9989 | 0.9992 | 154,271 | 234 | 117 | 266,610 |
| `internal-test-exclude` | 0.9986 | 0.9993 | 0.9989 | 0.9993 | 146,749 | 203 | 107 | 274,173 |

- On the shared test set the include policy has more misses (FN 57) and the exclude policy has more false alarms (FP 57). Both are due to class 2. Of the 57 FN under the include policy, 48 are class 2 rows judged as non-Korean. Of the 57 FP under the exclude policy, 45 are class 2 rows judged as Korean (class 1).
- Precision on the shared test set is the value at a 1:1:1 class ratio. It changes at the real ratio.

## 4. Three-class results

| Test set | Accuracy | macro F1 | Class 0 F1 | Class 1 F1 | Class 2 F1 |
|---|---:|---:|---:|---:|---:|
| Shared test set | 0.9959 | 0.9959 | 0.9964 | 0.9965 | 0.9950 |
| Internal test split | 0.9990 | 0.9964 | 0.9993 | 0.9989 | 0.9909 |

| Test set | Class | Rows | Precision | Recall |
|---|---:|---:|---:|---:|
| Shared | 0 | 10,000 | 0.9941 | 0.9986 |
| Shared | 1 | 10,000 | 0.9941 | 0.9988 |
| Shared | 2 | 10,000 | 0.9996 | 0.9904 |
| Internal | 0 | 266,844 | 0.9995 | 0.9991 |
| Internal | 1 | 146,856 | 0.9986 | 0.9993 |
| Internal | 2 | 7,532 | 0.9906 | 0.9912 |

**Confusion matrix · shared test set** (rows: true class, columns: predicted class)

| | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 9,986 | 12 | 2 |
| True 1 | 10 | 9,988 | 2 |
| True 2 | 49 | 47 | 9,904 |

**Confusion matrix · internal test split**

| | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---:|---:|---:|
| True 0 | 266,614 | 174 | 56 |
| True 1 | 91 | 146,750 | 15 |
| True 2 | 33 | 33 | 7,466 |

Class 2 is sometimes mistaken for another class, but another class is rarely mistaken for class 2 (4 cases on the shared test set).

## 5. Results by composition (shared test set)

### By sampling stratum

| Stratum | Class | Rows | Three-class accuracy | Include policy accuracy | Exclude policy accuracy |
|---|---:|---:|---:|---:|---:|
| Real people | 0 | 5,000 | 0.9978 | 0.9978 | 0.9978 |
| Synthetic source | 0 | 5,000 | 0.9994 | 0.9994 | 0.9998 |
| Real people | 1 | 1,205 | 0.9950 | 0.9967 | 0.9950 |
| Synthetic source | 1 | 8,795 | 0.9993 | 0.9994 | 0.9993 |
| Rows found in the existing sources | 2 | 224 | 0.9241 | 0.9241 | 1.0000 |
| Synthetic combination | 2 | 9,776 | 0.9919 | 0.9968 | 0.9954 |

- Accuracy on real-people rows is slightly lower than on synthetic rows. The difference is 0.16%p for class 0 and 0.43%p for class 1.
- For class 2 rows found in the existing sources (224 rows), 17 were wrong and all were predicted as class 0. See section 6.2.

### By class 2 synthetic combination form

| Form | Example | Rows | Three-class accuracy | Three-class errors |
|---|---|---:|---:|---:|
| Given name + surname | Johnny Song | 4,903 | 0.9855 | 71 |
| Given name + uppercase surname | David KIM | 361 | 0.9889 | 4 |
| Given name + Korean given name + surname | Marc Sunbok Lee | 2,397 | 0.9983 | 4 |
| Given name + initial + surname | Calvin M. Jang | 1,354 | 1.0000 | 0 |
| Korean given name + given name + surname | Minsoo Daniel Kim | 761 | 1.0000 | 0 |

Two-word forms are harder than three-word forms. With two words the model has to decide from a single Western given name. Over all of class 2, three-class accuracy is 0.9834 on the 5,485 two-word rows and 0.9989 on the 4,515 three-word rows.

## 6. Error analysis (shared test set)

There are 122 three-class errors: 14 in class 0, 12 in class 1 and 96 in class 2.

### 6.1 79 errors on class 2 synthetic combinations: concentrated on specific Western given names

The synthetic class 2 rows of the shared test set use 175 Western given names, none of which appear in the training data. The errors are concentrated on a few of them.

| Western given name | Errors | Rows with this name | Mostly predicted class | Examples |
|---|---:|---:|---|---|
| `Mirta` | 24 | 41 | 1 (Korean) | Mirta Kim, Mirta Moon, Mirta Koo |
| `Mirna` | 24 | 35 | 1 (Korean) | Mirna Kang, Mirna Jo, Mirna Oh |
| `Hope` | 13 | 60 | 0 (non-Korean) | Hope Ki, Hope An, Hope Pak |
| `Yessenia` | 7 | 37 | 0 (non-Korean) | Yessenia Kang, Yessenia Oh |
| 8 other names | 11 | | | Keith Sim, Jeff Ok, Pilar Kim |

- `Mirta` and `Mirna` are spelled similarly to Korean given names (`Mira`, `Mina`, `Mirae`), so the model takes them for Korean names. Both names are used mainly in Latin America.
- `Hope` is judged as non-Korean when combined with a short Korean surname (`Ki`, `An`, `Pak`, `Ra`).
- The remaining 163 names have no errors. The model gets most unseen Western given names right, but fails on names that resemble Korean spellings or are rare.

### 6.2 17 errors on class 2 rows from the existing sources: more than half are label problems

All were predicted as class 0.

| Category | Count | Names |
|---|---:|---|
| Rows where the label appears to be wrong | about 10 | Va Song, Cuc Lim, Socheata Lim, Baoanh Kim, Thin Suh, Pa Chun, Kalpeshkumar Baik, Yanying Hwang, Shiow Lee, Lay Lay Lim |
| Rows where the model appears to be wrong | about 7 | Denzel Park, Johnmichael Lee, Jazmen Lee, Elease Chung, Ailen Kwon, Shae Lee, Takeko Byun |

- The first row holds Vietnamese, Cambodian, Indian and Chinese names that are in the Western given name dictionary and therefore received a class 2 label. This is the known issue recorded in `VALIDATION.md` (about 7% of foreign-source class 2). For these rows the model's decision (class 0) is more reasonable.
- The second row holds rare American given names that the model did not recognize as Western given names. `Takeko Byun` has a Japanese given name, so the label is doubtful.
- The categories were assigned by looking at the names and were not verified separately.

### 6.3 14 errors in class 0

| Type | Count | Examples |
|---|---:|---|
| Chinese-region name judged as Korean | about 9 | Chun-keung Lee, Choi Koon, Yu Wujin, Gon-Jer Wang, Kang-Jun Chee, Cha Cha Chan |
| Initials + Korean surname spelling | 1 | Y. M. Choi |
| Other | 4 | Do Ha My, Lee River, Shermine Sim, Lorieann Kim |

Among Hong Kong and Taiwanese spellings, names with a Korean surname spelling (`Lee`, `Choi`, `Kang`, `Chun`) and a syllable structure close to Korean are judged as Korean. 11 of the 14 errors are real-people data.

### 6.4 12 errors in class 1

| Type | Count | Examples |
|---|---:|---|
| Judged as non-Korean | 10 | Bin Cheong, Du-Yee Chang, Sung Miai, Jinyi Lee, Rin Ye, Nam Misao, Lee Bui |
| Judged as class 2 | 2 | Ron Hyo Choi, Wolson Chon |

The model fails on rare romanizations (`Du-Yee`, `Ziyoung`) and on spellings that look like names from another language (`Misao`, `Bui`, `Miai`).

## 7. Additional checks on the internal test split

### By rule

| Rule | Class | Contents | Rows | Three-class accuracy |
|---|---:|---|---:|---:|
| F0 | 0 | Foreign source, general | 266,285 | 0.9992 |
| F1 | 0 | Overlapping surname + Western given name (Jacob Chang) | 307 | 0.9967 |
| F3 | 0 | Western given name + given name from another culture (Eugene Seng Lee) | 252 | 0.9444 |
| K1 | 1 | Korean source | 146,856 | 0.9993 |
| A2 | 2 | Synthetic combination | 7,311 | 0.9933 |
| F2 | 2 | Foreign source, Korean surname + Western given name | 206 | 0.9223 |
| K2 | 2 | Korean source, Western given name | 15 | 0.9333 |

- F3: 14 rows were predicted as class 2 (`Yvonne Hwa Lee`, `Jennifer Yuguan Lee`, `Johanna Min Cha`). These are mixed Singaporean and Malaysian names. They have the same shape as the `Daniel Minsoo Kim` type and are hard to tell apart. They become false positives under the include policy.
- F1: for surnames shared with Chinese names, as in `Jacob Chang`, only 1 of 307 rows was wrong.

### Real-people rows

| Class | Real-people rows | Three-class accuracy | Accuracy on synthetic rows |
|---:|---:|---:|---:|
| 0 | 30,905 | 0.9980 | 0.9993 |
| 1 | 1,117 | 0.9821 | 0.9994 |
| 2 | 17 | 0.9412 | 0.9914 |

Accuracy on real Korean names (Wikidata) is 0.9821, which is 1.7%p lower than on synthetic Korean names (0.9994). Under the include policy, 18 of 1,117 rows were missed (recall 0.9839). For a goal that puts recall first, this is the figure to watch most closely.

### `Kim Wilson` type

This checks whether the revision that fixed class 2 to "given name first, surname last" took effect.

- Target: two-word class 0 names whose first word is a Korean surname spelling and whose second word is in the Western given name dictionary (`Kim DAVIS`, `Lee Graham`, `Kim Jefferson`)
- Result: 51 of 52 rows were judged as class 0. 1 row (`Kim Day`) was judged as class 1.
- The earlier run was deleted, so no comparison on the same rows was possible.

## 8. Training

| Item | Value |
|---|---|
| Training time | 4 hours 9 minutes (2 GPUs) |
| Selected checkpoint | epoch 2 (step 60,674), by validation macro F1 |
| Final training loss | 0.0070 |

| epoch | validation loss | macro F1 | Include F1 | Exclude F1 | Class 2 recall | Class 2 precision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00591 | 0.99474 | 0.99867 | 0.99860 | 0.9782 | 0.9952 |
| **2** | 0.00454 | **0.99576** | 0.99895 | 0.99901 | 0.9819 | 0.9963 |
| 3 | 0.00524 | 0.99533 | 0.99887 | 0.99906 | 0.9784 | 0.9973 |

At epoch 3 the loss went up and class 2 recall went down. Training beyond epoch 2 does not improve the model.

## 9. Points to keep in mind when interpreting

- Both test sets have the same distribution as the training data: the same sources, the same synthesis method and the same rule-based labels. Parts where the rules are wrong do not show in the scores. As in 6.2, there are also cases counted as errors where the model is right.
- The data is mostly synthetic. 79% of the shared test set and 92% of the internal test split are synthetic. Class 2 has only 11 real-people rows in the shared test set and 17 in the internal test split, so performance on real overseas Korean names is unknown.
- Precision on the shared test set is not a real-world value. The class ratio was set to 1:1:1. In a setting such as DBLP, where non-Korean names are far more frequent, precision will be lower.
- No direct comparison with the earlier run is possible. The internal test results of the earlier run (include F1 0.9987, exclude F1 0.9989, macro F1 0.9958) come from the data before the revisions and a different test composition.
- Surname-first overseas Korean spellings (`Lee Vicki`) were not evaluated. They were excluded by the data policy and are in neither test set.

## 10. Next steps

1. Evaluate on the binary benchmark. This measures performance on 30,550 rows of real people. It is the only basis for comparison with the earlier binary model.

   ```bash
   uv run python src/qwen3_lora/evaluate.py --model-dir results/qwen3_lora/model/final --test-file testsets/binary-benchmark.jsonl --output-dir <output dir> --policy include \
     --text-field name --score-field label
   ```

2. Clean up the Western given name dictionary. The label errors in 6.2 (Vietnamese and Indian names, etc.) come from the dictionary. The shared test set contains the same errors, so fixing them also requires a new version of the test set.
3. Recall on real Korean names. It is 0.9839 on the internal test split. Look at the spelling types of the missed names and check whether the romanization augmentation lacks some spellings.
4. Threshold adjustment. If recall has priority, check the effect of lowering the include policy threshold below 0.5.

## 11. Files

Each evaluation folder (`<evaluation ID>/`) has the same layout.

| File | Contents |
|---|---|
| `metrics.json` | Binary metrics, three-class metrics, confusion matrix |
| `predictions.jsonl` | Per-row predictions (`p_class0`, `p_class1`, `p_class2`, `predicted_class`, policy score) |
| `truth.jsonl` | Binary labels for the policy and original row information |
| `errors.jsonl`, `false_negatives.jsonl`, `false_positives.jsonl` | Errors at threshold 0.5 |
| `errors_summary.json`, `ERRORS.md` | Error summary |
| `viewer.json` | Bundle for the results viewer (the viewer is not included in this release) |
| `evaluation.json` | Command that was run and timestamps |

The per-composition figures and error categories in sections 5–7 were computed from `predictions.jsonl` and `truth.jsonl` of `shared-test-include` and `internal-test-include`.
