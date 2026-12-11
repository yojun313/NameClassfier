# korean-name-patterns: three-class dataset version

Prediction target: three-class classification of the Korean naming and romanization pattern of a name string. The label field is `pattern_class`.

| Class | Meaning | Examples |
|---|---|---|
| 0 | Non-Korean name pattern | Wei Zhang, David Yang |
| 1 | Korean name pattern | Kim Minsoo, Min-soo Kim |
| 2 | Western given name + Korean surname (given name first, surname last) | David Kim, Grace Lee, Daniel Minsoo Kim |

- Base: an earlier binary-labeled (0/1) version of the same sources. The split of each base row and the exclusion of the binary benchmark are kept as they were. The base version and the raw sources are not included in this release, so the dataset cannot be rebuilt from this repository alone.
- Label policy: `datasets/label_policy`. Labels were assigned from the source class and dictionary rules. No model was used.
- Build tool: `tools/data/three_class_labels.py`. The recipe is `recipe.json`.
- Label validation results and method: [VALIDATION.md](VALIDATION.md)
- Revision on 2026-12-10: 492,081 rows were added for Korean-name spellings the base data lacked (older romanizations, rare surname spellings, initials). The totals in the table above include them; the per-source and per-rule tables further down describe the data before this revision. See [Korean spelling coverage](#korean-spelling-coverage).
- Two revisions on 2026-12-04: 28,822 class 2 rows with the surname first were removed, and 62,365 rows were taken out of the test split to create the three-class shared test set `testsets/shared-test-set`. All figures below are after both revisions. Details are in [Word order of class 2](#word-order-of-class-2), [Shared test set](#shared-test-set) and [Revision history](#revision-history).

| split | Total | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|---:|
| train | 4,283,816 | 2,210,152 | 1,936,069 | 137,595 |
| validation | 534,030 | 276,787 | 240,653 | 16,590 |
| test | 462,902 | 266,844 | 187,313 | 8,745 |
| Total | 5,280,748 | 2,753,783 | 2,364,035 | 162,930 |

## How the data is composed

This version has two parts.

1. Relabeled binary data: rules were applied to the rows of the binary base dataset, which had 0/1 labels, to split them into 0/1/2. No new class 0 or class 1 rows were synthesized.
2. Added synthetic class 2 rows: only 3,844 class 2 rows were found in the existing data, so 148,526 rows were added that combine a Western given name and a Korean surname in `given name + surname` order.

| Class | Total rows | Rows from the existing data | Rows synthesized in this version |
|---|---:|---:|---:|
| 0 | 2,753,783 | 2,753,783 | 0 |
| 1 | 1,882,514 | 1,882,514 | 0 |
| 2 | 152,370 | 3,844 | 148,526 |

### Sources

| Source ID | Contents | Type | Rows |
|---|---|---|---:|
| `nvidia_foreign` | Names from NVIDIA's public per-country synthetic persona data | Synthetic | 2,406,132 |
| `nvidia_korean` | Romanization augmentation of synthetic Korean names | Synthetic | 1,859,438 |
| `wikidata` | Real people, by nationality | Real | 268,974 |
| `aug_western_given_korean_surname` | Synthetic class 2 rows created in this version | Synthetic | 148,526 |
| `sports_foreign` | Official sports rosters | Real | 105,597 |

Real-people data is 374,571 rows (7.8%). The remaining 92.2% is synthetic.

The PCSS name judgment data (about 627,000 names) was used only in earlier score-regression experiments and is not in this version.

### Class 0 (non-Korean)

Foreign-source names that had label 0 in the binary base data.

| Source | Rows | Examples |
|---|---:|---|
| `nvidia_foreign` | 2,402,772 | Johan Hoste, Bruno Chatar |
| `wikidata` | 245,555 | Yuyang Li, Chisato Kusunoki |
| `sports_foreign` | 105,456 | Jorge MARTINEZ, Helen GILYARD |

Among foreign-source rows, only those matching "Western given name + class-2-eligible surname" were moved to class 2. The rest stayed in class 0. In foreign sources the last word is taken as the surname. A name such as `Kim Wilson` or `Jung Allen`, where the first word is spelled like a Korean surname and the last word is not a Korean surname, is therefore class 0. By rule:

| Rule | Rows | Contents | Examples |
|---|---:|---|---|
| F0 | 2,748,227 | Foreign source, general | Wei Zhang |
| F1 | 2,994 | Surname shared with China and others + Western given name | Jacob Chang, Christian Yang |
| F3 | 2,562 | Western given name mixed with a given name from another culture | Eugene Seng Lee |

### Class 1 (Korean)

Korean-source names that had label 1 in the binary base data and contain no Western given name (rule K1).

| Source | Rows | Examples |
|---|---:|---|
| `nvidia_korean` | 1,859,194 | Gwan-ho Gang, Kang Sanghwa |
| `wikidata` | 23,320 | Park Dooyong, Ji-su Jang |

98.8% of class 1 is romanization augmentation. This data was created for the binary base data by expanding one Hangul name into several spellings.

- Surname spelling variants: Gang / Kang
- Given-name spelling style: joined (Gwanho), hyphenated (Gwan-ho), syllables separated by a space (Gwan Ho)
- Order: surname first / given name first. Class 1 keeps both word orders.

The roughly 1.86 million rows of `nvidia_korean` form about 159,000 name groups, with about 12 spellings per name on average. All spellings of the same name go into the same split.

### Class 2 (Western given name + Korean surname)

3,844 rows found in the existing data:

| Rule | Source | Rows | Contents |
|---|---|---:|---|
| F2 | `nvidia_foreign` | 3,360 | Foreign source, class-2-eligible surname + Western given name (Chad Moon, Carlyle Lee) |
| F2 | `sports_foreign` | 141 | Same as above |
| F2 | `wikidata` | 84 | Same as above |
| K2 | `nvidia_korean` | 244 | Korean-source rows that use a Western given name (Ruby Lee, Rocky Hong) |
| K2 | `wikidata` | 15 | Same as above |

148,526 synthesized rows (rule A2):

Two components were combined.

- 1,560 Western given names: the names in the Western given name dictionary (`western_given.json`, 7,677 entries) that occur 50 times or more. The dictionary was extracted from US, UK, Canadian, Australian, New Zealand and Irish data, and names that are more common in East Asia, South Asia, the Middle East and other regions were filtered out.
- 145 Korean surnames: class-2-eligible surnames whose Korean share in the real-people data is 0.5 or higher. Kim, Lee, Park and others are included. Yang, Chang, Ma, Yi, Jin and others are not.

Generation procedure:

1. Draw a Western given name, a Korean surname and a combination form, each by weighted random sampling, to make one name. Western given names are drawn in proportion to the square root of their frequency, and surnames in proportion to the 0.75 power of their frequency among real Koreans. Common given names and surnames appear more often, but the skew is reduced.
2. For forms that need a Korean given name, draw it from the synthetic Korean given name list in `korean_given.json`.
3. Discard the name if it was already generated.
4. Discard the name if the label rules do not assign it to class 2.
5. Repeat until there are 200,000 distinct names.
6. Remove 13,145 rows that duplicate names in the existing data and 18 rows linked to the benchmark.
7. Remove 28,535 rows generated in the `surname + given name` form (2026-12-04 revision).
8. Move 9,776 rows to the shared test set (2026-12-04 revision).

Five combination forms remain, and in all of them the surname comes last. `recipe.json` still holds the six forms and the configured ratios from generation time. The final ratios differ from the configured ratios for two reasons. The `given name + surname` form has only about 226,000 possible combinations (1,560 × 145), so the same name was drawn repeatedly and discarded, and the three-word forms, which have many more combinations, filled that share. The `surname + given name` form was then removed.

| Form (`aug_style`) | Configured ratio | Final rows | Final ratio | Example |
|---|---:|---:|---:|---|
| `given_surname` given name + surname | 60% | 72,846 | 49.0% | Johnny Song, Autumn Cho |
| `given_korean_surname` given name + Korean given name + surname | 12% | 36,712 | 24.7% | Marc Sunbok Lee |
| `given_initial_surname` given name + initial + surname | 7% | 20,765 | 14.0% | Calvin M. Jang |
| `korean_given_surname` Korean given name + given name + surname | 4% | 12,174 | 8.2% | Minsoo Daniel Kim |
| `given_SURNAME` given name + uppercase surname | 5% | 6,029 | 4.1% | David KIM |
| `surname_given` surname + given name | 12% | 0 | 0% | Removed (Noh Kasey) |

Synthetic rows were split by Western given name. The same Western given name appears in only one of train, validation and test.

Synthetic rows have the fields `aug_given`, `aug_surname` and `aug_style`.

### Word order of class 2

Class 2 contains only spellings with the given name first and the surname last. This matches the assumption that the input is in `given name + surname` order.

If surname-first class 2 rows are kept, names of the same shape get different labels.

| Name | Class | Reason |
|---|---:|---|
| `Kim Wilson` | 0 | Foreign source. The last word `Wilson` is the surname and is not a Korean surname. |
| `Lee Vicki` | 2 (before removal) | Synthetic `surname + given name` form |

Both are "Korean surname spelling + Western word", so the string alone cannot tell them apart. `Kim`, `Lee`, `Jo`, `Jun` and others are also used as Western given names. For this reason the surname-first class 2 rows were removed.

| Removal reason | Rows | Examples |
|---|---:|---|
| R1 Synthetic `surname + given name` form | 28,535 | Lee Vicki, Noh Kasey |
| R2 Korean source, surname first | 259 | Jeong Phillip, Kang Maria |
| R3 Foreign source, surname first | 28 | Lee Carman, Sim Joey |

- The removed rows were not moved to class 0. They may be real overseas Koreans, so they cannot be declared non-Korean.
- Class 0 and class 1 were not changed. If the given-name part is Korean, as in `Kim Minsoo`, the name is class 1 regardless of word order.
- As a result, overseas Korean spellings with the surname first, such as `Lee Vicki`, are not a training target.

## Korean spelling coverage

The base class-1 rows spell every synthetic Korean name by the Revised Romanization only
(`Gwangsu Go`), with at most two spellings per surname, and contain no initials. A model trained on
them was run on 4.1 million DBLP author names and compared with older scores from an external
LLM. Reading the disagreements showed three gaps:

- surname spellings the data never used: Hahn, Koh, Yim, Rhim, Bahk, Pahk, Namkoong, Joe, Shon, Choy
- given names in older or personal spellings: Younghwan, Minsoo, Sungkee, Hung Soon, Kwang Moo
- initials: S. W. Park, C. S. Kim

`tools/data/add_korean_coverage.py` adds rows for these. All of them have `coverage_style`.

| `coverage_style` | Class | Rows | What it is | Examples |
|---|---:|---:|---|---|
| `respelled` | 1 | 357,452 | an existing Korean name with a new surname and given-name spelling; same name group and split as the name it comes from | Kwangsoo Koh, Young Hwan Kim, Hahn Sang-Ik |
| `rare_surname` | 1 | 64,069 | a new name composed for a surname spelling that had fewer than 600 rows | Jongseo Jekal, Deok-Ku Namgoong |
| `initials` | 1 | 60,000 | given name reduced to initials | S. W. Park, H.-J. Pyun, Sang H. Hwang |
| `western_given` | 2 | 10,560 | Western given name + a surname spelling that is new and distinctly Korean | Mackenzie Namkoong, Trent Lym |

How the rows are made:

- Spellings come from two tables in `datasets/label_policy`: `surname_spellings.json`
  (114 Korean surnames, 379 spellings, including two-syllable surnames such as 남궁 and 제갈) and
  `syllable_spellings.json` (common spellings of given-name syllables: 영 as Young, Yeong or Yung).
  A surname spelling is drawn in proportion to how many real Korean people in the sources use it,
  so most rows pair a common surname with a new given-name spelling.
- The given name is written joined, hyphenated, as separate syllables or in camel case, and three
  rows in four put the given name first.
- Initials are added only for a surname spelling whose Korean share in the label policy is at
  least 0.5, or that does not occur on class-0 names. A single initial (`S. Kim`) needs a share of
  0.9. `K. Koh` and `W. Hahn` are therefore not added.
- A one-syllable given name is not combined with a surname spelling shared with other naming
  cultures (`Yi Hong`, `Dong Jin`).
- A row is dropped if any word of it is in the Western given-name dictionary (`Jean Kim` stays
  class 2), if its text already exists, or if it matches a row of another class, a shared-test row
  or a binary-benchmark name when case, punctuation and word order are ignored.
- Names in the shared test set and their held-out spellings are never used, so the shared test set
  still shares no name and no name group with train or validation.

Western given names with a surname such as Koh, Hahn, Yim or Soh (`Andrew Koh`) are left as they
were. These surnames are also Singaporean, German or Cantonese, and the name alone does not decide.

Counts by split, the skipped rows and the surname spellings used for each style are in
`coverage_report.json`. Running the tool again removes the rows it added before and writes them
anew, so the result is the same however often it runs.

## Shared test set

`testsets/shared-test-set/test.jsonl` is the three-class shared test set taken out of the test split of this version. It has 10,000 rows per class, 30,000 rows in total.

- Rows were drawn by name group. The other 32,365 spellings of the drawn names were also removed from the test split, so the names in the shared test set appear nowhere in the train, validation or test split of this version.
- Train and validation were not changed. Only the test split shrank, from 483,597 rows to 421,232 rows.
- It is recorded under `benchmarks` in the `manifest.json` of this version. A model trained on this version can be evaluated on it with `src/qwen3_lora/evaluate.py`.
- The composition, fields, evaluation commands and limitations are in `testsets/shared-test-set/README.md`.

## Limitations of this composition

- 97.5% of class 2 is synthetic. It is not the distribution of real overseas Korean names. It is a mechanical combination of given names and surnames from the dictionaries. Combinations that are rare in reality enter the data the same way as common ones.
- The frequencies of given names and surnames may differ from reality. The weights of names that are common or rare among real overseas Koreans were not matched separately.
- 92.2% of the whole dataset is synthetic. Classes 0 and 1 also come mostly from synthetic sources.
- Model performance is lower on real data. The earlier run got 98.6% of the synthetic class 2 rows and 89.6% of the real foreign-source class 2 rows right on the test split before the removal.
- There is almost no real data for class 2 names with three or more words. The `Daniel Minsoo Kim` type is about 47% of the synthetic rows, but the real data has around 12 such rows in the test split.
- The earlier run's figures above were obtained by training and evaluating on the data before the 2026-12-04 revisions. That run was deleted. The released model was trained on the current data.

Figures on the internal test split should be read as optimistic and checked separately against the binary benchmark or lists of real people.

## Rows by rule

| Rule | Label | Rows |
|---|---|---:|
| F0_foreign_source | 0 | 2,748,227 |
| K1_korean_source | 1 | 1,882,514 |
| A2_synthetic_western_given_korean_surname | 2 | 148,526 |
| F2_foreign_source_korean_surname_western_given | 2 | 3,585 |
| F1_foreign_source_overlapping_surname_western_given | 0 | 2,994 |
| F3_foreign_source_western_plus_other_given | 0 | 2,562 |
| K2_korean_source_western_given | 2 | 259 |

The rule definitions are in `datasets/label_policy/README.md`.

## Exclusions

| Reason | Rows |
|---|---:|
| X3 Foreign source outside East Asia, Korean surname + Korean given name | 2,429 |
| X5 Foreign source, class-2-eligible surname + uncertain given name | 410 |
| X4 Korean source, uncertain given name | 130 |
| X1 Korean source, Western given name + unknown surname | 34 |
| X2 Korean source, Western given name + overlapping surname | 26 |
| Synthetic row duplicates an existing name | 13,145 |
| Synthetic row linked to the benchmark | 18 |
| R1 Synthetic `surname + given name` form | 28,535 |
| R2 Korean-source class 2, surname first | 259 |
| R3 Foreign-source class 2, surname first | 28 |
| Rows moved to the shared test set | 30,000 |
| Other spellings of shared test set names | 32,365 |

- The 3,029 base rows excluded under X1–X5 are kept with their reasons in `excluded_by_policy.jsonl`.
- The 28,822 rows removed under R1–R3 are not kept separately. If needed, they can be regenerated with the sequence described under Revision history.
- The 62,365 rows related to the shared test set are in `test.jsonl` and `held_out_variants.jsonl` under `testsets/shared-test-set/`.

## Files

| File | Contents |
|---|---|
| `train.jsonl`, `validation.jsonl`, `test.jsonl` | Data for each split |
| `dataset.jsonl` | The three splits combined |
| `excluded_by_policy.jsonl` | Base rows excluded by the policy |
| `recipe.json`, `manifest.json` | Build settings, distributions and hashes |
| `VALIDATION.md` | Label validation results and method |

Main fields:

- `text`: name string
- `pattern_class`: training label (0/1/2)
- `class_basis`: ID of the rule that assigned the label
- `source`, `source_row`, `country`, `is_synthetic`: source information
- `group_id`: ID of the name group, which ties together spelling variants of the same name. It is the unit for split separation.
- `source_pattern_score`: binary source label of the base version. It is not the training label.

## Revision history

### 2026-12-10: Korean spelling coverage

492,081 rows added by `tools/data/add_korean_coverage.py`; the dataset went from 4,788,667 to 5,280,748 rows. See [Korean spelling coverage](#korean-spelling-coverage).

### 2026-12-04: removal of surname-first rows from class 2

- Tool: `tools/data/prune_surname_first.py`. The version ID was not changed and the files in this folder were edited directly.
- Removed: 28,822 rows (R1 28,535 / R2 259 / R3 28). Total 4,879,854 rows → 4,851,032 rows, class 2 191,195 rows → 162,373 rows (before the shared test set was separated).
- Rows removed per split: train 22,934 / validation 2,778 / test 3,110. The split assignment of the remaining rows is unchanged.
- Changed files: `dataset.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, and the hashes and row counts in `manifest.json`. The per-class copy of class 2 and the dataset registry entry were also updated at the time. Neither is included in this release.
- Unchanged: the dictionaries and rules of the label policy, `recipe.json`, and all rows of classes 0 and 1.

### 2026-12-04: separation of the shared test set

- Tool: `tools/data/make_shared_test_set.py`. It was run after the removal above.
- 62,365 rows were removed from the test split: the 30,000 rows of the shared test set and 32,365 other spellings of those names. Total 4,851,032 rows → 4,788,667 rows, test 483,597 rows → 421,232 rows.
- Train and validation were not changed.
- Changed files: `dataset.jsonl`, `test.jsonl`, `manifest.json` (`benchmarks` entry added). The three per-class copies and the dataset registry entry were also updated at the time. Neither is included in this release.
- The structure check after the revision (`invariants`, see VALIDATION.md) found 0 violations on all 8 items.

### Earlier run

- The earlier run was trained on the data before the two revisions, so it was deleted on 2026-12-04 (model and evaluation results).
- The released model was trained on the current data.
- The LLM validation results in `VALIDATION.md`, including the model-disagreement audit of the earlier run, cover the data before the revisions and the predictions of the deleted model. The audit scripts and raw audit outputs are not included in this release.
- No copy of the data before the two revisions or of the removed rows is kept (deleted on 2026-12-04). Only the rows moved to the shared test set exist, under `testsets/shared-test-set/`. The state before the revisions is produced by `three_class_labels.py build` (fixed seed). The current state is produced from scratch by running `three_class_labels.py build` → `prune_surname_first.py` → `make_shared_test_set.py` in that order. Both require the base version the binary base dataset, which is not included in this release.
