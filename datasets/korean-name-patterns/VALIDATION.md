# korean-name-patterns label validation

This document records the label validation results and the validation method for the three-class dataset `korean-name-patterns`.

- Validation tool: `tools/audit_labels.py`
- Output location: `datasets/audits/korean-name-patterns/`
- Document updated: 2026-12-04
- LLM used for validation: `codex/gpt-5.6-luna` only (OpenAI-compatible API)

The audit scripts and raw audit outputs are not included in this release. The commands and output paths in sections 4–6 are kept as a record of how the checks were run. They cannot be run from this repository.

> **Note on the 2026-12-04 data revisions**
>
> All validation results in this document (section 3) cover the data before the revisions (4,879,854 rows). After that, 28,822 class 2 rows with the surname first were removed (synthetic `surname + given name` 28,535 / Korean source 259 / foreign source 28), which left 4,851,032 rows and 162,373 class 2 rows. The reason and details are under "Word order of class 2" in [README.md](README.md).
>
> - Rows were only removed. The labels and splits of the remaining rows are unchanged, so the validation results for the remaining rows still hold.
> - Figures that include row counts (total rows, 186,837 A2 rows, 191,195 class 2 rows, the estimated size of `scan`) are values from before the revisions. A2 now has 158,302 rows.
> - `invariants` was run again on the revised data (4,851,032 rows) and found 0 violations on all 8 items. `sample` was not run again.
> - On the same day, 62,365 rows were taken out of the test split to create the shared test set `testsets/shared-test-set` (30,000 rows). The current data has 4,788,667 rows and the test split has 421,232 rows. `invariants` was run again in this state and passed.
> - `disagreements` used the prediction files of the earlier run. That run was trained on the data before the revisions and was deleted on 2026-12-04. The figures in 3.4 and 3.5 are kept as a record only. Once the evaluation of the new run `qwen3-lora` is finished, the command in 4.7 is to be run again with the run ID replaced.

## 1. Conclusion

- Classes 0 and 1 are clean. LLM agreement per rule is 99.5–100%.
- The main type of class 2 is also fine. Agreement on synthetic rows is 98.5%.
- Real errors are concentrated in small rules. About 7% of foreign-source class 2 (F2) are rows that entered by mistake, such as Vietnamese and Indian names. In total rows this is on the order of a few hundred.
- All structure checks passed. There is no leakage between splits, no conflicting label and no overlap with the benchmark.
- The estimated overall agreement weighted by row count is **99.7%**.

The quality is adequate for training. Items worth fixing are collected in section 9.

This conclusion has limits. It rests on the judgment of a single LLM, and the comparison against human-labeled gold data (4.9) has not been done yet.

## 2. What is validated

The labels of this dataset were not assigned by people. They were assigned with rules and dictionaries (`datasets/label_policy/`).

| Class | Meaning | Examples |
|---|---|---|
| 0 | Non-Korean name pattern | Wei Zhang, David Yang |
| 1 | Korean name pattern | Kim Minsoo, Min-soo Kim |
| 2 | Korean surname + Western given name | David Kim, Grace Lee, Daniel Minsoo Kim |

Errors can arise in three places, and each check targets one of them.

| Where the error arises | Check | LLM | Status |
|---|---|---|---|
| Data structure (label values, split separation, benchmark exclusion) | `invariants` | No | Done |
| Dictionaries (Western given names, surname list) | `lexicon` | Yes | Done |
| Rule application: error rate per rule | `sample` | Yes | Done (rerun with the new criteria) |
| Rule application: individual error rows | `disagreements` | Yes | Done (old criteria) |
| Rule application: whole classes | `scan` | Yes | Not run |
| Reliability of the LLM judgment itself | `gold-export`, `gold-score` | score only | Not run |
| Summary | `report` | No | Done |

### Decision on the class 2 definition (2026-12-02)

Names that contain both a Western given name and a Korean given name, such as `Daniel Minsoo Kim`, stay in class 2. The criterion is "class 2 if the given-name part contains a Western given name and the surname is class-2-eligible".

In the first sample audit this type was missing from the criteria given to the LLM, so the LLM mostly judged it as class 1 and agreement on synthetic rows came out at 73%. The figures in section 3 are from a rerun after this definition was added to the criteria. The earlier result was deleted.

As a consequence of this decision, under the exclude policy (score = P(1)), a researcher living in Korea who also lists an English given name is a negative.

## 3. Validation results

### 3.1 Structure check (`invariants`)

All of train, validation and test were checked, with 0 violations on all 8 items. The result is the same for the 4,879,854 rows before the revision and the 4,851,032 rows after it (rerun on 2026-12-04).

| Check | Violations |
|---|---|
| Label value is not 0/1/2 | 0 |
| Name is not normalized | 0 |
| Rule ID and label do not match | 0 |
| Same spelling with different classes | 0 |
| Same spelling in more than one split | 0 |
| Same `group_id` in more than one split | 0 |
| Missing `group_id` | 0 |
| Name overlaps with the binary benchmark | 0 |

### 3.2 Sample audit per rule (`sample`, test split)

Up to 400 rows were drawn per rule and judged by the LLM without seeing the label. 3,224 rows in total, 0 failed responses.

| Rule | Label | Test rows | Sample | Agreement | 95% interval | Assessment |
|---|---|---|---|---|---|---|
| F0 Foreign source | 0 | 276,328 | 400 | 100% | 99.1–100% | Fine |
| K1 Korean source | 1 | 189,156 | 400 | 99.5% | 98.2–99.9% | Fine |
| A2 Synthetic (Western given name + Korean surname) | 2 | 20,166 | 400 | 98.5% | 96.8–99.3% | Fine |
| K2 Korean source + Western given name | 2 | 56 | 56 | 98.2% | 90.6–99.7% | Fine |
| F2 Foreign source + Korean surname + Western given name | 2 | 423 | 400 | 93.4% | 90.6–95.5% | Real errors present |
| F3 Western given name mixed with another given name | 0 | 263 | 263 | 89.7% | 85.5–92.9% | Side effect of the LLM criteria |
| F1 Overlapping surname + Western given name | 0 | 315 | 315 | 79.6% | 74.8–83.7% | Policy difference |

- Estimated agreement weighted by row count: **99.72%**
- 126 mismatched rows (`mismatches.jsonl`)

Cross-table of label and LLM judgment:

| Label | LLM 0 | LLM 1 | LLM 2 | Undecided |
|---|---|---|---|---|
| 0 | 885 | 0 | 91 | 2 |
| 1 | 1 | 397 | 1 | 1 |
| 2 | 23 | 10 | 819 | 4 |

Reading per rule:

- **A2**: 239 of 244 rows of the two-word type (`David Kim`) and 155 of 156 rows of the type with three or more words (`Craig Seungnam Kim`) agreed. The remaining 6 mismatches are cases such as `Seo Donnie`, `Choi Herbert` and `Dave Seok`, where the LLM read a Western given name as Korean. The labels appear to be correct.
- **F2**: the mismatches are names such as `Xuyen Kim`, `Thuan Ro`, `Socheata Lim`, `Kalpeshkumar Baik` and `Siew Pheng Lim`. These are real label errors, caused by Vietnamese, Cambodian and Indian names in the US data that entered the Western given name dictionary.
- **F1**: the LLM judged `Jacob Chang`, `Christian Yang`, `Sarah Hahn` and `Jane Gil` as class 2. Excluding surnames with a low Korean share, such as Chang and Yang, from class 2 eligibility is an intended policy, so these are not errors.
- **F3**: agreement was 99.2% in the first run. After "Western given name + Korean surname is always 2" was added to the criteria, the LLM started to judge Singaporean-style names (`Ri Jin Nicholas SIM`) as 2 as well. This is not a label error. The LLM does not consistently separate "Western + Korean given name" from "Western + Chinese given name". Our rules separate the two by source country.

Distribution of LLM judgments on excluded rows (`excluded_by_policy.jsonl`):

| Rule | Total | Sample | LLM 0 | LLM 1 | LLM 2 | Undecided | Reading |
|---|---|---|---|---|---|---|---|
| X1 | 34 | 34 | 4 | 0 | 30 | 0 | Most could have been labeled class 2 |
| X2 | 26 | 26 | 2 | 0 | 24 | 0 | Most could have been labeled class 2 |
| X3 | 2,429 | 400 | 148 | 218 | 17 | 17 | Split. Exclusion is justified |
| X4 | 130 | 130 | 20 | 19 | 89 | 2 | Majority is class 2 |
| X5 | 410 | 400 | 254 | 16 | 124 | 6 | Split. Exclusion is justified |

### 3.3 Dictionary audit (`lexicon`)

The LLM classified 9,157 dictionary tokens. 0 failed responses.

| Dictionary | Tokens | For review | Share | LLM distribution |
|---|---|---|---|---|
| `western_given` | 7,677 | 1,042 | 13.6% | western 6,611 · other 835 · unknown 202 · both 24 · korean 5 |
| `ambiguous_given` | 141 | 46 | 32.6% | western 50 · other 38 · korean 29 · both 16 · unknown 8 |
| `uncertain_given` | 1,139 | 536 | 47.1% | other 548 · western 536 · unknown 33 · both 12 · korean 10 |
| `surnames` | 200 | 24 | 12.0% | korean 133 · foreign 48 · shared 18 · unknown 1 |

**Western given name dictionary**

- Tokens for review are 13.6% by token count but 2.3% by frequency. They are concentrated in rare tokens.
- The top of the 835 tokens the LLM judged as "another culture" are Spanish-language names such as `guadalupe`, `yesenia`, `esteban` and `lorenzo`. They are not Korean given names, so they do not interfere with the class 2 decision. 3,758 class 2 rows (2.0%) contain one of these tokens.
- The same 835 include Vietnamese names such as `thuan` and `thang`. These are the cause of the real errors in F2.
- The 202 "unknown" tokens are noise: surnames, abbreviations and typos such as `mc`, `johnson`, `jr`, `aj`, `kimchi`, `fouryearold`, `reyes` and `brown`.
- 5 "Korean" tokens: `hy`, `eh`, `myo`, `keyun`, `bun`.
- Only **79 rows** of the 191,195 class 2 rows contain a noise token (unknown + Korean). This is because only names with a frequency of 50 or more were used for synthesis.

**Uncertain dictionary**

- The LLM judged 536 tokens as Western: `rita`, `anita`, `sophia`, `ben`, `isaiah`, `ken`, `nadine` and others.
- The dictionary is too conservative. This is data loss, not label error, and the rows excluded because of it number a few hundred.

**Surname list**

- Class-2-eligible surnames that the LLM judged as non-Korean: `cho`, `an`, `ha`, `so`, `do`, `ki`, `back`, `ra`, `yuk`, `in`, `her`, `ga`, `ro`.
  - Short surnames such as `an`, `ha`, `so` and `do` are common in other countries and overlap with English words, so the point is valid.
  - Judging `cho` (Korean share 0.94) as non-Korean appears to be an LLM mistake.
- Surnames that are not eligible but that the LLM judged as Korean: `ho`, `koh`, `goh`, `choo`, `jong`, `gil`, `cheong`, `bong`, `gam`, `bok`. Their Korean share in the real-people data is below 0.5, so the policy excludes them.

### 3.4 Model disagreement audit (`disagreements`)

Of the 486,707 rows in the `internal-test-include` evaluation of the earlier run, the LLM judged the 701 rows where the model prediction differs from the label.

**This result was produced before the class 2 criterion was added.** The affected range is roughly the 122 rows with label 2 that the model judged as 1.

| Verdict | Rows | Meaning |
|---|---|---|
| `label_supported` | 439 | LLM = label. Model error |
| `model_supported` | 197 | LLM = model. Label error candidate |
| `neither` | 37 | Neither. Label error candidate |
| `undecided` | 28 | LLM withheld judgment |

- Label error candidates: 234 rows (0.048% of the evaluated rows). Rows the model got right were not examined, so this is a lower bound on the error rate.

By label→model direction:

| Label→model | Rows | Label supported | Model supported | Neither | Undecided |
|---|---|---|---|---|---|
| 0→1 | 161 | 76 | 59 | 11 | 15 |
| 0→2 | 78 | 26 | 52 | 0 | 0 |
| 1→0 | 113 | 52 | 48 | 8 | 5 |
| 1→2 | 11 | 0 | 9 | 0 | 2 |
| 2→0 | 216 | 192 | 23 | 1 | 0 |
| 2→1 | 122 | 93 | 6 | 17 | 6 |

Error types seen in the model-supported rows:

- **1→0 (48 rows), transliterated foreign names in the Korean source**: `Joo Wei`, `Lee Bui`, `Nam Misao`, `An Seng Ho Sseu`. These are foreign names in the Korean synthetic data that were written in Hangul and then romanized again. They are not class 1.
- **0→1 (59 rows), Korean names in foreign sources**: `Suyong Jeung` and `Cheol Yim` (US) are Korean names that became 0 because of their source. `Seok Hoe Ji` and `Jun Jin Yeo` (Singapore) are ethnic Chinese names that the LLM read as Korean, and the judgment is debatable.
- **0→2 (52 rows)**: `Cherie Lee` (China), `Mikkel LEE` (Singapore), `Florisa Lee` (US). The string alone does not distinguish them from overseas Koreans. Some have the surname first, such as `Lee Julian` and `Kim Milton` (US).
- **2→0 (23 rows)**: `Kalpeshkumar Baik`, `Cuc Lim`, `Socheata Lim`. Same cause as the F2 errors.
- **1→2 (9 rows)**: `Nonna Park`, `Gael Lee`, `Norael Im`. Western given names in the Korean source that the dictionary missed.

### 3.5 Class 2 performance of the trained model (for reference)

This is not label validation, but it was checked in relation to the class 2 definition. The values are the share of class 2 test rows that the earlier run predicted as 2.

| Type | Rows | Share correct |
|---|---|---|
| Synthetic, two words (`David Kim`) | 12,311 | 97.7% |
| Synthetic, three or more words (`Daniel Minsoo Kim`) | 7,855 | 99.9% |
| Real foreign source, two words | 412 | 89.8% |
| Real foreign source, three or more words | 11 | 81.8% |
| Real Korean source | 56 | 96.4% |

The share is high on synthetic rows but about 90% on real data. The type with three or more words has only 12 rows of real data, so performance on real names is not established.

## 4. Validation method

### 4.1 Preparation

**LLM API settings**: kept in `.env` at the project root. This file is excluded from Git.

```dotenv
CUSTOM_API_URL=https://<host>/v1
CUSTOM_API_MODEL=<model name>
CUSTOM_API_KEY=<key>
```

- The tool sends requests to `<CUSTOM_API_URL>/chat/completions`.
- If the shell has environment variables with the same names, those values take precedence.
- No extra packages are needed. The training uv environment is used as is.

**Working directory**: all commands are run from the project root.

**Prerequisite for the model disagreement audit**: evaluation results of a three-class model must exist. `truth.jsonl` and `predictions.jsonl` in `runs/<run>/evaluation/<evaluation ID>/` are sufficient.

### 4.2 Full sequence

```bash
# 1. Structure check (about 2 minutes)
uv run --locked python tools/audit_labels.py invariants

# 2. Dictionary audit (about 30 minutes)
uv run --locked python tools/audit_labels.py lexicon

# 3. Sample audit per rule (about 13 minutes)
uv run --locked python tools/audit_labels.py sample

# 4. Model disagreement audit (about 3 minutes)
uv run --locked python tools/audit_labels.py disagreements --run <earlier run> --evaluation internal-test-include

# 5. Summary
uv run --locked python tools/audit_labels.py report
```

The steps do not depend on each other. Only `report` has to run last.

### 4.3 Progress, interruption, rerun

Checks that use the LLM show a progress bar.

```text
sample test:  42%|████▏     | 1360/3224 [05:31<07:30, 4.13 items/s, failed=0, requests=34, tokens=198k]
```

- `1360/3224`: items processed / total items
- `05:31<07:30`: elapsed time < estimated remaining time
- `requests`: number of API requests sent
- `failed`: number of items with no valid answer after retries
- `tokens`: cumulative tokens used

Interruption and resume:

- Responses are saved to `cache*.jsonl` in the audit folder as soon as they arrive.
- After Ctrl+C or a stop caused by an error, running the same command again skips the saved responses and requests only the remaining items.
- Rerunning also requests the failed items again, and only those.

**Rerunning after a change to the judging criteria**: the cache still holds answers under the old criteria, so the audit folder is deleted before the run. To keep the earlier result, a new folder is given with `--name`.

```bash
rm -r datasets/audits/korean-name-patterns/sample-test-codex-gpt-5-6-luna
uv run --locked python tools/audit_labels.py sample
```

### 4.4 `invariants` · structure check

Reads all three splits without the LLM and checks the 8 items in 3.1.

- Rule-to-label mapping: K1→1, K2·F2·A2→2, F0·F1·F3→0
- Same-spelling comparison uses `group_key` in `src/qwen3_lora/common.py` (a spelling key with case and similar differences normalized).
- The check passes when the violation count is 0 on every item.

### 4.5 `lexicon` · dictionary audit

The dictionaries determine the labels. Auditing about 9,200 dictionary tokens in place of millions of name rows is an efficient way to find the problem where an error in one token becomes an error in every row that contains it.

| Dictionary | Tokens | Role |
|---|---|---|
| `western_given.json` | 7,677 | A given name containing one is treated as a Western given name |
| `ambiguous_given.json` | 141 | Tokens that read as both Western and Korean |
| `uncertain_given.json` | 1,139 | Tokens with judgment withheld (rows containing them are excluded from the dataset) |
| `surnames.json` | 200 | Korean surnames and their class 2 eligibility |

What the LLM is asked:

- Given-name token: `western` / `korean` / `both` / `other` (another culture) / `unknown`
- Surname: `korean` (mostly Korean) / `shared` (common in Korea and in other countries) / `foreign` (mostly non-Korean) / `unknown`

Criteria for review (`review`):

| Dictionary | Fine | For review |
|---|---|---|
| `western_given` | `western` (`both` is a weak warning) | `korean`, `other`, `unknown` |
| `ambiguous_given` | `both`, `western`, `korean` | `other`, `unknown` |
| `uncertain_given` | `korean`, `other`, `unknown`, `both` | `western` (candidate to move to the Western dictionary) |
| `surnames` (class-2-eligible) | `korean`, `shared` | `foreign`, `unknown` |
| `surnames` (not eligible) | `foreign`, `unknown`, `shared` | `korean` |

- `review.jsonl` lists the tokens for review sorted by frequency. The higher a token is, the more rows it affects.
- `other` in `western_given` contains many Spanish-language names. They do not interfere with the class 2 decision, so the ones to look at are Asian names and `unknown`.

```bash
# Only the 500 most frequent tokens per dictionary
uv run --locked python tools/audit_labels.py lexicon --limit 500

# Specific dictionaries only
uv run --locked python tools/audit_labels.py lexicon --lists surnames ambiguous_given
```

### 4.6 `sample` · sample audit per rule

A random sample is drawn per rule. The LLM judges 0/1/2 **without seeing the data label**, and the judgment is then compared with the label.

- Up to 400 rows per rule ID are drawn at random from the target split (default `test`), with seed 42.
- Sampling is done per rule because of the size differences. In the test split F0 has 276,328 rows and K2 has 56.
- Rows excluded by the policy (X1–X5) are sampled in the same number per rule to look at the distribution of judgments.

| Rule | Label | Contents |
|---|---|---|
| K1 | 1 | Korean source, no Western given name |
| K2 | 2 | Korean source, class-2-eligible surname + Western given name |
| F0 | 0 | Foreign source |
| F1 | 0 | Foreign source, surname shared with China and others + Western given name |
| F2 | 2 | Foreign source, class-2-eligible surname + Western given name |
| F3 | 0 | Foreign source, Western given name mixed with another given name |
| A2 | 2 | Synthetic (Western given name + Korean surname) |
| X1–X5 | None | Rows excluded with judgment withheld |

Criteria given to the LLM (`CLASS_PROMPT` in `tools/audit_labels.py`):

- Judge from the string alone.
- A Chinese or Vietnamese surname + Western given name, as in `David Wang`, is 0.
- A name that mixes a Western given name with Chinese syllables, as in `Eugene Seng Lee`, is 0.
- A Western given name + Korean given name + Korean surname, as in `Daniel Minsoo Kim`, is 2 (added 2026-12-02).
- If no judgment is possible, answer `u` (undecided).

How to read the results:

- **Agreement per rule and 95% interval** (Wilson): a rule with low agreement is a weak rule.
- **Estimated weighted agreement**: the per-rule agreement averaged with the rule's row count in the split as the weight.
- **Table of excluded rows**: if the judgments lean toward one class, the rows could have been labeled without exclusion.
- `mismatches.jsonl`: all rows where the LLM and the label differ.

```bash
uv run --locked python tools/audit_labels.py sample --per-rule 2000
uv run --locked python tools/audit_labels.py sample --split validation
uv run --locked python tools/audit_labels.py sample --no-excluded
```

### 4.7 `disagreements` · model disagreement audit

A row where the trained model answers differently from the label is far more likely to be a label error than a random row. The LLM judges these rows without seeing the label.

- Target: rows in the given evaluation where `predicted_class` (the class with the highest of the three probabilities) differs from `pattern_class`.
- The `-incl` and `-excl` evaluations have the same three-class predictions, so the result is the same whichever is given.
- `label_error_candidates.jsonl`: the `model_supported` and `neither` rows sorted by model confidence, highest first. This is the list for a person to look at.
- Rows the model got right are not examined, so the candidate share is a lower bound on the error rate. The overall error rate is read from `sample`.

```bash
# Only the 200 rows with the highest model confidence
uv run --locked python tools/audit_labels.py disagreements --run <earlier run> --evaluation internal-test-include --limit 200
```

### 4.8 `scan` · whole-class audit

Looks at all names of the given classes, not a sample. The default target is classes 1 and 2.

Classes 1 and 2 have 2,116,009 rows, but most are spelling variants of the same name. The 1.9 million synthetic rows of class 1 are 160,000 names expanded into 12 spellings on average. The default is therefore to look at 1 representative row per name group (`group_id`).

| Rule | Total rows | Audited rows (default) | Method |
|---|---|---|---|
| K1 Korean source | 1,924,814 | 176,787 | 1 row per name |
| A2 Synthetic class 2 | 186,837 | 15,600 | 10 rows per Western given name |
| F2 Foreign-source class 2 | 3,826 | 3,817 | Practically all |
| K2 Korean-source class 2 | 532 | 187 | 1 row per name |
| Total | 2,116,009 | 196,391 | |

```bash
# Default: classes 1 and 2, 1 row per name (about 12 hours, about 30 million tokens)
uv run --locked python tools/audit_labels.py scan

# Check the speed first with 1,000 rows
uv run --locked python tools/audit_labels.py scan --name scan-trial --limit 1000

# All rows (about 5.5 days, about 340 million tokens)
uv run --locked python tools/audit_labels.py scan --per-group 0 --per-group-rule

# Class 2 only
uv run --locked python tools/audit_labels.py scan --classes 2
```

- The run takes long, so it is started under `tmux` or `nohup`. If interrupted, the same command continues from where it stopped.
- Output: `mismatches.jsonl` (rows where the LLM and the label differ), `undecided.jsonl` (rows where the LLM withheld judgment), and agreement per rule and source.

What this scope misses:

- **Korean names that wrongly entered class 0**: class 0 is not examined, so they are not found. This is the side that directly affects recall. `disagreements` catches some of them.
- **Problems specific to a spelling variant**: only 1 row per name is examined, so problems that occur only in a particular spelling (such as syllable-separated spellings) can be missed.

### 4.9 `gold-export`, `gold-score` · comparison against human labels

All other checks rely on LLM judgment. This one scores both the LLM and the data labels against a small set of answers labeled by a person. **It has not been run yet.**

```bash
# 1. Create the labeling sheet (30 rows per rule, 210 rows)
uv run --locked python tools/audit_labels.py gold-export

# 2. In datasets/audits/korean-name-patterns/gold/gold_sheet.csv,
#    enter 0, 1 or 2 in the human_label(0/1/2) column (the memo column is free text)

# 3. Score
uv run --locked python tools/audit_labels.py gold-score
```

- The sheet holds only the names, not the data labels. The answers are stored separately in `gold_key.jsonl`, which is not to be opened during labeling.
- The row order is shuffled, so the rule cannot be guessed.
- Scoring works with a partly filled sheet.
- An existing sheet is not overwritten. `--force` or `--name` creates a new one.
- The CSV is UTF-8 with BOM and opens directly in Excel.

How to read the results:

- `LLM vs human`: reliability of the LLM judgment. If this value is low, the results in section 3 deserve correspondingly less trust.
- `data label vs human`: label accuracy against the human standard. The same number is drawn per rule, so this is closer to an average over rules than to the accuracy of the whole dataset.

### 4.10 `report` · summary

```bash
uv run --locked python tools/audit_labels.py report
```

Collects all audit summaries under `datasets/audits/korean-name-patterns/` into `AUDIT.md`. Running it again after further audits updates the file.

## 5. Output file locations

```text
datasets/audits/korean-name-patterns/
├── AUDIT.md                                  # report output
├── invariants/
│   ├── summary.json
│   └── REPORT.md
├── lexicon-codex-gpt-5-6-luna/
│   ├── summary.json
│   ├── REPORT.md
│   ├── results.jsonl                         # LLM judgment per token
│   ├── review.jsonl                          # tokens for review (by frequency)
│   └── cache_<dictionary>.jsonl              # response cache
├── sample-test-codex-gpt-5-6-luna/
│   ├── summary.json
│   ├── REPORT.md
│   ├── results.jsonl                         # full sample
│   ├── mismatches.jsonl                      # rows where the LLM and the label differ
│   └── cache.jsonl
├── disagreements-<earlier run>-internal-test-include-codex-gpt-5-6-luna/
│   ├── summary.json
│   ├── REPORT.md
│   ├── results.jsonl
│   ├── label_error_candidates.jsonl          # candidate list for a person to look at
│   └── cache.jsonl
├── scan-c12-<model name>/                    # not run
│   ├── summary.json
│   ├── REPORT.md
│   ├── results.jsonl
│   ├── mismatches.jsonl
│   ├── undecided.jsonl
│   └── cache.jsonl
└── gold/                                     # not run
    ├── gold_sheet.csv                        # sheet filled in by a person
    ├── gold_key.jsonl                        # data labels (not opened during labeling)
    ├── summary.json
    └── REPORT.md
```

The model name in a folder name is the LLM model name with every non-alphanumeric character replaced by `-`. It can be set directly with `--name`.

## 6. Common options

These apply to all checks that use the LLM.

| Option | Default | Contents |
|---|---|---|
| `--workers` | 4 | Number of concurrent requests |
| `--batch-size` | 40 | Number of names per request |
| `--retries` | 4 | Number of retries for a failed request or an incomplete response |
| `--timeout` | 300 | Request timeout (seconds) |
| `--model` | value in `.env` | Use a different LLM model |
| `--name` | automatic | Output folder name |
| `--top` | 60 | Number of examples included in the report |
| `--dataset` | `korean-name-patterns` | Dataset version to validate |

### Cross-validation with two LLMs

```bash
uv run --locked python tools/audit_labels.py sample --model <other model>
```

The model name is part of the folder name, so the results do not mix. The same seed is used, so the sample is the same. Rows where both models answer differently from the label are treated as strong error candidates.

## 7. Measured speed and tokens

These values come from the runs so far.

| Check | Items | Requests | Tokens | Duration |
|---|---|---|---|---|
| `lexicon` | 9,157 | 230 | 1,748,157 | about 30 minutes |
| `sample` | 3,224 | 88 | 512,195 | about 13 minutes |
| `disagreements` | 701 | 18 | 149,985 | about 3 minutes |

- Throughput: 4–5 items per second. Raising the concurrent requests from 4 to 8 did not increase it. The server-side throughput appears to be the limit.
- Fixed tokens per request: about 6,600. This part is added by the API proxy.
- Additional tokens per name: about 33 (input 14 + output 19).
- With batches of 40, the total is about 160–200 tokens per name, and about 90% is input.
- A larger `--batch-size` lowers the share of fixed tokens, but more items have to be answered at once and responses can be dropped. The speed and drop rate with batches of 200 were not measured.

Estimates by scope:

| Scope | Items | Duration | Tokens |
|---|---|---|---|
| Classes 1 and 2, 1 row per name (`scan` default) | 196,391 | about 12 hours | about 30 million |
| Classes 1 and 2, all rows | 2,116,009 | about 5.5 days | about 340 million |
| All rows | 4,879,854 | about 12–13 days | about 700–800 million |

Auditing all rows is not recommended. 92% are synthetic rows combined from dictionaries and rules, so the same tokens would be asked about repeatedly, and LLM judgment error alone would produce more items for review than a person can look at.

## 8. Points to keep in mind when interpreting

- **LLM judgment is not ground truth.** Its purpose is to select candidates for review. The LLM also makes mistakes, as when it judged `cho` as a non-Korean surname.
- **Some names have no answer from the string alone.** Neither the LLM nor a person can know whether `Cherie Lee` is of Korean descent. The policy puts it in class 2, and a disagreement with the LLM is not necessarily a label error.
- **The LLM is given the policy definition.** The LLM checks "was the label assigned according to this definition". "Does this definition match reality" (for example, the share of actual Korean descent among `Western given name + Lee` in the US) cannot be known this way and requires real-people data.
- **The result is sensitive to the wording of the criteria.** After one line of definition was added, A2 rose from 73% to 98.5% and F3 fell from 99.2% to 89.7%. Agreement has to be read together with the wording of the criteria.
- **Share of synthetic rows**: about 98% of class 2 is synthetic. A2 agreement reflects the quality of the Western given name dictionary.
- **This is the result of a single LLM.** Until it is cross-validated with another model or compared with a human standard, the figures are provisional.

## 9. Remaining issues and next work

### Known label issues

| Issue | Examples | Scope of impact | Evidence |
|---|---|---|---|
| Names from other cultures (Vietnamese, Indian, etc.) in the Western dictionary | `Xuyen Kim`, `Kalpeshkumar Baik` → 2 | About 7% of F2, a few hundred rows | 3.2, 3.3 |
| 202 noise tokens in the Western dictionary | `johnson`, `jr`, `kimchi` | 79 rows of class 2 | 3.3 |
| Uncertain dictionary is too conservative | `rita`, `sophia`, `ben` | A few hundred excluded rows | 3.3 |
| Transliterated foreign names in the Korean source | `Joo Wei`, `An Seng Ho Sseu` → 1 | 48 rows confirmed in test | 3.4 |
| Korean names in foreign sources | `Suyong Jeung`, `Cheol Yim` → 0 | 59 rows confirmed in test (some are debatable) | 3.4 |
| Western given names missed in the Korean source | `Nonna Park`, `Gael Lee` → 1 | 9 rows confirmed in test | 3.4 |
| Syllable-separated spelling of Western given names | `Sa Mu El Kang` → 1 | About 1,000 rows (estimate) | Found at the labeling stage |
| Class 2 eligibility of short surnames | `an`, `ha`, `so`, `do` | Needs a policy decision | 3.3 |
| Exclusion rules X1, X2, X4 | Most could be labeled class 2 | 190 rows | 3.2 |
| ~~Conflict between surname-first class 2 and class 0~~ | `Lee Vicki` → 2, `Kim Wilson` → 0 | 28,822 rows. **Resolved by the 2026-12-04 removal** | README "Word order of class 2" |

Apart from the last item, the issues are small and do not by themselves justify retraining.

The surname-first class 2 problem did not surface in the LLM audit. Looking at a single row, `Lee Vicki` → 2 is not a wrong label. That names of the same shape also exist in class 0 only becomes visible when classes are compared. The earlier run was trained with this form as class 2 and was deleted after the revision.

### Checks not done

- **Comparison against human labels** (4.9): the only way to measure the reliability of the LLM judgment.
- **Whole-class audit** (4.8): about 12 hours.
- **Rerun of the model disagreement audit with the new criteria**: about 3 minutes. The conclusion is unlikely to change.
- **Rerun of `sample` on the revised data**: not run since the 2026-12-04 removal. `invariants` was run again and passed.
- **Audit of the validation split**: only test was audited.
- **Evaluation against real people**: whether the class 2 definition matches reality requires real data such as the confirmed PCSS list.

### When fixing labels

The principle is to create a new policy and a new dataset version. However, for the 2026-12-04 removal of surname-first class 2 rows, by a project decision the version ID was not changed and this folder was edited directly (`tools/data/prune_surname_first.py`). The dictionaries and rules of the label policy are unchanged.

Rebuilding this version with `tools/data/three_class_labels.py build` gives the state before the removal, because `recipe.json` still contains the `surname + given name` form. After a rebuild, `tools/data/prune_surname_first.py` must be run to match the current state.

Changes to the dictionaries or rules follow the sequence below.

1. Create a new policy that reflects the review results. Moving dictionary tokens, changing thresholds and adding rules belong here.
2. Build a new dataset version with a new recipe.
3. Run the same checks on the new version and compare with the figures in this document.

```bash
uv run --locked python tools/audit_labels.py invariants --dataset <new version>
uv run --locked python tools/audit_labels.py sample --dataset <new version>
```

For creating policies and dataset versions, see `tools/data/three_class_labels.py` and `datasets/label_policy/README.md`. The binary base dataset and the raw sources are not included in this release, so the dataset cannot be rebuilt from this repository alone.

## 10. Change log

| Date | Change |
|---|---|
| 2026-12-01 | Validation tool written. First runs of `invariants`, `lexicon`, `sample` and `disagreements` |
| 2026-12-02 | Decided to keep the `Daniel Minsoo Kim` type in class 2 and stated it in the LLM judging criteria |
| 2026-12-02 | Reran `sample` with the new criteria and deleted the earlier result. Weighted agreement 98.6% → 99.7% |
| 2026-12-02 | Added the mid-response API disconnect error (`IncompleteRead`) to the retry conditions |
| 2026-12-02 | Added the whole-class audit `scan` (not run) |
| 2026-12-04 | Removed 28,822 surname-first rows from class 2. Stated that the validation results in this document cover the data before the removal |
| 2026-12-04 | Separated the shared test set from the test split. Deleted the earlier run |
