# shared-test-set: three-class shared test set

A test set for comparing models and methods on the same basis. None of its names appear in the train, validation or internal test split of `korean-name-patterns`.

- File: `test.jsonl` (30,000 rows, 10,000 per class)
- Created: 2026-12-04 with `tools/data/make_shared_test_set.py`, seed 42
- Labels: rules and dictionaries of `datasets/label_policy`. The labels were not assigned by people.
- The existing binary benchmark `testsets/binary-benchmark.jsonl` (30,550 rows) is unchanged and shares no names with this file.

## Classes

| Class | Meaning | Rows | Examples |
|---|---|---:|---|
| 0 | Non-Korean name pattern | 10,000 | Wei Zhang, Kim Wilson |
| 1 | Korean name pattern | 10,000 | Kim Minsoo, Min-soo Kim |
| 2 | Western given name + Korean surname (given name first, surname last) | 10,000 | David Kim, Daniel Minsoo Kim |

## Fields

| Field | Contents |
|---|---|
| `name`, `text` | Name string (both fields hold the same value) |
| `label3`, `pattern_class` | Three-class label 0/1/2 (both fields hold the same value) |
| `label_include` | Binary label under the include policy: 1 for classes 1 and 2 |
| `label_exclude` | Binary label under the exclude policy: 1 for class 1 |
| `stratum` | Sampling stratum (table below) |
| `class_basis` | ID of the rule that assigned the label |
| `source`, `country`, `is_synthetic` | Source, country, synthetic flag |
| `group_id` | ID of the name group, which ties together spelling variants of the same name |
| `aug_style`, `aug_given`, `aug_surname` | Combination form and components of synthetic class 2 rows |

A binary model can use `name` with `label_include` or `label_exclude`. A three-class model can use `text` with `pattern_class`. When comparing results, state which label field was used.

## Composition

| `stratum` | Class | Rows | Contents |
|---|---:|---:|---|
| `class0_real_person` | 0 | 5,000 | Real people (Wikidata 3,466, sports rosters 1,534) |
| `class0_generated_source` | 0 | 5,000 | NVIDIA public synthetic persona data |
| `class1_real_person` | 1 | 1,205 | Real people (Wikidata) |
| `class1_generated_source` | 1 | 8,795 | Romanized spellings of synthetic Korean names |
| `class2_from_sources` | 2 | 224 | Rows found in the existing sources by rule (11 rows are real people) |
| `class2_synthetic_combination` | 2 | 9,776 | Synthetic rows combining a Western given name with a Korean surname |

- Real-people rows number 6,216 (20.7%). This share was sampled higher than in the original data (7.8%).
- Real-people rows and `class2_from_sources` rows were taken up to half of what was in the original test split. The other half remains in the internal test split.
- Class 2 has 5,485 two-word rows and 4,515 three-word rows. The combination forms are `given name + surname` 4,903 / `given name + Korean given name + surname` 2,397 / `given name + initial + surname` 1,354 / `Korean given name + given name + surname` 761 / `given name + uppercase surname` 361.
- There are 14,415 name groups. At most 3 spelling variants of one name were included.

## Separation from the training data

- Rows were drawn from the original test split of `korean-name-patterns` by name group (`group_id`) and moved here. The original test split shares no groups with train or validation, so neither does this file.
- The other 32,365 spellings of the drawn groups were also removed from the internal test split. These rows are in `held_out_variants.jsonl` and are not used for training or evaluation.
- Synthetic class 2 rows were drawn by row. 7,311 other synthetic rows that use the same Western given names remain in the internal test split. The same Western given names do not appear in train or validation.
- Checked: 0 shared names and 0 shared groups with train, validation and the internal test split. 0 shared names with the existing `testsets/binary-benchmark.jsonl`.

If you train on other data, you must remove the names in this file and in `held_out_variants.jsonl` from the training data yourself. In particular, the binary base dataset and `korean-name-patterns` as it was before 2026-12-04 contain these names, so models trained on that data (such as `v003_all_try01`) cannot be evaluated fairly on this test set. Neither of those is included in this release.

## Evaluation commands

For the three-class model trained on `korean-name-patterns`:

```bash
uv run python src/qwen3_lora/evaluate.py --model-dir results/qwen3_lora/model/final --test-file testsets/shared-test-set/test.jsonl --output-dir <output dir> --policy include
```

Run it again with `--policy exclude` and a different output directory for the exclude policy. The stored results in `results/qwen3_lora/evaluation/` are `shared-test-include` and `shared-test-exclude`, and each folder contains the error files. The model is also available on Hugging Face as `yojun313/korean-name-pattern-qwen3-0.6b`.

Quick check:

```bash
uv run python predict.py --eval testsets/shared-test-set/test.jsonl
```

## Limitations

- The labels are rule-based. They were assigned with the same rules as the training data, so parts where the rules are wrong do not show up on this test set. The label validation results are in `datasets/korean-name-patterns/VALIDATION.md`.
- 79.3% is synthetic. In class 2, 97.8% is synthetic combinations. The test set does not show performance on names of real overseas Koreans.
- The distribution is the same as the training data. The rows come from the same sources and the same generation method, so scores come out high. Performance on real people should be checked with `testsets/binary-benchmark.jsonl` or separate data.
- The class ratio differs from reality. Each class was set to 10,000 rows, so precision is not the value in a real deployment.
- There are no surname-first class 2 spellings (`Lee Vicki`). They were excluded by the data policy.

## Files

| File | Contents |
|---|---|
| `test.jsonl` | Shared test set, 30,000 rows |
| `held_out_variants.jsonl` | 32,365 other spellings of the test set names. Use it together with `test.jsonl` when excluding names from training. |
| `manifest.json` | Hashes, composition statistics, generation settings |
