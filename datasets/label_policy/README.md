# Three-class label policy

Generated and used by `tools/data/three_class_labels.py`. Labels are assigned from the source class and dictionary rules. No model is used.

| Class | Meaning | Examples |
|---|---|---|
| 0 | Non-Korean name pattern | John Smith, Wang Wei, Kang Jihong(CN) |
| 1 | Korean name pattern | Kim Minsoo, Min-jun Park |
| 2 | Korean surname + Western given name | David Kim, Jennifer Park, David Minsu Kim |

## Policy files

| File | Contents |
|---|---|
| policy.json | Thresholds and country groups |
| surnames.json | For each romanized Korean surname: Korean and foreign counts in the real-people sources, `korean_share`, `class2_eligible` |
| western_given.json | Western given name dictionary (based on given-name frequencies in the US, GB, CA, AU, NZ and IE sources) |
| ambiguous_given.json | Spellings used both as Western and as Korean given names (Anna, Ian, etc.). Treated the same as Korean given names |
| uncertain_given.json | Spellings that appear in the Western sources but could not be confirmed as Western. Rows where they occur with a Korean surname are excluded from training |
| korean_given.json | Korean given name and syllable dictionary (romanized Hangul names + real Korean sources) |
| surname_spellings.json | Romanized spellings of each Korean surname, written by hand (한: Han, Hahn). Used by `tools/data/add_korean_coverage.py` |
| syllable_spellings.json | Common spellings of given-name syllables with weights, written by hand (영: young 55, yeong 25, yung 10, yong 10). Used by the same tool |

## Surname scope

A surname is class-2-eligible if its Korean share among surname-position tokens in the real-people sources (Wikidata + sports), `(Korean+0.5)/(Korean+foreign+1)`, is 0.5 or higher.
Lee (0.79) is included. Yang, Chang, Ma, Yi, Jin, Yu, Ji and others are excluded. Surnames close to the boundary are Lim (0.51), Song (0.55), Yeo (0.56) and Chung (0.57).

## Rules

The surname position is taken from source metadata (`order` for Wikidata and the Korean romanization augmentation, the uppercase surname for the sports sources, the last token otherwise).

| Rule | Condition | Result |
|---|---|---|
| K1 | Korean source, no Western given name in the given-name part. Includes syllable-separated spellings (Da-ni-el, Sa Mu El) | 1 |
| K2 | Korean source, eligible surname + Western given name | 2 |
| F2 | Foreign source, eligible surname + Western given name. For East Asian country sources, only when the whole given-name part is Western | 2 |
| F1 | Foreign source, Korean surname that is not eligible (Yang, etc.) + Western given name | 0 |
| F3 | Foreign source, Western given name + another given name that is not Korean (Eugene Seng Lee) | 0 |
| F0 | Any other foreign source row | 0 |
| A2 | Augmentation: Western given name × eligible surname | 2 |
| A1 | Augmentation: a Korean name in another spelling or with initials, no Western given name in it (`tools/data/add_korean_coverage.py`) | 1 |
| X1·X2 | Korean source, Western given name, but the surname is unknown or not eligible | Excluded |
| X3 | Foreign source outside East Asia, Korean surname + Korean given name (Myung Kim in the US) | Excluded |
| X4·X5 | Uncertain given-name spelling | Excluded |

Excluded rows are kept with their reason in `excluded_by_policy.jsonl` of the dataset version.

## Commands

```bash
uv run --locked python tools/data/three_class_labels.py policy --output datasets/label_policy_new
uv run --locked python tools/data/three_class_labels.py stats --recipe datasets/korean-name-patterns/recipe.json
uv run --locked python tools/data/three_class_labels.py build --recipe datasets/korean-name-patterns/recipe.json
```

Policies and dataset versions are not overwritten. A change to a rule or threshold requires a new policy ID and a new dataset version.

The binary base dataset and the raw sources are not included in this release, so these commands cannot rebuild the policy or the dataset from this repository alone.

## Decision log

- 2026-12-02: Names that contain both a Western given name and a Korean given name (`Daniel Minsoo Kim`, `Minsoo Daniel Kim`) stay in class 2. In label validation the LLM mostly judged this type as class 1 (34% agreement on synthetic rows with three or more words), but the criterion "class 2 if the given-name part contains a Western given name and the surname is class-2-eligible" is applied as is. The same definition was added to the LLM judging criteria of the validation script (not included in this release). The validation result from before this change (the `sample` audit on the test split with `codex/gpt-5.6-luna`) was judged without this definition.
- 2026-12-04: Class 2 contains only spellings with the given name first and the surname last. This matches the assumption that the input is in `given name + surname` order. Surname-first class 2 names (`Lee Vicki`) have the same shape as foreign-source names such as `Kim Wilson` (last word is the surname, class 0), so the labels conflicted. The 28,822 affected rows were removed from `korean-name-patterns`: 28,535 synthetic rows of the `surname_given` form (R1), 259 Korean-source K2 rows with the surname first (R2), and 28 foreign-source F2 rows with the surname first (R3). They were excluded, not moved to class 0. Class 1 keeps both word orders. By a project decision, no new version was created and `korean-name-patterns` was edited directly (`tools/data/prune_surname_first.py`). The dictionaries and rule files in this policy folder were not changed. As a result, running only `three_class_labels.py build` produces the state before the removal, and the prune tool must be run afterwards. In the next policy (a new policy), `surname_given` will be dropped from the synthetic forms and a surname-position condition will be added to rules K2 and F2.
