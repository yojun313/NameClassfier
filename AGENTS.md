# Working rules for this repository

- Everything in the repository is written in English: code, comments, documentation, commit messages.
- Code, tools and results are grouped by method: `src/<method>/`, `tools/<method>/`, `results/<method>/`.
  The methods are `qwen3_lora`, `charlm` and `svm`.
- The released results are under `results/`. Do not overwrite them. A new training
  run writes to a new folder (for example `runs/<name>/`), never into `results/qwen3_lora/`.
- The owner starts GPU training and GPU evaluation himself. Do not launch either unless asked.
- Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname. Labels come from
  `tools/data/three_class_labels.py` and the dictionaries in `datasets/label_policy/`, never
  from a model. A change to the rules or thresholds means a new policy ID and a new dataset version.
- Binary decisions are derived from the class probabilities: include = P(1) + P(2), exclude = P(1),
  threshold 0.5.
- The shared test set is `testsets/shared-test-set/test.jsonl`. Nothing in it may appear in a training
  or validation split, by name or by name group. Do not edit the file; a corrected test set is a new
  version (`a new test set`).
- Datasets, model weights and per-name predictions stay out of Git (see `.gitignore`). Code,
  settings, manifests, metrics and documentation are tracked.
- `.trash/` holds everything removed during the release cleanup. It is ignored by Git and can be
  deleted once nothing in it is needed.
