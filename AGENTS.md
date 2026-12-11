# Working rules for this repository

- Everything in the repository is written in English: code, comments, documentation, commit messages.
- Code, tools and results are grouped by method: `src/<method>/`, `tools/<method>/`, `results/<method>/`.
  The methods are `qwen3_lora`, `charlm` and `svm`.
- `main` holds one dataset and one model per method: the latest and best. Improvements replace
  what is there; there are no version folders. The state before a replacement is kept on a branch
  (`release-2026-12-10` is the first release).
- A new training run writes to `runs/<method>/`. `results/<method>/` is replaced only after the new
  run has been evaluated and is better.
- All three methods save a run in the same layout: `model/` for the trained model and
  `evaluation/<test>-<policy>/` (`shared-test` or `internal-test`, `include` or `exclude`) with
  `metrics.json`, `predictions.jsonl` and `truth.jsonl`. The Qwen evaluation defines the format;
  `src/evaluation_output.py` writes it for the other two.
- A replacement is complete only when the Hub and the documents follow: `tools/hf_release.py upload`
  (one Hub repo, `yojun313/korean-name-pattern-classification`, with one folder per method and the
  latest models only), `tools/evaluation_report.py`, and the numbers in
  the README, the paper, the slides, the scripts and the Q&A.
- The owner starts GPU training and GPU evaluation himself. Do not launch either unless asked.
- Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname. Labels come from
  `tools/data/three_class_labels.py` and the dictionaries in `datasets/label_policy/`, never
  from a model. A change to the rules or thresholds is
  documented in `datasets/label_policy/README.md` and recorded in the dataset manifest.
- Binary decisions are derived from the class probabilities: include = P(1) + P(2), exclude = P(1),
  threshold 0.5.
- The shared test set is `testsets/shared-test-set/test.jsonl`. Nothing in it may appear in a training
  or validation split, by name or by name group. Do not edit the file
  while models trained against it are the released ones.
- Datasets, model weights and per-name predictions stay out of Git (see `.gitignore`). Code,
  settings, manifests, metrics and documentation are tracked.
- `.trash/` holds everything removed during the release cleanup. It is ignored by Git and can be
  deleted once nothing in it is needed.
