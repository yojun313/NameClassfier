# Final model: training record and evaluation results

The released model: Qwen3-0.6B-Base + LoRA (rank 16) + 3-class head, trained on `korean-name-patterns`.

| File | Content |
|---|---|
| `config.json` | training settings |
| `run.json` | timeline of training and evaluation, with the commands as they were run |
| `environment.json` | hardware and package versions |
| `training_metrics.json` | final training and validation metrics |
| `dataset.json`, `dataset_manifest.json` | the dataset files and hashes the run was trained on |
| `model/final/` | LoRA adapter, classification head and tokenizer (not in Git; published on the Hub) |
| `model/trainer_state.json` | per-step training log |
| `evaluation/REPORT.md` | evaluation report |
| `evaluation/<id>/` | metrics, error lists and summaries of one evaluation |

Evaluation IDs: `shared-test-*` is the shared test set, `internal-test-*` is the internal
test split. The suffix is the binary policy: `incl` scores P(1) + P(2), `excl` scores P(1).

`run.json` records commands from the experiment manager that was used during development. That
script and the per-run source snapshot it refers to (`source/`) are not part of this release; the
equivalent direct commands are in the top-level README. Per-name predictions and logs are kept
locally and are not in Git.
