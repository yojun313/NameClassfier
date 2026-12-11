# Qwen3-0.6B-Base + LoRA: training record and evaluation results

LoRA (rank 16) and a 3-class head on Qwen3-0.6B-Base, trained on `korean-name-patterns`.
Hub: https://huggingface.co/yojun313/korean-name-pattern-classification/tree/main/qwen3_lora

| File | Content |
|---|---|
| `dataset.json` | files and hashes of the dataset splits and the shared test set this model was trained and scored on |
| `training_metrics.json` | final training and validation metrics |
| `environment.json` | hardware and package versions |
| `model/trainer_state.json` | per-step training log (not in Git) |
| `model/` | `final/`: LoRA adapter, classification head and tokenizer (not in Git; published on the Hub) |
| `evaluation/REPORT.md` | evaluation report, written by `tools/evaluation_report.py` |
| `evaluation/<test>-<policy>/` | `metrics.json` and the error lists of one evaluation |
| `evaluation/pcss/summary.json` | run over all PCSS author names: class counts, speed, agreement with the scores PCSS uses now |

`<test>` is `shared-test` (the shared test set) or `internal-test` (the internal test split).
`<policy>` is the binary rule: `include` counts classes 1 and 2 as Korean, `exclude` counts class 1
only. The folder layout and the fields of `metrics.json` are the same for all three methods.
Per-name predictions (`predictions.jsonl`, `truth.jsonl`, and every per-name file of the PCSS run)
are kept locally and are not in Git.
