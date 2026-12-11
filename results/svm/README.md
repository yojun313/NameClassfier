# Linear SVM: settings and evaluation results

By Minsu Kim. Code in `src/svm/`, scripts in `tools/svm/`.
Hub: https://huggingface.co/yojun313/korean-name-pattern-classification/tree/main/svm

| File | Content |
|---|---|
| `dataset.json` | files and hashes of the dataset splits and the shared test set this model was trained and scored on |
| `model/` | `model.joblib` (vectorizer and classifier), plus `validation.json`, `prepare.json` and `surnames.json` from training (not in Git; published on the Hub) |
| `evaluation/REPORT.md` | evaluation report, written by `tools/evaluation_report.py` |
| `evaluation/<test>-<policy>/` | `metrics.json` and the error lists of one evaluation |
| `evaluation/pcss/summary.json` | run over all PCSS author names: class counts, speed, agreement with the scores PCSS uses now |
| `evaluation/summary.json` | breakdowns by source and stratum, and the binary benchmark |

`<test>` is `shared-test` (the shared test set) or `internal-test` (the internal test split).
`<policy>` is the binary rule: `include` counts classes 1 and 2 as Korean, `exclude` counts class 1
only. The folder layout and the fields of `metrics.json` are the same for all three methods.
Per-name predictions (`predictions.jsonl`, `truth.jsonl`, and every per-name file of the PCSS run)
are kept locally and are not in Git.
