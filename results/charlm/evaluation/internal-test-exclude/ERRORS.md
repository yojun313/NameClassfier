# charlm: test-set errors

Evaluation: `internal-test-exclude`

Reference file: `truth.jsonl`

Decision: a score ≥ 0.5 is the positive (Korean name-pattern) class.

750 of 462,902 names are wrong (0.1620%).

- [All errors](errors.jsonl): 750
- [False negatives](false_negatives.jsonl): 274 (true 1, predicted 0)
- [False positives](false_positives.jsonl): 476 (true 0, predicted 1)
- [Provenance and hashes](errors_summary.json)

Each row keeps the original reference fields, the predicted label and score, the error type, the run ID and the evaluation ID. `benchmark_row_index` counts non-empty records of the reference file from 1. Rows are in the original order; an error is a disagreement in the binary decision.
