"""Validate independent pattern labels and make reproducible grouped splits."""

import argparse
import random
from collections import Counter
from pathlib import Path

from common import read_labeled_records, sha256_file, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/pattern_splits")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--score-field", default="pattern_score")
    parser.add_argument(
        "--skip-missing-scores",
        action="store_true",
        help="Exclude null labels; invalid non-null labels still raise errors",
    )
    parser.add_argument(
        "--conflict-policy",
        choices=["error", "exclude"],
        default="error",
        help="How to handle inconsistent labels in one normalized group",
    )
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (
        0 < args.validation_ratio < 1
        and 0 < args.test_ratio < 1
        and args.validation_ratio + args.test_ratio < 1
    ):
        parser.error("Ratios must be positive and their sum must be less than 1")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    source_stats = {}
    rows = read_labeled_records(
        args.input,
        text_field=args.text_field,
        score_field=args.score_field,
        skip_missing_scores=args.skip_missing_scores,
        stats=source_stats,
    )
    groups = {}
    conflicts = set()
    for row in rows:
        key = row["group_id"]
        if (
            key in groups
            and abs(groups[key]["pattern_score"] - row["pattern_score"]) > 1e-8
        ):
            if args.conflict_policy == "error":
                raise ValueError(
                    f"Conflicting pattern labels in group {key}; adjudicate or use --conflict-policy exclude"
                )
            conflicts.add(key)
        groups.setdefault(key, row)
    excluded_rows = [row for row in rows if row["group_id"] in conflicts]
    for key in conflicts:
        del groups[key]
    keys = sorted(groups)
    if len(keys) < 10:
        raise ValueError("At least 10 unique labeled pattern groups are required")
    random.Random(args.seed).shuffle(keys)
    nv = max(1, int(len(keys) * args.validation_ratio))
    nt = max(1, int(len(keys) * args.test_ratio))
    if nv + nt >= len(keys):
        raise ValueError("Ratios leave no training groups")
    splits = {
        "validation": keys[:nv],
        "test": keys[nv : nv + nt],
        "train": keys[nv + nt :],
    }
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "korean_linguistic_name_pattern",
        "seed": args.seed,
        "source_path": str(Path(args.input).resolve()),
        "source_sha256": sha256_file(args.input),
        **source_stats,
        "source_fields": {"text": args.text_field, "label": args.score_field},
        "labeled_rows": len(rows),
        "conflict_policy": args.conflict_policy,
        "conflicting_groups_excluded": len(conflicts),
        "conflicting_rows_excluded": len(excluded_rows),
        "unique_groups": len(keys),
        "duplicates_removed": len(rows) - len(excluded_rows) - len(keys),
        "splits": {},
    }
    if excluded_rows:
        write_jsonl(output / "conflicts.jsonl", excluded_rows)
    for name, selected in splits.items():
        split_rows = [groups[key] for key in selected]
        write_jsonl(output / f"{name}.jsonl", split_rows)
        bins = Counter(
            "low"
            if r["pattern_score"] <= 0.1
            else "high"
            if r["pattern_score"] >= 0.9
            else "middle"
            for r in split_rows
        )
        report["splits"][name] = {
            "rows": len(split_rows),
            "score_bins": dict(bins),
            "sha256": sha256_file(output / f"{name}.jsonl"),
        }
    write_json(output / "manifest.json", report)
    print(report)


if __name__ == "__main__":
    main()
