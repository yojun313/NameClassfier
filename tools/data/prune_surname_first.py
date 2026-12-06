"""Remove class-2 rows whose surname comes first from a kr3 dataset version, in place.

Class 2 is fixed to "given name(s) + surname" order. A surname-first class-2 row ("Lee Vicki")
has the same shape as a Western name whose first token happens to spell a Korean surname
("Kim Wilson", class 0), so the two labels contradict each other.

Removed:
  R1  synthetic rows with aug_style == surname_given
  R2  Korean-source class-2 rows (K2) whose surname is the first token
  R3  foreign-source class-2 rows (F2) whose surname is the first token

The original files are moved to <version>/<backup>/ before anything is written.

    python tools/data/prune_surname_first.py --version korean-name-patterns
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
RULES = {
    "A2": "R1_class2_synthetic_surname_first",
    "K2": "R2_class2_korean_source_surname_first",
    "F2": "R3_class2_foreign_source_surname_first",
}


def norm(token):
    return "".join(c for c in token.casefold() if "a" <= c <= "z")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def removal_rule(row, surnames):
    """Rule ID if the row is a surname-first class-2 row, else None."""
    if row["pattern_class"] != 2:
        return None
    if row.get("aug_style"):
        return RULES["A2"] if row["aug_style"] == "surname_given" else None
    tokens = [norm(t) for t in row["text"].split()]
    if len(tokens) >= 2 and tokens[0] in surnames and tokens[-1] not in surnames:
        return RULES[row["class_basis"][:2]]
    return None


def filter_file(source, target, surnames, removed_out=None, split=None):
    stats = {
        "rows": 0,
        "labels": Counter(),
        "sources": Counter(),
        "rules": Counter(),
        "removed": Counter(),
    }
    with (
        source.open(encoding="utf-8") as fin,
        target.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if '"pattern_class":2' in line:
                row = json.loads(line)
                rule = removal_rule(row, surnames)
                if rule:
                    stats["removed"][rule] += 1
                    if removed_out:
                        row["excluded_rule"] = rule
                        row["split"] = split
                        removed_out.write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        )
                    continue
            else:
                row = json.loads(line)
            fout.write(line)
            stats["rows"] += 1
            stats["labels"][str(row["pattern_class"])] += 1
            stats["sources"][row["source"]] += 1
            stats["rules"][row["class_basis"]] += 1
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="korean-name-patterns")
    parser.add_argument("--backup", default="original_before_surname_first_removal")
    args = parser.parse_args()

    folder = ROOT / "datasets" / args.version
    backup = folder / args.backup
    if backup.exists():
        raise FileExistsError(f"Already pruned (backup exists): {backup}")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    policy = Path(manifest["label_policy"])
    surnames = {
        k
        for k, v in json.loads(
            (policy / "surnames.json").read_text(encoding="utf-8")
        ).items()
        if v["class2_eligible"]
    }

    files = ["dataset.jsonl", *(f"{s}.jsonl" for s in SPLITS), "by_class/class2.jsonl"]
    (backup / "by_class").mkdir(parents=True)
    for name in files:
        (folder / name).rename(backup / name)
    shutil.copy2(folder / "manifest.json", backup / "manifest.json")
    registry = ROOT / "experiments/datasets" / f"{args.version}.json"
    if registry.is_file():
        shutil.copy2(registry, backup / "experiments_dataset_record.json")

    removed_path = folder / "removed_surname_first.jsonl"
    removed = Counter()
    with removed_path.open("w", encoding="utf-8") as removed_out:
        for split in SPLITS:
            stats = filter_file(
                backup / f"{split}.jsonl",
                folder / f"{split}.jsonl",
                surnames,
                removed_out,
                split,
            )
            removed.update(stats["removed"])
            before = manifest["splits"][split]
            manifest["splits"][split] = {
                "rows": stats["rows"],
                "labels": {k: stats["labels"][k] for k in before["labels"]},
                "sources": {k: stats["sources"][k] for k in before["sources"]},
                "sha256": digest(folder / f"{split}.jsonl"),
            }
            print(split, stats["rows"], dict(stats["removed"]), flush=True)

    merged = filter_file(backup / "dataset.jsonl", folder / "dataset.jsonl", surnames)
    filter_file(
        backup / "by_class/class2.jsonl", folder / "by_class/class2.jsonl", surnames
    )
    if merged["removed"] != removed or merged["rows"] != sum(
        manifest["splits"][s]["rows"] for s in SPLITS
    ):
        raise RuntimeError(
            f"dataset.jsonl and splits disagree: {dict(merged['removed'])} vs {dict(removed)}"
        )

    for rule in list(manifest["rules"]):
        if not rule.startswith("X"):
            manifest["rules"][rule] = merged["rules"][rule]
    manifest["excluded"].update(dict(sorted(removed.items())))
    manifest["merged_rows"] = merged["rows"]
    manifest["merged_sha256"] = digest(folder / "dataset.jsonl")
    manifest["class2_order"] = "given_first"
    manifest["revisions"] = manifest.get("revisions", []) + [
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "tool": "tools/data/prune_surname_first.py",
            "change": "removed class-2 rows whose surname comes first; class 2 is fixed to given-name-first order",
            "removed": dict(sorted(removed.items())),
            "removed_rows_file": removed_path.name,
            "backup": args.backup,
            "previous_merged_rows": json.loads(
                (backup / "manifest.json").read_text(encoding="utf-8")
            )["merged_rows"],
        }
    ]
    write_json(folder / "manifest.json", manifest)

    if registry.is_file():
        record = json.loads(registry.read_text(encoding="utf-8"))
        record["registered_at"] = datetime.now(timezone.utc).isoformat()
        record["manifest_sha256"] = digest(folder / "manifest.json")
        for split in SPLITS:
            record["splits"][split]["sha256"] = manifest["splits"][split]["sha256"]
            record["splits"][split]["rows"] = manifest["splits"][split]["rows"]
        write_json(registry, record)
    print("removed", dict(removed), "rows now", merged["rows"])


if __name__ == "__main__":
    main()
