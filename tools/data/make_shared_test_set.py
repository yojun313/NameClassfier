"""Carve a class-balanced 3-class common test set out of a kr3 dataset version's test split.

The selected rows leave the dataset version, so nothing in the common test set is in train,
validation or the internal test split. Selection is by name group (`group_id`):

- Base rows: a group is picked whole. Up to --per-group of its spellings go to the common test
  set; its other spellings are dropped from the internal test split and kept in
  held_out_variants.jsonl, so no spelling of a common-test name stays in the dataset.
- Synthetic class-2 rows (A2): rows are sampled individually. Their group is the Western given
  name, which already never appears in train or validation.

    python tools/data/make_shared_test_set.py --version korean-name-patterns --id shared-test-set
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")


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


def dump(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def stratum(row):
    if row.get("aug_style"):
        return "class2_synthetic_combination"
    kind = "generated_source" if row["is_synthetic"] else "real_person"
    if row["pattern_class"] == 2:
        return "class2_from_sources"
    return f"class{row['pattern_class']}_{kind}"


def pick_groups(rows, name, target, per_group, rng, taken_groups):
    """Pick whole groups until `target` rows of this stratum are taken."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if stratum(row) == name and row["group_id"] not in taken_groups:
            groups[row["group_id"]].append(index)
    order = sorted(groups)
    rng.shuffle(order)
    picked = []
    for group in order:
        if len(picked) >= target:
            break
        members = groups[group][:]
        rng.shuffle(members)
        picked += members[: min(per_group, target - len(picked))]
        taken_groups.add(group)
    return picked


def rewrite(path, drop):
    """Rewrite a JSONL file without the rows whose text is in `drop`; return (rows, stats)."""
    temporary = path.with_suffix(".jsonl.tmp")
    labels, sources, rules, rows = Counter(), Counter(), Counter(), 0
    with (
        path.open(encoding="utf-8") as fin,
        temporary.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            row = json.loads(line)
            if row["text"] in drop:
                continue
            fout.write(line)
            rows += 1
            labels[str(row["pattern_class"])] += 1
            sources[row["source"]] += 1
            rules[row["class_basis"]] += 1
    temporary.replace(path)
    return rows, labels, sources, rules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="korean-name-patterns")
    parser.add_argument("--id", default="shared-test-set")
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    folder = ROOT / "datasets" / args.version
    target_dir = ROOT / "testsets" / args.id
    if target_dir.exists():
        raise FileExistsError(f"Common test set already exists: {target_dir}")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in (folder / "test.jsonl").open(encoding="utf-8")]
    available = Counter(stratum(row) for row in rows)
    half = args.per_class // 2

    # Real-person rows and source-derived class-2 rows are scarce: take at most half of them,
    # so the internal test split keeps the other half.
    targets = {
        "class0_real_person": min(half, available["class0_real_person"] // 2),
        "class1_real_person": min(half, available["class1_real_person"] // 2),
        "class2_from_sources": min(half, available["class2_from_sources"] // 2),
    }
    taken_groups, picked = set(), {}
    for name in targets:
        picked[name] = pick_groups(
            rows, name, targets[name], args.per_group, rng, taken_groups
        )
    for cls in (0, 1):
        name = f"class{cls}_generated_source"
        picked[name] = pick_groups(
            rows,
            name,
            args.per_class - len(picked[f"class{cls}_real_person"]),
            args.per_group,
            rng,
            taken_groups,
        )
    synthetic = [i for i, row in enumerate(rows) if row.get("aug_style")]
    if any(rows[i]["group_id"] in taken_groups for i in synthetic):
        raise RuntimeError("A synthetic class-2 group overlaps a base group")
    rng.shuffle(synthetic)
    picked["class2_synthetic_combination"] = synthetic[
        : args.per_class - len(picked["class2_from_sources"])
    ]

    chosen = {i: name for name, indexes in picked.items() for i in indexes}
    common, held_out = [], []
    for index, row in enumerate(rows):
        if index in chosen:
            common.append(
                {
                    "name": row["text"],
                    "label3": row["pattern_class"],
                    "label_include": int(row["pattern_class"] in (1, 2)),
                    "label_exclude": int(row["pattern_class"] == 1),
                    "stratum": chosen[index],
                    **row,
                }
            )
        elif row["group_id"] in taken_groups and not row.get("aug_style"):
            held_out.append(row)
    rng.shuffle(common)
    drop = {row["text"] for row in common} | {row["text"] for row in held_out}
    if len(drop) != len(common) + len(held_out):
        raise RuntimeError("Duplicate text inside the test split")

    target_dir.mkdir(parents=True)
    with (target_dir / "test.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(dump(row) for row in common)
    with (target_dir / "held_out_variants.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(dump(row) for row in held_out)

    # Remove the rows from the dataset version.
    rows_now, labels, sources, _ = rewrite(folder / "test.jsonl", drop)
    before = manifest["splits"]["test"]
    manifest["splits"]["test"] = {
        "rows": rows_now,
        "labels": {k: labels[k] for k in before["labels"]},
        "sources": {k: sources[k] for k in before["sources"]},
        "sha256": digest(folder / "test.jsonl"),
    }
    merged_rows, _, _, rules = rewrite(folder / "dataset.jsonl", drop)
    for cls in (0, 1, 2):
        rewrite(folder / f"by_class/class{cls}.jsonl", drop)
    if merged_rows != sum(manifest["splits"][s]["rows"] for s in SPLITS):
        raise RuntimeError("dataset.jsonl and splits disagree")
    for rule in list(manifest["rules"]):
        if not rule.startswith("X"):
            manifest["rules"][rule] = rules[rule]

    record = {
        "id": args.id,
        "path": str((target_dir / "test.jsonl").resolve()),
        "sha256": digest(target_dir / "test.jsonl"),
        "rows": len(common),
        "text_field": "text",
        "label_field": "pattern_class",
    }
    manifest["benchmarks"] = manifest.get("benchmarks", []) + [record]
    manifest["excluded"]["C_common_test_rows"] = len(common)
    manifest["excluded"]["C_common_test_other_spellings"] = len(held_out)
    manifest["merged_rows"] = merged_rows
    manifest["merged_sha256"] = digest(folder / "dataset.jsonl")
    manifest.setdefault("revisions", []).append(
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "tool": "tools/data/make_shared_test_set.py",
            "change": f"moved {len(common)} test rows to the common test set {args.id}; "
            f"dropped {len(held_out)} other spellings of the same names from the test split",
            "common_test": record,
        }
    )
    write_json(folder / "manifest.json", manifest)

    by = lambda key: dict(sorted(Counter(str(key(row)) for row in common).items()))
    write_json(
        target_dir / "manifest.json",
        {
            **record,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tool": "tools/data/make_shared_test_set.py",
            "seed": args.seed,
            "per_class": args.per_class,
            "per_group": args.per_group,
            "source_version": args.version,
            "source_split": "test",
            "label_policy": manifest["label_policy"],
            "classes": manifest["classes"],
            "by_class": by(lambda r: r["pattern_class"]),
            "by_stratum": by(lambda r: r["stratum"]),
            "by_rule": by(lambda r: r["class_basis"]),
            "by_source": by(lambda r: r["source"]),
            "real_person_rows": sum(not row["is_synthetic"] for row in common),
            "name_groups": len({row["group_id"] for row in common}),
            "held_out_variants": {
                "file": "held_out_variants.jsonl",
                "rows": len(held_out),
                "sha256": digest(target_dir / "held_out_variants.jsonl"),
            },
        },
    )

    registry = ROOT / "experiments/datasets" / f"{args.version}.json"
    if registry.is_file():
        entry = json.loads(registry.read_text(encoding="utf-8"))
        entry["registered_at"] = datetime.now(timezone.utc).isoformat()
        entry["manifest_sha256"] = digest(folder / "manifest.json")
        entry["splits"]["test"].update(
            sha256=manifest["splits"]["test"]["sha256"], rows=rows_now
        )
        write_json(registry, entry)
    print(
        json.dumps(
            {
                "common": len(common),
                "held_out": len(held_out),
                "test_rows": rows_now,
                "strata": {k: len(v) for k, v in picked.items()},
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
