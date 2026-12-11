"""Add Korean-name spellings the base data does not cover, in place.

The base class-1 rows spell every synthetic Korean name by the Revised Romanization only
("Gwangsu Go"), with two spellings per surname and no initials. Real author lists also contain
older and personal spellings ("Kwangsoo Koh"), rare surname spellings ("Namkoong", "Bahk", "Rhim")
and initials ("S. W. Park"). This tool adds such rows to train, validation and test:

  respelled       an existing Korean name, new surname and given-name spelling        class 1
  rare_surname    a new name composed for a surname spelling that is still rare       class 1
  initials        given name reduced to initials, Korean-dominant surnames only       class 1
  western_given   Western given name + a new, distinctly Korean surname spelling      class 2

Rules
- A respelled row keeps the name group and the split of the Korean name it comes from.
- Names in the shared test set (and their held-out spellings) are never used.
- A new row is dropped if its text already exists, or if it matches, ignoring case, punctuation
  and word order, a row of another class, a shared-test row or a binary-benchmark name.
- Rows added by this tool carry `coverage_style`. Running the tool again removes them first, so
  the result does not depend on how often it was run.

    uv run python tools/data/add_korean_coverage.py --dry-run
    uv run python tools/data/add_korean_coverage.py
"""

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
SOURCE = "aug_korean_coverage"
CLASS2_SOURCE = "aug_western_given_korean_surname"
TOOL = "tools/data/add_korean_coverage.py"

ONSETS = "g kk n d tt r m b pp s ss  j jj ch k t p h".split(" ")
VOWELS = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
CODAS = " k k k n n n t l k m l l l p l m p p t t ng t t k t p t".split(" ")
COMPOUND = ("남궁", "제갈", "선우", "황보", "사공", "독고", "서문", "동방")

SETTINGS = {
    "seed": 42,
    "respelled_per_name": 2,
    "min_rows_per_surname_spelling": 600,
    "rows_per_composed_name": 2,
    "initial_rows": 60000,
    "class2_rows_per_spelling": 120,
    "min_given_syllable_count": 30,
    # A surname spelling seen this often on class-0 names is shared with other naming cultures.
    "shared_surname_foreign_count": 50,
    "distinct_surname_max_foreign_count": 4,
    "single_initial_min_korean_share": 0.9,
    "given_first_share": 0.75,
    "spelling_weight_floor": 30,
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def exact_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def letters(token):
    return "".join(c for c in token.casefold() if "a" <= c <= "z")


def loose_key(text):
    """Same for two names that differ only in case, punctuation, spacing inside tokens or order."""
    tokens = [
        letters(t) for t in re.split(r"[\s\-.]+", unicodedata.normalize("NFKC", text))
    ]
    return " ".join(sorted(t for t in tokens if t))


def romanize(syllable):
    """Revised Romanization of one Hangul syllable, without sound changes across syllables."""
    code = ord(syllable) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return ONSETS[code // 588] + VOWELS[code % 588 // 28] + CODAS[code % 28]


def split_name(name):
    """(surname, given syllables) of a Hangul name."""
    for s in COMPOUND:
        if name.startswith(s) and len(name) > len(s):
            return s, name[len(s) :]
    return name[0], name[1:]


def weighted(rng, table):
    keys = sorted(table)
    return rng.choices(keys, [table[k] for k in keys])[0]


class Speller:
    def __init__(self, syllables):
        self.table = syllables

    def syllable(self, s, rng):
        """One spelling of a given-name syllable: a listed variant, or RR with common swaps."""
        if s in self.table:
            return weighted(rng, self.table[s])
        rr = romanize(s)
        if rr is None:
            return None
        if rng.random() < 0.5:
            return rr
        swaps = [
            (r"^g", "k"),
            (r"yeo", "yu"),
            (r"(?<!y)eo", "u"),
            (r"(?<![aeo])u(?![ei])", "oo"),
            (r"i$", "ee"),
            (r"^r", "l"),
            (r"ae", "ai"),
        ]
        possible = [(p, r) for p, r in swaps if re.search(p, rr)]
        if not possible:
            return rr
        p, r = rng.choice(possible)
        return re.sub(p, r, rr, count=1)

    def given(self, syllables, rng):
        parts = [self.syllable(s, rng) for s in syllables]
        return None if None in parts else parts


def format_given(parts, rng):
    if len(parts) == 1:
        return parts[0].capitalize()
    style = rng.choices(
        ["joined", "hyphen", "Hyphen", "spaced", "camel"], [42, 12, 10, 33, 3]
    )[0]
    if style == "joined":
        return "".join(parts).capitalize()
    if style == "hyphen":
        return parts[0].capitalize() + "-" + "-".join(parts[1:])
    if style == "Hyphen":
        return "-".join(p.capitalize() for p in parts)
    if style == "spaced":
        return " ".join(p.capitalize() for p in parts)
    return "".join(p.capitalize() for p in parts)


def full_name(given, surname, rng):
    if rng.random() < 0.03:
        surname = surname.upper()
    if rng.random() < SETTINGS["given_first_share"]:
        return f"{given} {surname}"
    return f"{surname} {given}"


def initial_name(parts, surname, rng, allow_single):
    a = [p[0].upper() for p in parts]
    if len(a) == 1:
        return f"{a[0]}. {surname}" if allow_single else None
    styles = ["A. B. S", "A.-B. S", "A.B. S", "Ax B. S", "S A. B.", "A. S"]
    weights = [50, 12, 8, 12, 5, 13 if allow_single else 0]
    style = rng.choices(styles, weights)[0]
    return {
        "A. B. S": f"{a[0]}. {a[1]}. {surname}",
        "A.-B. S": f"{a[0]}.-{a[1]}. {surname}",
        "A.B. S": f"{a[0]}.{a[1]}. {surname}",
        "Ax B. S": f"{parts[0].capitalize()} {a[1]}. {surname}",
        "S A. B.": f"{surname} {a[0]}. {a[1]}.",
        "A. S": f"{a[0]}. {surname}",
    }[style]


def split_of(group_id):
    v = int(group_id[:8], 16) % 10
    return "validation" if v == 0 else "test" if v == 1 else "train"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "datasets/korean-name-patterns"
    )
    parser.add_argument("--policy", type=Path, default=ROOT / "datasets/label_policy")
    parser.add_argument(
        "--test-set", type=Path, default=ROOT / "testsets/shared-test-set"
    )
    parser.add_argument(
        "--benchmark", type=Path, default=ROOT / "testsets/binary-benchmark.jsonl"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report counts, write nothing"
    )
    args = parser.parse_args()
    rng = random.Random(SETTINGS["seed"])

    surname_table = json.loads(
        (args.policy / "surname_spellings.json").read_text(encoding="utf-8")
    )
    speller = Speller(
        json.loads(
            (args.policy / "syllable_spellings.json").read_text(encoding="utf-8")
        )
    )
    policy_surnames = json.loads(
        (args.policy / "surnames.json").read_text(encoding="utf-8")
    )
    western = json.loads(
        (args.policy / "western_given.json").read_text(encoding="utf-8")
    )

    not_korean_given = set(western) | set(
        json.loads((args.policy / "uncertain_given.json").read_text(encoding="utf-8"))
    )

    # ---- names that must stay out of training: shared test set and benchmark
    blocked_names, blocked_exact, blocked_loose = set(), set(), set()
    for name in ("test.jsonl", "held_out_variants.jsonl"):
        path = args.test_set / name
        if not path.exists():
            raise SystemExit(f"{path} is needed to keep the shared test set separate")
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                blocked_exact.add(exact_key(row["text"]))
                blocked_loose.add(loose_key(row["text"]))
                if row.get("korean_name"):
                    blocked_names.add(row["korean_name"])
    if args.benchmark.exists():
        with args.benchmark.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    blocked_loose.add(loose_key(json.loads(line)["name"]))

    # ---- read the base rows
    existing_exact = set()
    other_loose = {1: set(), 2: set()}  # loose keys of rows that are NOT this class
    names = {}  # Korean name -> (split, group_id)
    given_split = {}  # Western given name of a class-2 row -> split
    foreign_tokens = Counter()
    removed = Counter()
    for split in SPLITS:
        with (args.data / f"{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("coverage_style"):
                    removed[split] += 1
                    continue
                existing_exact.add(exact_key(row["text"]))
                cls = row["pattern_class"]
                key = loose_key(row["text"])
                for c in (1, 2):
                    if c != cls:
                        other_loose[c].add(key)
                if cls == 0:
                    tokens = [letters(t) for t in row["text"].split()]
                    foreign_tokens.update({tokens[0], tokens[-1]} - {""})
                if row["source"] == "nvidia_korean" and cls == 1:
                    names.setdefault(row["korean_name"], (split, row["group_id"]))
                if row.get("aug_given"):
                    given_split[row["aug_given"]] = split
    print(
        f"base rows read; {len(names):,} Korean names, {sum(removed.values()):,} earlier coverage rows dropped",
        flush=True,
    )

    # ---- usable names
    syllable_count = Counter()
    for name in names:
        syllable_count.update(split_name(name)[1])
    ok_syllable = {
        s
        for s, n in syllable_count.items()
        if n >= SETTINGS["min_given_syllable_count"] and romanize(s)
    }
    usable = {}
    for name in sorted(names):
        if name in blocked_names:
            continue
        surname, given = split_name(name)
        if (
            surname in surname_table
            and 1 <= len(given) <= 3
            and set(given) <= ok_syllable
        ):
            usable[name] = (surname, given)
    given_pool = Counter(g for _, g in usable.values() if len(g) == 2)
    given_keys = sorted(given_pool)
    given_weights = [given_pool[g] for g in given_keys]

    def shared(spelling):
        """A spelling that other naming cultures also use as a surname."""
        info = policy_surnames.get(spelling.casefold())
        if info is not None and not info["class2_eligible"]:
            return True
        return (
            foreign_tokens[spelling.casefold()]
            >= SETTINGS["shared_surname_foreign_count"]
        )

    def korean_share(spelling):
        info = policy_surnames.get(spelling.casefold())
        return info["korean_share"] if info else None

    def distinct(spelling):
        """Not in the surname policy, and (almost) never seen on a class-0 name."""
        key = spelling.casefold()
        return (
            key not in policy_surnames
            and key not in western
            and len(key) >= 3
            and foreign_tokens[key] <= SETTINGS["distinct_surname_max_foreign_count"]
        )

    def initials_allowed(spelling):
        share = korean_share(spelling)
        return share >= 0.5 if share is not None else distinct(spelling)

    new_rows = {s: [] for s in SPLITS}
    made_exact = set()
    counts, skipped = Counter(), Counter()
    per_spelling = Counter()

    def add(text, cls, split, group_id, style, extra):
        key = exact_key(text)
        # Rule K1 of the label policy: a class-1 name has no Western given name in it.
        if cls == 1 and any(t in not_korean_given for t in re.split(r"[\s\-.]+", key)):
            skipped["western_given_spelling"] += 1
            return False
        if key in existing_exact or key in made_exact:
            skipped["duplicate"] += 1
            return False
        loose = loose_key(text)
        if key in blocked_exact or loose in blocked_loose:
            skipped["shared_test_or_benchmark"] += 1
            return False
        if loose in other_loose[cls]:
            skipped["other_class_has_it"] += 1
            return False
        made_exact.add(key)
        basis = (
            "A1_synthetic_korean_spelling"
            if cls == 1
            else "A2_synthetic_western_given_korean_surname"
        )
        row = {
            "text": text,
            "pattern_class": cls,
            "class_basis": basis,
            "source": SOURCE if cls == 1 else CLASS2_SOURCE,
            "is_synthetic": True,
            **extra,
            "coverage_style": style,
            "group_id": group_id,
        }
        new_rows[split].append(row)
        counts[style, split] += 1
        return True

    def korean_row(name, surname, given, spelling, split, group_id, style):
        parts = speller.given(given, rng)
        if parts is None:
            return False
        if len(parts) == 1 and shared(spelling):
            skipped["one_syllable_given_shared_surname"] += 1
            return False
        text = full_name(format_given(parts, rng), spelling, rng)
        ok = add(
            text,
            1,
            split,
            group_id,
            style,
            {"korean_name": name, "aug_surname": spelling.casefold()},
        )
        if ok:
            per_spelling[spelling] += 1
        return ok

    # ---- 1. existing names, new spellings
    # Spellings are drawn by how often real Korean people use them, so most rows pair a common
    # surname spelling with a new given-name spelling ("Younghwan Kim").
    spelling_weights = {
        surname: [
            policy_surnames.get(s.casefold(), {}).get("real_korean", 0)
            + SETTINGS["spelling_weight_floor"]
            for s in spellings
        ]
        for surname, spellings in surname_table.items()
    }
    for name, (surname, given) in usable.items():
        split, group_id = names[name]
        made = 0
        for _ in range(SETTINGS["respelled_per_name"] * 3):
            spelling = rng.choices(surname_table[surname], spelling_weights[surname])[0]
            made += korean_row(
                name, surname, given, spelling, split, group_id, "respelled"
            )
            if made == SETTINGS["respelled_per_name"]:
                break

    # ---- 2. surname spellings that are still rare
    known = set(names) | blocked_names
    for surname in sorted(surname_table):
        for spelling in surname_table[surname]:
            tries = 0
            while (
                per_spelling[spelling] < SETTINGS["min_rows_per_surname_spelling"]
                and tries < 5000
            ):
                tries += 1
                given = rng.choices(given_keys, given_weights)[0]
                name = surname + given
                if name in known:
                    continue
                known.add(name)
                group_id = hashlib.sha256(
                    f"aug-korean-coverage:{name}".encode()
                ).hexdigest()
                for _ in range(SETTINGS["rows_per_composed_name"]):
                    korean_row(
                        name,
                        surname,
                        given,
                        spelling,
                        split_of(group_id),
                        group_id,
                        "rare_surname",
                    )

    # ---- 3. initials
    initial_spellings = sorted(
        {s for v in surname_table.values() for s in v if initials_allowed(s)}
    )
    by_spelling = defaultdict(list)
    for surname, spellings in surname_table.items():
        for s in spellings:
            by_spelling[s].append(surname)
    pool = sorted(n for n, (s, g) in usable.items() if len(g) >= 1)
    made, tries = 0, 0
    while made < SETTINGS["initial_rows"] and tries < SETTINGS["initial_rows"] * 40:
        tries += 1
        name = rng.choice(pool)
        surname, given = usable[name]
        options = [s for s in surname_table[surname] if s in initial_spellings]
        if not options:
            continue
        spelling = rng.choice(options)
        parts = speller.given(given[:2], rng)
        if parts is None:
            continue
        share = korean_share(spelling)
        single = (
            share is not None and share >= SETTINGS["single_initial_min_korean_share"]
        )
        text = initial_name(parts, spelling, rng, single)
        if text is None:
            continue
        group_id = hashlib.sha256(
            f"aug-korean-initials:{loose_key(text)}".encode()
        ).hexdigest()
        made += add(
            text,
            1,
            split_of(group_id),
            group_id,
            "initials",
            {"aug_surname": spelling.casefold()},
        )

    # ---- 4. class 2 for new, distinctly Korean surname spellings
    class2_spellings = sorted(
        {s for v in surname_table.values() for s in v if distinct(s)}
    )
    givens = sorted(given_split)
    for spelling in class2_spellings:
        made, tries = 0, 0
        while made < SETTINGS["class2_rows_per_spelling"] and tries < 2000:
            tries += 1
            given = rng.choice(givens)
            style = rng.choices(
                ["given_surname", "given_initial_surname", "given_SURNAME"], [80, 12, 8]
            )[0]
            first = given.capitalize()
            if style == "given_initial_surname":
                text = f"{first} {rng.choice('ABCDEHJKMSWY')}. {spelling}"
            elif style == "given_SURNAME":
                text = f"{first} {spelling.upper()}"
            else:
                text = f"{first} {spelling}"
            made += add(
                text,
                2,
                given_split[given],
                hashlib.sha256(f"aug-western-given:{given}".encode()).hexdigest(),
                "western_given",
                {
                    "aug_style": style,
                    "aug_given": given,
                    "aug_surname": spelling.casefold(),
                },
            )

    # ---- report
    total = Counter()
    for (style, split), n in counts.items():
        total[style] += n
    report = {
        "settings": SETTINGS,
        "added": {
            style: {
                "rows": total[style],
                **{s: counts[style, s] for s in SPLITS},
            }
            for style in sorted(total)
        },
        "added_rows": sum(total.values()),
        "skipped": dict(sorted(skipped.items())),
        "korean_names_used": len(usable),
        "surnames": len(surname_table),
        "surname_spellings": sum(len(v) for v in surname_table.values()),
        "initial_surname_spellings": initial_spellings,
        "class2_surname_spellings": class2_spellings,
        "class1_rows_per_surname_spelling": {
            s: per_spelling[s] for v in surname_table.values() for s in v
        },
    }
    print(
        json.dumps({k: report[k] for k in ("added", "added_rows", "skipped")}, indent=2)
    )
    print("initials for:", " ".join(initial_spellings))
    print("class 2 for:", " ".join(class2_spellings))
    for style in sorted(total):
        rows = [r for s in SPLITS for r in new_rows[s] if r["coverage_style"] == style]
        print(
            style,
            "|",
            "; ".join(r["text"] for r in rng.sample(rows, min(25, len(rows)))),
        )
    if args.dry_run:
        return

    # ---- write
    for split in SPLITS:
        rng.shuffle(new_rows[split])
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_rows = manifest["merged_rows"] - sum(removed.values())
    merged_tmp = args.data / "dataset.jsonl.tmp"
    with merged_tmp.open("w", encoding="utf-8") as merged:
        with (args.data / "dataset.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if '"coverage_style"' not in line:
                    merged.write(line)
        for split in SPLITS:
            path = args.data / f"{split}.jsonl"
            tmp = path.with_suffix(".jsonl.tmp")
            labels, sources, rows = Counter(), Counter(), 0
            with (
                path.open(encoding="utf-8") as f,
                tmp.open("w", encoding="utf-8") as out,
            ):
                for line in f:
                    if '"coverage_style"' in line:
                        continue
                    row = json.loads(line)
                    labels[str(row["pattern_class"])] += 1
                    sources[row["source"]] += 1
                    rows += 1
                    out.write(line)
                for row in new_rows[split]:
                    labels[str(row["pattern_class"])] += 1
                    sources[row["source"]] += 1
                    rows += 1
                    out.write(dump(row))
                    merged.write(dump(row))
            os.replace(tmp, path)
            manifest["splits"][split] = {
                "rows": rows,
                "labels": dict(sorted(labels.items())),
                "sources": dict(sources),
                "sha256": digest(path),
            }
    os.replace(merged_tmp, args.data / "dataset.jsonl")
    manifest["merged_rows"] = sum(manifest["splits"][s]["rows"] for s in SPLITS)
    manifest["merged_sha256"] = digest(args.data / "dataset.jsonl")
    manifest["rules"]["A1_synthetic_korean_spelling"] = sum(
        total[s] for s in total if s != "western_given"
    )
    manifest["revisions"] = [
        r for r in manifest.get("revisions", []) if r.get("tool") != TOOL
    ] + [
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "tool": TOOL,
            "change": "added Korean-name spellings the base data lacked: older and personal "
            "romanizations, rare surname spellings, initials",
            "added": report["added"],
            "previous_merged_rows": previous_rows,
            "report": "coverage_report.json",
        }
    ]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.data / "coverage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"written: {manifest['merged_rows']:,} rows in {args.data}")


if __name__ == "__main__":
    main()
