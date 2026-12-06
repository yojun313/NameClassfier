"""Three-class Korean name-pattern labels derived from an existing dataset version.

Classes
  0  non-Korean name pattern
  1  Korean name pattern (Korean surname + Korean given name)
  2  Korean surname + Western given name ("David Kim")

Labels come from source class + deterministic lexicon rules. No model is used.

  policy  build surname / given-name lexicons from origin files
  stats   dry run: class counts and samples, nothing written to datasets/versions
  build   write an immutable dataset version from a recipe
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "non_korean", 1: "korean", 2: "korean_surname_western_given"}

DEFAULT_POLICY = {
    "schema_version": 1,
    "task": "korean_name_pattern_3class",
    "classes": CLASS_NAMES,
    # Countries whose given names define the Western given-name lexicon.
    "western_countries": ["US", "GB", "CA", "AU", "NZ", "IE"],
    # A given name frequent in any of these groups is not Western. SG/MY/HK are left out:
    # English given names are common there.
    "given_filter_groups": {
        "east_asia": ["CN", "TW", "VN", "JP"],
        "south_asia": ["IN", "PK", "BD", "LK", "NP"],
        "mena_other": [
            "EG",
            "SA",
            "IR",
            "TR",
            "AE",
            "IQ",
            "SY",
            "JO",
            "MA",
            "DZ",
            "TN",
            "ID",
            "TH",
        ],
    },
    # Foreign rows from these countries stay class 0 even when the name is Korean-compatible (hard negatives).
    "east_asian_countries": ["CN", "TW", "HK", "MO", "SG", "MY", "VN", "JP"],
    "western_min_count": 5,
    "western_vs_korean_rate": 20.0,
    "western_vs_filter_group_rate": 1.0,
    "filter_group_min_count": 5,
    # Below this share of a filter group's rate the token is simply non-Western ('Wei', 'Minh').
    "non_western_rate_share": 0.2,
    # Real Korean syllable inventory: parts of hyphenated/spaced given names of real Korean rows.
    "korean_syllable_min_count": 5,
    # A token that splits into Korean syllables is Western only if it is this frequent in Western data.
    "decomposable_western_min_per_million": 100.0,
    # Class 2 needs a surname whose smoothed Korean share in real data is at least this.
    "surname_min_korean_share": 0.5,
    "surname_min_real_korean_count": 5,
}


def resolve(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def norm(token):
    """Lexicon key: lowercase ASCII letters only ('Min-jun' -> 'minjun', 'José' -> 'jose')."""
    token = unicodedata.normalize("NFKD", token)
    return "".join(c for c in token.casefold() if "a" <= c <= "z")


def split_name(text, source, order=None):
    """Return (surname_key, given_keys). Position comes from source metadata, never from a guess
    about which token 'looks' Korean."""
    tokens = text.split()
    if len(tokens) < 2:
        return "", tokens
    index = len(tokens) - 1
    if source in ("wikidata", "nvidia_korean") and order == "surname_first":
        index = 0
    elif source == "sports_foreign":
        upper = [
            i
            for i, t in enumerate(tokens)
            if len(norm(t)) >= 2 and t.upper() == t and t.lower() != t
        ]
        if upper and len(upper) < len(tokens):
            index = upper[-1] if upper[0] != 0 else upper[0]
    return norm(tokens[index]), [
        t for i, t in enumerate(tokens) if i != index and norm(t)
    ]


def parts(token):
    """Hyphen-separated pieces of one raw token as lexicon keys."""
    return [k for k in (norm(x) for x in re.split(r"[-\u2010-\u2015]", token)) if k]


def decomposable(key, syllables, limit=4):
    """True if key is a concatenation of 1..limit known Korean romanized syllables."""
    reach = {0: 0}
    for i in range(len(key)):
        if i not in reach or reach[i] >= limit:
            continue
        for j in range(i + 1, min(len(key), i + 6) + 1):
            if key[i:j] in syllables and (j not in reach or reach[j] > reach[i] + 1):
                reach[j] = reach[i] + 1
    return len(key) in reach


def origin_orders(registry):
    """source_row -> (order, given_style) for sources that record them."""
    out = {}
    for source in ("wikidata", "nvidia_korean"):
        spec = registry["sources"][source]
        out[source] = [(None, None)] + [
            (row.get("order"), row.get("given_style"))
            for row in jsonl(resolve(spec["path"]))
        ]
    return out


def given_keys(raw_tokens):
    """Whole-token keys with hyphens removed ('Min-jun' -> 'minjun'); initials dropped."""
    return [k for k in (norm(t) for t in raw_tokens) if len(k) >= 2]


def policy(args):
    target = resolve(args.output)
    if target.exists():
        raise FileExistsError(f"Immutable label policy already exists: {target}")
    registry_path = resolve(args.registry)
    registry = read(registry_path)
    cfg = dict(DEFAULT_POLICY)
    west_c = set(cfg["western_countries"])
    group_of = {
        c: g for g, countries in cfg["given_filter_groups"].items() for c in countries
    }
    given_w = Counter()
    given_f = {g: Counter() for g in cfg["given_filter_groups"]}
    given_k, syll_k = Counter(), Counter()  # synthetic: hangul names romanized by rule
    given_k_real, syll_k_real = (
        Counter(),
        Counter(),
    )  # real Korean rows: includes non-RR spellings
    sur_kr_real, sur_foreign_real, sur_kr_synth = Counter(), Counter(), Counter()
    sur_foreign_countries = defaultdict(Counter)
    sur_hangul = defaultdict(Counter)

    def count_foreign_given(country, raw):
        counter = given_w if country in west_c else given_f.get(group_of.get(country))
        if counter is not None:
            for g in given_keys(raw):
                counter[g] += 1

    print("Reading nvidia_korean ...", flush=True)
    seen = set()
    for row in jsonl(resolve(registry["sources"]["nvidia_korean"]["path"])):
        surname, raw = split_name(row["name"], "nvidia_korean", row.get("order"))
        if not surname:
            continue
        keys = given_keys(raw)
        joined = "".join(norm(t) for t in raw)
        # One vote per (hangul name, romanized form): spelling variants must not multiply evidence.
        if (row["korean_name"], "s", surname) not in seen:
            seen.add((row["korean_name"], "s", surname))
            sur_kr_synth[surname] += 1
            sur_hangul[surname][row.get("family_name_ko", "")] += 1
        if joined and (row["korean_name"], "g", joined) not in seen:
            seen.add((row["korean_name"], "g", joined))
            given_k[joined] += 1
        if len(keys) > 1:
            for g in keys:
                syll_k[g] += 1
    del seen

    print("Reading wikidata ...", flush=True)
    for row in jsonl(resolve(registry["sources"]["wikidata"]["path"])):
        surname, raw = split_name(row["name"], "wikidata", row.get("order"))
        country = row.get("country")
        if row["label"] == 1:
            if surname:
                sur_kr_real[surname] += 1
            for g in given_keys(raw):
                given_k_real[g] += 1
            pieces = [x for t in raw for x in parts(t)]
            if len(pieces) > 1:
                for x in pieces:
                    syll_k_real[x] += 1
            continue
        if surname:
            sur_foreign_real[surname] += 1
            sur_foreign_countries[surname][country] += 1
        count_foreign_given(country, raw)

    print("Reading sports_foreign ...", flush=True)
    for row in jsonl(resolve(registry["sources"]["sports_foreign"]["path"])):
        surname, raw = split_name(row["name"], "sports_foreign")
        country = row.get("country")
        if surname:
            sur_foreign_real[surname] += 1
            sur_foreign_countries[surname][country] += 1
        count_foreign_given(country, raw)

    print("Reading nvidia_foreign ...", flush=True)
    for row in jsonl(resolve(registry["sources"]["nvidia_foreign"]["path"])):
        country = row.get("country")
        if country in west_c or country in group_of:
            count_foreign_given(country, split_name(row["name"], "nvidia_foreign")[1])

    syllables = {
        x for x, c in syll_k_real.items() if c >= cfg["korean_syllable_min_count"]
    }
    n_w, n_k, n_kr = (
        sum(given_w.values()),
        sum(given_k.values()),
        sum(given_k_real.values()),
    )
    n_f = {g: sum(c.values()) for g, c in given_f.items()}
    rate = lambda c, n: 1e6 * c / max(n, 1)
    korean_tokens = (
        {g for g, c in given_k.items() if c >= 2}
        | {g for g, c in given_k_real.items() if c >= 2}
        | syllables
        | {g for g, c in syll_k.items() if c >= 20}
    )
    western, ambiguous, uncertain = {}, {}, {}
    for g, c in given_w.items():
        if c < cfg["western_min_count"]:
            continue
        rw = rate(c, n_w)
        splits = decomposable(g, syllables)
        # Korean evidence counts only for Korean-shaped tokens. 'Daniel' or 'Phillip' borne by a
        # Korean person is evidence for class 2, not evidence that the token is a Korean given name.
        rk = (
            max(rate(given_k[g] + syll_k[g], n_k), rate(given_k_real[g], n_kr))
            if splits
            else 0.0
        )
        group_rates = {
            grp: rate(given_f[grp][g], n_f[grp])
            for grp in given_f
            if given_f[grp][g] >= cfg["filter_group_min_count"]
        }
        info = {
            "western_count": c,
            "korean_synthetic_count": given_k[g] + syll_k[g],
            "korean_real_count": given_k_real[g],
            "western_per_million": round(rw, 2),
            "korean_per_million": round(rk, 2),
            "korean_syllable_split": splits,
        }
        if any(rw < cfg["non_western_rate_share"] * rf for rf in group_rates.values()):
            continue  # a name of that group that also occurs in Western-country data
        if rk >= cfg["western_vs_korean_rate"] * rw:
            continue  # Korean given name
        blocked = [
            grp
            for grp, rf in group_rates.items()
            if rw < cfg["western_vs_filter_group_rate"] * rf
        ]
        low = splits and rw < cfg["decomposable_western_min_per_million"]
        if not blocked and not low and rw >= cfg["western_vs_korean_rate"] * rk:
            western[g] = info
        elif g in korean_tokens:
            ambiguous[g] = info  # usable as a Korean given name: Korean-compatible
        else:
            uncertain[g] = {
                **info,
                "also_frequent_in": blocked,
                "rare_and_korean_shaped": bool(low),
            }

    surnames = {}
    for s in set(sur_kr_synth) | {
        s for s, c in sur_kr_real.items() if c >= cfg["surname_min_real_korean_count"]
    }:
        if len(s) < 2:
            continue
        kr, foreign = sur_kr_real[s], sur_foreign_real[s]
        # A token seen only as a rare real Korean surname but common as a Western given name is not a surname key.
        if s not in sur_kr_synth and s in western:
            continue
        share = (kr + 0.5) / (kr + foreign + 1.0)
        surnames[s] = {
            "real_korean": kr,
            "real_foreign": foreign,
            "synthetic_korean_names": sur_kr_synth[s],
            "korean_share": round(share, 4),
            "class2_eligible": share >= cfg["surname_min_korean_share"],
            "hangul": [h for h, _ in sur_hangul[s].most_common(3) if h],
            "top_foreign_countries": sur_foreign_countries[s].most_common(4),
        }

    staging = target.with_name(target.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    write(staging / "policy.json", cfg)
    write(
        staging / "surnames.json",
        dict(sorted(surnames.items(), key=lambda kv: -kv[1]["real_korean"])),
    )
    write(
        staging / "western_given.json",
        dict(sorted(western.items(), key=lambda kv: -kv[1]["western_count"])),
    )
    write(
        staging / "ambiguous_given.json",
        dict(sorted(ambiguous.items(), key=lambda kv: -kv[1]["western_count"])),
    )
    write(
        staging / "uncertain_given.json",
        dict(sorted(uncertain.items(), key=lambda kv: -kv[1]["western_count"])),
    )
    write(
        staging / "korean_given.json",
        {
            "synthetic_joined": dict(given_k.most_common()),
            "synthetic_tokens": dict(syll_k.most_common()),
            "real_tokens": dict(given_k_real.most_common()),
            "real_syllables": dict(
                sorted(((x, syll_k_real[x]) for x in syllables), key=lambda kv: -kv[1])
            ),
            "korean_tokens": sorted(korean_tokens),
        },
    )
    files = [
        "policy.json",
        "surnames.json",
        "western_given.json",
        "ambiguous_given.json",
        "uncertain_given.json",
        "korean_given.json",
    ]
    write(
        staging / "manifest.json",
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task": cfg["task"],
            "registry_sha256": digest(registry_path),
            "origin_sha256": {
                k: digest(resolve(v["path"])) for k, v in registry["sources"].items()
            },
            "counts": {
                "korean_surname_keys": len(surnames),
                "class2_eligible_surnames": sum(
                    v["class2_eligible"] for v in surnames.values()
                ),
                "western_given": len(western),
                "ambiguous_given": len(ambiguous),
                "uncertain_given": len(uncertain),
                "korean_given_synthetic_joined": len(given_k),
                "korean_given_real_tokens": len(given_k_real),
                "korean_real_syllables": len(syllables),
                "western_given_tokens_total": n_w,
                "filter_group_tokens_total": n_f,
            },
            "files": {f: digest(staging / f) for f in files},
        },
    )
    staging.rename(target)
    print(
        json.dumps(
            read(target / "manifest.json")["counts"], ensure_ascii=False, indent=2
        )
    )


class Labeler:
    def __init__(self, policy_dir):
        policy_dir = resolve(policy_dir)
        manifest = read(policy_dir / "manifest.json")
        for name, sha in manifest["files"].items():
            if digest(policy_dir / name) != sha:
                raise ValueError(f"Label policy file changed: {name}")
        self.cfg = read(policy_dir / "policy.json")
        self.surnames = read(policy_dir / "surnames.json")
        self.western = set(read(policy_dir / "western_given.json"))
        self.ambiguous = set(read(policy_dir / "ambiguous_given.json"))
        self.uncertain = set(read(policy_dir / "uncertain_given.json"))
        kg = read(policy_dir / "korean_given.json")
        self.korean_tokens = set(kg["korean_tokens"])
        self.syllables = set(kg["real_syllables"])
        # Short tokens that are Korean syllables: next to other given tokens they are syllables, not names.
        self.syllable_like = self.syllables | {
            g for g, c in kg["synthetic_tokens"].items() if c >= 20
        }
        self.east = set(self.cfg["east_asian_countries"])

    def token_kind(self, raw, several):
        """W western, K Korean-compatible, U uncertain, O other."""
        pieces = parts(raw)
        key = norm(raw)
        if len(pieces) > 1:
            # Hyphenation is Korean-style formatting ('Ju-an', 'Da-ni-el') unless every piece is itself
            # a Western name of 3+ letters ('Jean-Paul').
            if all(len(x) >= 3 and x in self.western for x in pieces):
                return "W"
            return (
                "K"
                if key in self.korean_tokens
                or all(x in self.syllable_like for x in pieces)
                else "O"
            )
        if several and key in self.syllable_like:
            return "K"
        if key in self.western:
            return "W"
        if key in self.korean_tokens or key in self.ambiguous:
            return "K"
        return "U" if key in self.uncertain else "O"

    def given_kind(self, raw_tokens):
        """western: Western given name(s), any other given token Korean-compatible ('David Minsoo')
        western_only: every given token Western
        western_mixed: a Western given name next to a token that is neither ('Eugene Seng')
        korean: every given token Korean-compatible
        uncertain: Korean-compatible/uncertain tokens only, at least one uncertain ('Cherie')
        other: anything else"""
        real = [t for t in raw_tokens if len(norm(t)) >= 2]
        if not real:
            return "other"
        kinds = [self.token_kind(t, len(real) > 1) for t in real]
        if "W" in kinds:
            if all(k == "W" for k in kinds):
                return "western_only"
            return "western" if all(k in "WK" for k in kinds) else "western_mixed"
        if all(k == "K" for k in kinds):
            return "korean"
        return "uncertain" if all(k in "KU" for k in kinds) else "other"

    def label(self, row, meta):
        """Return (class or None, rule id). None = excluded from this dataset version."""
        order, style = meta
        surname, raw = split_name(row["text"], row["source"], order)
        info = self.surnames.get(surname)
        if row["pattern_score"] >= 0.5:
            # A hangul name written syllable by syllable is Korean-style formatting whatever its origin.
            if style in ("hyphenated", "spaced_augmentation"):
                return 1, "K1_korean_source"
            kind = self.given_kind(raw)
            if kind == "uncertain":
                return None, "X4_korean_source_uncertain_given"
            if not kind.startswith("western"):
                return 1, "K1_korean_source"
            if info is None:
                return None, "X1_korean_source_western_given_unknown_surname"
            if not info["class2_eligible"]:
                return None, "X2_korean_source_western_given_overlapping_surname"
            return 2, "K2_korean_source_western_given"
        if info is None:
            return 0, "F0_foreign_source"
        kind = self.given_kind(raw)
        east = row.get("country") in self.east
        if kind == "western_only" or (kind == "western" and not east):
            if info["class2_eligible"]:
                return 2, "F2_foreign_source_korean_surname_western_given"
            return 0, "F1_foreign_source_overlapping_surname_western_given"
        if kind.startswith("western"):
            return 0, "F3_foreign_source_western_plus_other_given"
        if east:
            return (
                0,
                "F0_foreign_source",
            )  # hard negatives: Chinese/Vietnamese/Japanese names with shared surnames
        if kind == "korean":
            return None, "X3_foreign_source_korean_pattern_outside_east_asia"
        if info["class2_eligible"]:
            if kind == "uncertain":
                return None, "X5_foreign_source_korean_surname_uncertain_given"
            if all(
                decomposable(norm(t), self.syllables) for t in raw if len(norm(t)) >= 2
            ):
                return None, "X3_foreign_source_korean_pattern_outside_east_asia"
        return 0, "F0_foreign_source"


def fraction(value):
    return int(hashlib.sha256(value.encode()).hexdigest()[:16], 16) / 2**64


def benchmark_keys(path, text_field):
    keys = set()
    for row in jsonl(path):
        for field in (text_field, "name_wikidata"):
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                value = canonical(value)
                keys.add("".join(c for c in value if c.isalnum()))
                keys.add("|".join(sorted(re.findall(r"[^\W_]+", value))))
    return keys


def hits_benchmark(text, keys):
    value = canonical(text)
    return (
        "".join(c for c in value if c.isalnum()) in keys
        or "|".join(sorted(re.findall(r"[^\W_]+", value))) in keys
    )


def augment(recipe, labeler, policy_dir):
    """Synthetic class-2 names: Western given x class-2-eligible Korean surname.
    Group = given name, so a given name never crosses splits."""
    spec = recipe.get("augmentation") or {}
    if not spec.get("rows"):
        return
    rng = random.Random(f"aug:{recipe['seed']}")
    western = read(resolve(policy_dir) / "western_given.json")
    givens = [
        g
        for g, v in western.items()
        if v["western_count"] >= spec.get("given_min_count", 20) and len(g) >= 3
    ]
    given_w = [western[g]["western_count"] ** 0.5 for g in givens]
    surnames = [
        s
        for s, v in labeler.surnames.items()
        if v["class2_eligible"] and v["real_korean"] >= 1
    ]
    sur_w = [labeler.surnames[s]["real_korean"] ** 0.75 for s in surnames]
    kg = read(resolve(policy_dir) / "korean_given.json")["synthetic_joined"]
    kgiven = [
        g
        for g, c in kg.items()
        if c >= 20 and g not in labeler.western and g not in labeler.ambiguous
    ]
    kgiven_w = [kg[g] ** 0.5 for g in kgiven]
    styles, weights = zip(*spec["styles"].items())
    cap = lambda s: s[:1].upper() + s[1:]
    emitted = set()
    attempts = 0
    while len(emitted) < spec["rows"] and attempts < spec["rows"] * 20:
        attempts += 1
        g = rng.choices(givens, given_w)[0]
        s = rng.choices(surnames, sur_w)[0]
        style = rng.choices(styles, weights)[0]
        if style == "given_surname":
            text = f"{cap(g)} {cap(s)}"
        elif style == "surname_given":
            text = f"{cap(s)} {cap(g)}"
        elif style == "given_SURNAME":
            text = f"{cap(g)} {s.upper()}"
        elif style == "given_korean_surname":
            text = f"{cap(g)} {cap(rng.choices(kgiven, kgiven_w)[0])} {cap(s)}"
        elif style == "korean_given_surname":
            text = f"{cap(rng.choices(kgiven, kgiven_w)[0])} {cap(g)} {cap(s)}"
        elif style == "given_initial_surname":
            text = f"{cap(g)} {rng.choice('ABCDEHJKMSY')}. {cap(s)}"
        else:
            raise ValueError(f"Unknown augmentation style: {style}")
        if text in emitted:
            continue
        # Keep only names the labeling rules themselves would call class 2.
        if labeler.given_kind([t for t in text.split() if norm(t) != s]) not in (
            "western",
            "western_only",
        ):
            continue
        emitted.add(text)
        yield {
            "text": text,
            "pattern_class": 2,
            "class_basis": "A2_synthetic_western_given_korean_surname",
            "source": "aug_western_given_korean_surname",
            "is_synthetic": True,
            "aug_style": style,
            "aug_given": g,
            "aug_surname": s,
            "group_id": hashlib.sha256(f"aug-western-given:{g}".encode()).hexdigest(),
        }


def labeled_rows(recipe, labeler, registry, stats):
    base = ROOT / "datasets/versions" / recipe["base_version"]
    orders = origin_orders(registry)
    for row in jsonl(base / "dataset.jsonl"):
        meta = (
            orders[row["source"]][row["source_row"]]
            if row["source"] in orders
            else (None, None)
        )
        cls, rule = labeler.label(row, meta)
        stats["rules"][rule] += 1
        yield row, cls, rule


def stats_cmd(args):
    recipe = read(resolve(args.recipe))
    labeler = Labeler(recipe["label_policy"])
    registry = read(resolve("datasets/registry.json"))
    stats = {"rules": Counter()}
    rng = random.Random(0)
    samples = defaultdict(list)
    seen = Counter()
    by_class_source = Counter()
    for row, cls, rule in labeled_rows(recipe, labeler, registry, stats):
        by_class_source[(cls, row["source"])] += 1
        seen[rule] += 1
        item = f"{row['text']} [{row.get('country', '-')}/{row['source']}]"
        if len(samples[rule]) < args.samples:
            samples[rule].append(item)
        elif rng.random() < args.samples / seen[rule]:
            samples[rule][rng.randrange(args.samples)] = item
    for rule, count in sorted(stats["rules"].items()):
        print(f"\n{rule}: {count:,}")
        print("   " + " | ".join(samples[rule]))
    print()
    for key, count in sorted(
        by_class_source.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
    ):
        print(key, f"{count:,}")


def build(args):
    recipe_path = resolve(args.recipe)
    recipe = read(recipe_path)
    version = recipe["version"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", version):
        raise ValueError("Invalid dataset version")
    target = ROOT / "datasets/versions" / version
    if target.exists():
        raise FileExistsError(f"Immutable version already exists: {target}")
    base = ROOT / "datasets/versions" / recipe["base_version"]
    base_manifest = read(base / "manifest.json")
    if digest(base / "dataset.jsonl") != base_manifest["merged_sha256"]:
        raise ValueError("Base dataset changed")
    if (
        digest(base_manifest["benchmark"]["path"])
        != base_manifest["benchmark"]["sha256"]
    ):
        raise ValueError("Benchmark changed since the base version was built")
    ratios, seed = recipe["ratios"], recipe["seed"]
    if ratios != read(base / "recipe.json")["ratios"] or seed != base_manifest["seed"]:
        raise ValueError(
            "Seed and ratios must match the base version so groups keep their split"
        )
    registry = read(resolve("datasets/registry.json"))
    labeler = Labeler(recipe["label_policy"])
    bench = benchmark_keys(
        base_manifest["benchmark"]["path"], registry["benchmark"]["text_field"]
    )
    staging = target.with_name(target.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    stats = {"rules": Counter()}
    counts = {s: Counter() for s in ratios}
    sources = {s: Counter() for s in ratios}
    excluded = Counter()
    names = set()

    def split_of(group):
        value = fraction(f"split:{seed}:{group}")
        return (
            "train"
            if value < ratios["train"]
            else "validation"
            if value < ratios["train"] + ratios["validation"]
            else "test"
        )

    with ExitStack() as stack:
        merged = stack.enter_context(
            (staging / "dataset.jsonl").open("w", encoding="utf-8")
        )
        dropped = stack.enter_context(
            (staging / "excluded_by_policy.jsonl").open("w", encoding="utf-8")
        )
        outputs = {
            s: stack.enter_context(
                (staging / (s + ".jsonl")).open("w", encoding="utf-8")
            )
            for s in ratios
        }

        def emit(row, split):
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            merged.write(line)
            outputs[split].write(line)
            counts[split][str(row["pattern_class"])] += 1
            sources[split][row["source"]] += 1

        for row, cls, rule in labeled_rows(recipe, labeler, registry, stats):
            names.add(canonical(row["text"]))
            if cls is None:
                excluded[rule] += 1
                dropped.write(
                    json.dumps(
                        {**row, "excluded_rule": rule},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                continue
            # The base group hash is kept, so every surviving row stays in its base split.
            out = {
                "text": row["text"],
                "pattern_class": cls,
                "class_basis": rule,
                "source_pattern_score": row["pattern_score"],
            }
            out.update(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("text", "pattern_score", "label_basis")
                }
            )
            emit(out, split_of_base(row["group_id"], seed, ratios))
        for row in augment(recipe, labeler, recipe["label_policy"]):
            key = canonical(row["text"])
            if key in names:
                excluded["A_duplicate_of_existing_name"] += 1
                continue
            if hits_benchmark(row["text"], bench):
                excluded["A_benchmark_connected"] += 1
                continue
            names.add(key)
            stats["rules"][row["class_basis"]] += 1
            emit(row, split_of(row["group_id"]))
    if any(not sum(c.values()) for c in counts.values()):
        raise ValueError(
            "An empty split was produced; incomplete .building directory retained"
        )
    policy_dir = resolve(recipe["label_policy"])
    manifest = {
        "task": "korean_name_pattern_3class",
        "version": version,
        "seed": seed,
        "classes": CLASS_NAMES,
        "label_field": "pattern_class",
        "base_version": recipe["base_version"],
        "base_merged_sha256": base_manifest["merged_sha256"],
        "label_policy": str(policy_dir),
        "label_policy_manifest_sha256": digest(policy_dir / "manifest.json"),
        "recipe_sha256": digest(recipe_path),
        "benchmark": base_manifest["benchmark"],
        "rules": dict(sorted(stats["rules"].items())),
        "excluded": dict(excluded),
        "split_method": "base rows keep the base connected-component split; augmentation rows split by Western given name",
        "splits": {
            s: {
                "rows": sum(c.values()),
                "labels": dict(sorted(c.items())),
                "sources": dict(sources[s]),
                "sha256": digest(staging / (s + ".jsonl")),
            }
            for s, c in counts.items()
        },
        "merged_rows": sum(sum(c.values()) for c in counts.values()),
        "merged_sha256": digest(staging / "dataset.jsonl"),
    }
    write(staging / "manifest.json", manifest)
    write(staging / "recipe.json", recipe)
    lines = [
        f"# {version}: 3-class dataset version",
        "",
        "Target: the Korean naming pattern of a romanized name, in three classes. The label field is `pattern_class`.",
        "",
        "| Class | Meaning |",
        "|---|---|",
        "| 0 | non-Korean name pattern |",
        "| 1 | Korean name pattern |",
        "| 2 | Western given name + Korean surname |",
        "",
        f"Base version: `{recipe['base_version']}`. Base rows keep their split and their exclusion from the binary benchmark.",
        f"Label policy: `{recipe['label_policy']}`. Labels come from the source class and dictionary rules; no model is used.",
        "",
        "| split | total | class 0 | class 1 | class 2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, c in counts.items():
        lines.append(
            f"| {s} | {sum(c.values()):,} | {c['0']:,} | {c['1']:,} | {c['2']:,} |"
        )
    lines += [
        "",
        "## Rows per rule",
        "",
        "```json",
        json.dumps(manifest["rules"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Excluded",
        "",
        "```json",
        json.dumps(dict(excluded), ensure_ascii=False, indent=2),
        "```",
        "",
        "Base rows excluded by the policy are kept in `excluded_by_policy.jsonl` with the reason.",
        "`source_pattern_score` is the binary source label of the base version, not a training label.",
    ]
    (staging / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    staging.rename(target)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def split_of_base(group, seed, ratios):
    value = fraction(f"split:{seed}:{group}")
    return (
        "train"
        if value < ratios["train"]
        else "validation"
        if value < ratios["train"] + ratios["validation"]
        else "test"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("policy")
    p.add_argument("--registry", default="datasets/registry.json")
    p.add_argument("--output", default="datasets/label_policy")
    p.set_defaults(func=policy)
    p = sub.add_parser("stats")
    p.add_argument("--recipe", required=True)
    p.add_argument("--samples", type=int, default=25)
    p.set_defaults(func=stats_cmd)
    p = sub.add_parser("build")
    p.add_argument("--recipe", required=True)
    p.set_defaults(func=build)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
