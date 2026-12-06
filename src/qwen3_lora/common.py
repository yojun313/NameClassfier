"""Data contract for scores of linguistic name patterns, not personal attributes."""

import hashlib
import json
import math
import unicodedata
from pathlib import Path


def normalize_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    return " ".join(unicodedata.normalize("NFC", text).split())


def group_key(text):
    canonical = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_records(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {path.resolve()}\n"
            f"Current working directory: {Path.cwd()}\n"
            "For training splits, first run src/prepare_data.py with labeled "
            "name-pattern data. See README.md, sections 2 and 3."
        )
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        else:
            rows = json.load(handle)
            if not isinstance(rows, list):
                raise ValueError("JSON input must be an array of records")
            yield from rows


def read_labeled_records(
    path,
    text_field="text",
    score_field="pattern_score",
    skip_missing_scores=False,
    stats=None,
):
    records = []
    counts = {"input_rows": 0, "missing_scores_skipped": 0}
    for index, row in enumerate(read_records(path), 1):
        counts["input_rows"] += 1
        if not isinstance(row, dict):
            raise ValueError(f"Record {index}: expected an object")
        if score_field not in row:
            raise ValueError(
                f"Record {index}: required label field '{score_field}' is missing. "
                "Configure --score-field when preparing a different source schema."
            )
        score = row[score_field]
        if score is None and skip_missing_scores:
            counts["missing_scores_skipped"] += 1
            continue
        text = normalize_text(row.get(text_field))
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(
                f"Record {index}: '{score_field}' must be a finite number in [0, 1]"
            )
        group = row.get("group_id", group_key(text))
        if not isinstance(group, str) or not group:
            raise ValueError(f"Record {index}: group_id must be a nonempty string")
        records.append({"text": text, "pattern_score": float(score), "group_id": group})
    if not records:
        raise ValueError(f"No labeled records in {path}")
    if stats is not None:
        stats.update(counts)
    return records


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
