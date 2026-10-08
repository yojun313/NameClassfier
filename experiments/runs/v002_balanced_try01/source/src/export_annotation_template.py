"""Export strings for independent name-pattern annotation, without teacher scores."""

import argparse
from pathlib import Path

from common import normalize_text, read_records, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    def templates():
        for index, row in enumerate(read_records(args.input), 1):
            if not isinstance(row, dict):
                raise ValueError(f"Record {index}: expected object")
            text = normalize_text(row.get("text", row.get("name")))
            yield {"text": text, "pattern_score": None}

    write_jsonl(output, templates())
    print(
        f"Annotation template: {output}; annotate linguistic patterns before training."
    )


if __name__ == "__main__":
    main()
