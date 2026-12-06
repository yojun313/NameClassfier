"""Name normalization shared by training and prediction."""

import re
import unicodedata

_MAP = str.maketrans(
    {
        "ø": "o",
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
        "ı": "i",
    }
)


def normalize(name):
    """Lowercase, strip accents, join hyphenated parts (Ji-hoon -> jihoon), drop punctuation, collapse spaces."""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower().translate(_MAP)
    s = re.sub(r"[-‐-―'`’]", "", s)
    s = re.sub(r"[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
