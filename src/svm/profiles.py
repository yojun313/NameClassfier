"""Style-profile scores: how Korean, Chinese-sphere or Western each word of a name looks.

Three character 4-gram models are counted from the training data:
  K  words of class-1 names, without the surname,
  C  words of class-0 names from CN/HK/TW/MO sources, without a Korean-looking surname,
  W  the given name of two-word class-2 names.
C is built from the country of the source record, so it is a weak signal, not a verified label
of Chinese romanization. W follows the class-2 labeling rule and is not an outside dictionary.

Six numbers per name are appended to the role vector:
  first_body_K_minus_C  mean K - C log-probability of all words but the first
  last_body_K_minus_C   the same for all words but the last
  last_body_W_max/mean  if the last word is a known surname: how Western the other words look
  last_body_K_max       ... how Korean
  last_body_C_max       ... how Chinese-sphere
For training rows the scores come from models that did not see the row (3-fold cross-fitting by
linked name group); validation, test and new names use models counted on all of train.
"""

import hashlib
import re
import unicodedata
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix, hstack

from .text import normalize, surname_key

ALPHABET = "abcdefghijklmnopqrstuvwxyz-'^$"
A = len(ALPHABET)
BOS, EOS = ALPHABET.index("^"), ALPHABET.index("$")
CHAR = {c: i for i, c in enumerate(ALPHABET)}
NAMES = [
    "first_body_K_minus_C",
    "last_body_K_minus_C",
    "last_body_W_max",
    "last_body_W_mean",
    "last_body_K_max",
    "last_body_C_max",
]
C_REGIONS = {"CN", "HK", "TW", "MO"}
K, C, W = 0, 1, 2
FOLDS = 3


def roman_word(word):
    """Lowercase letters, hyphens and apostrophes only; '' for initials and very short words."""
    word = unicodedata.normalize("NFKD", word.casefold())
    chunks = re.findall("[a-z]+", word)
    if "." in word and chunks and all(len(s) == 1 for s in chunks):
        return ""
    result = "".join(c for c in word if c in CHAR and c not in "^$").strip("-'")
    return result if sum("a" <= c <= "z" for c in result) >= 2 else ""


@lru_cache(maxsize=100000)
def indices(word):
    """Index of every 4-gram ending at each character, with start padding and an end symbol."""
    history = BOS * (A * A + A + 1)
    result = []
    for code in [CHAR[c] for c in word] + [EOS]:
        full = history * A + code
        result.append(full)
        history = full % (A**3)
    return np.array(result, dtype=np.int32)


def donor(row, surnames):
    """(profile, words, weighting key) if a training row feeds one of the three models."""
    words = normalize(row["text"]).split()
    label = row["pattern_class"]
    if label == 2:
        token = roman_word(words[0]) if len(words) == 2 else ""
        return (W, (token,), token) if token else None
    if label == 1:
        kind = K
    elif (
        label == 0
        and row.get("country") in C_REGIONS
        and row.get("class_basis") == "F0_foreign_source"
    ):
        kind = C
    else:
        return None
    first = len(words) > 1 and surname_key(words[0]) in surnames
    last = len(words) > 1 and surname_key(words[-1]) in surnames
    # drop the surname only when its position is clear
    body = (
        words[1:] if first and not last else words[:-1] if last and not first else words
    )
    tokens = tuple(t for w in body if (t := roman_word(w)))
    return (kind, tokens, row["group_id"]) if tokens else None


def empty_counts():
    return [np.zeros((3, A**n), dtype=np.float64) for n in range(1, 5)]


def add_counts(counts, kind, tokens, weight):
    for token in tokens:
        ix = indices(token)
        for n, c in enumerate(counts, 1):
            np.add.at(c[kind], ix % (A**n), weight)


class CharacterProfiles:
    """Log-probabilities of the K, C and W character 4-gram models (backoff smoothing)."""

    def __init__(self, log_probs):
        self.log_probs = log_probs

    @classmethod
    def from_counts(cls, counts):
        tables = []
        for kind in range(3):
            c = counts[0][kind]
            p = (c + 0.5) / (c.sum() + 0.5 * A)
            for order in range(2, 5):
                c = counts[order - 1][kind].reshape(-1, A)
                backoff = np.tile(p, A).reshape(c.shape)
                p = ((c + 5 * backoff) / (c.sum(axis=1, keepdims=True) + 5)).ravel()
            tables.append(np.log(p).astype(np.float32))
        return cls(np.stack(tables))

    @lru_cache(maxsize=100000)
    def score(self, word):
        """Mean log-probability per character under K, C and W."""
        return tuple(float(x) for x in self.log_probs[:, indices(word)].mean(axis=1))

    def features(self, texts, surnames):
        result = np.zeros((len(texts), 6), dtype=np.float64)
        for i, text in enumerate(texts):
            words = normalize(text).split()
            scores = []
            for word in words:
                token = roman_word(word)
                scores.append((self.score(token), len(token) + 1) if token else None)
            first = scores[1:] if len(words) > 1 else scores
            last = scores[:-1] if len(words) > 1 else scores
            for column, body in enumerate((first, last)):
                weight = sum(t[1] for t in body if t)
                if weight:
                    result[i, column] = (
                        sum((t[0][K] - t[0][C]) * t[1] for t in body if t) / weight
                    )
            if len(words) > 1 and surname_key(words[-1]) in surnames:
                values = [t[0] for t in last if t]
                if values:
                    w = [v[W] - max(v[K], v[C]) for v in values]
                    result[i, 2:] = [
                        max(w),
                        sum(w) / len(w),
                        max(v[K] - max(v[C], v[W]) for v in values),
                        max(v[C] - max(v[K], v[W]) for v in values),
                    ]
        assert np.isfinite(result).all()
        return result


def scale_features(raw, scale):
    """Divide by the training standard deviation, clip to [-5, 5], weight by 0.25."""
    return np.clip(raw / scale, -5, 5) * 0.25


class StyleVectorizer:
    """Role vector followed by the six scaled style-profile scores."""

    def __init__(self, base_vectorizer, profiles, scale):
        self.base_vectorizer = base_vectorizer
        self.profiles = profiles
        self.scale = scale
        self.mode = "both"
        self.selected = list(range(6))
        self.surnames = base_vectorizer.surnames

    def transform(self, texts, profile=None):
        texts = list(texts)
        base = self.base_vectorizer.transform(texts)
        raw = (profile or self.profiles).features(texts, self.surnames)
        extra = scale_features(raw, self.scale)[:, self.selected]
        return hstack([base, csr_matrix(extra)], format="csr")


class FoldMap:
    """Union-find over name groups; linked groups always land in the same fold."""

    def __init__(self, parents=None):
        self.parents = parents or {}

    def root(self, key):
        if key not in self.parents:
            self.parents[key] = key
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def union(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)

    def fold(self, group):
        key = "group:" + group
        root = self.root(key) if key in self.parents else key
        return (
            int.from_bytes(
                hashlib.sha256(("42|" + root).encode()).digest()[:8], "little"
            )
            % FOLDS
        )
