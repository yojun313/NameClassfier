"""Whole-name TF-IDF plus features that depend on where a known surname sits.

For "David Kim" the vector holds
  - the character TF-IDF of the whole name,
  - hashed prefixes and suffixes of the first and last word, the word count and the share of
    initials,
  - the TF-IDF of the remaining words if the first word is a known surname (empty here, since
    "david" is not one),
  - the TF-IDF of the remaining words if the last word is a known surname ("david"),
  - four flags: surname first, surname last, both, neither.
Each block is L2-normalized, then the whole vector is. The surname list comes from the training
data only, and the input is the name string alone.
"""

import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize as l2_normalize

from .text import normalize, surname_key

HASH_FEATURES = 32768


class RoleVectorizer:
    def __init__(self, base_vectorizer, surnames=()):
        self.base_vectorizer = base_vectorizer
        self.surnames = frozenset(surnames)
        self.mode = "roles"
        self.hasher = FeatureHasher(
            n_features=HASH_FEATURES,
            input_type="dict",
            alternate_sign=False,
            dtype=np.float64,
        )
        # single characters say little once the name is split, so the part vectors drop them
        self.role_keep = np.array(
            [len(t) >= 2 for t in base_vectorizer.get_feature_names_out()]
        )

    @property
    def n_features(self):
        return 3 * len(self.base_vectorizer.vocabulary_) + HASH_FEATURES + 4

    def _position(self, tokens):
        rows = []
        for words in tokens:
            row = {
                "token_count": min(len(words), 6) / 6,
                "initial_fraction": sum(len(re.sub(r"\W", "", w)) == 1 for w in words)
                / len(words),
            }
            for where, word in (("first", words[0]), ("last", words[-1])):
                for n in (2, 3, 4):
                    if len(word) >= n:
                        row[f"{where}_prefix{n}={word[:n]}"] = 1.0
                        row[f"{where}_suffix{n}={word[-n:]}"] = 1.0
            rows.append(row)
        return l2_normalize(self.hasher.transform(rows), copy=False)

    def _part(self, texts, indices, n):
        """TF-IDF of name parts, placed at the given rows of an n-row matrix."""
        k = len(self.base_vectorizer.vocabulary_)
        if not indices:
            return csr_matrix((n, k), dtype=np.float64)
        x = self.base_vectorizer.transform(texts).astype(np.float64)
        x.data *= self.role_keep[x.indices]
        x.eliminate_zeros()
        x = l2_normalize(x, copy=False)
        sizes = np.zeros(n, dtype=np.int32)
        sizes[indices] = np.diff(x.indptr)
        indptr = np.r_[np.int32(0), np.cumsum(sizes, dtype=np.int32)]
        return csr_matrix((x.data, x.indices, indptr), shape=(n, k), copy=False)

    def parts(self, texts):
        names = [normalize(s) for s in texts]
        tokens = [s.split() for s in names]
        blocks = [
            self.base_vectorizer.transform(names).astype(np.float64, copy=False),
            self._position(tokens),
        ]
        first_text, last_text, first_idx, last_idx = [], [], [], []
        flags = np.zeros((len(names), 4), dtype=np.float64)
        for i, words in enumerate(tokens):
            first = len(words) > 1 and surname_key(words[0]) in self.surnames
            last = len(words) > 1 and surname_key(words[-1]) in self.surnames
            flags[i] = [first, last, first and last, not (first or last)]
            if first:
                first_idx.append(i)
                first_text.append(" ".join(words[1:]))
            if last:
                last_idx.append(i)
                last_text.append(" ".join(words[:-1]))
        blocks += [
            self._part(first_text, first_idx, len(names)),
            self._part(last_text, last_idx, len(names)),
            l2_normalize(csr_matrix(flags), copy=False),
        ]
        return blocks

    def transform(self, texts):
        return l2_normalize(hstack(self.parts(texts), format="csr"), copy=False)
