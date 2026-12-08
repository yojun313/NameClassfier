"""Character TF-IDF fitted on millions of names without holding them all in memory.

Document and term counts are added up batch by batch, then turned into the same vocabulary and
IDF that `TfidfVectorizer(min_df=3, max_features=100000)` would produce on the whole list.
"""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .text import batches, normalize

PARAMS = dict(
    analyzer="char_wb", ngram_range=(1, 4), lowercase=False, strip_accents="unicode"
)


def count(texts, df, tf):
    counter = CountVectorizer(**PARAMS, dtype=np.int32)
    x = counter.fit_transform(texts)
    terms = counter.get_feature_names_out()
    docs = np.bincount(x.indices, minlength=len(terms))
    freq = np.asarray(x.sum(axis=0)).ravel()
    df.update({str(t): int(v) for t, v in zip(terms, docs)})
    tf.update({str(t): int(v) for t, v in zip(terms, freq)})


def from_counts(df, tf, n, min_df=3, max_features=100000):
    """Vocabulary and IDF as scikit-learn would compute them, from aggregated counts."""
    terms = np.array(sorted(df), dtype=object)
    eligible = np.array([df[t] >= min_df for t in terms])
    positions = np.flatnonzero(eligible)
    if len(positions) > max_features:
        freq = np.array([tf[t] for t in terms[eligible]], dtype=np.int64)
        keep = (-freq).argsort()[:max_features]
        positions = np.sort(positions[keep])
    chosen = terms[positions].tolist()
    vectorizer = TfidfVectorizer(
        **PARAMS,
        vocabulary={t: i for i, t in enumerate(chosen)},
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit([""])  # sets up the fixed vocabulary; the IDF is replaced below
    freq = np.array([df[t] for t in chosen], dtype=np.float32)
    idf = np.full_like(freq, n + 1) / (freq + 1)
    np.log(idf, out=idf)
    idf += 1
    vectorizer.idf_ = idf
    return vectorizer


def fit(path, log=print):
    df, tf, n = Counter(), Counter(), 0
    for rows in batches(path, size=20000):
        count([normalize(r["text"]) for r in rows], df, tf)
        n += len(rows)
        if n % 500000 == 0:
            log(f"tf-idf counts: {n:,} names")
    return from_counts(df, tf, n), n
