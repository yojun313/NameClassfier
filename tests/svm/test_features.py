"""Checks of the SVM feature code. No dataset needed.

uv run --group svm python tests/svm/test_features.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from svm import tfidf  # noqa: E402
from svm.profiles import (  # noqa: E402
    CharacterProfiles,
    FoldMap,
    StyleVectorizer,
    add_counts,
    donor,
    empty_counts,
    roman_word,
    scale_features,
)
from svm.roles import RoleVectorizer  # noqa: E402
from svm.text import metric, normalize  # noqa: E402

NAMES = ["Kim Wilson", "Wilson Kim", "Penelope Kim", "Lee Kim", "John Smith"]


def test_normalize():
    assert normalize(" KIM\tMIN ") == "kim min"
    try:
        normalize(" ")
    except ValueError:
        pass
    else:
        raise AssertionError("empty name accepted")


def test_tfidf_from_batches():
    """Counts added up over batches give the same vectorizer as fitting on everything."""
    texts = [
        normalize(s)
        for s in [
            "Kim Min Soo",
            "Min Soo Kim",
            "David Lee",
            "Lee David",
            "John Park",
            "Park John",
        ]
    ]
    df, tf = Counter(), Counter()
    tfidf.count(texts[:2], df, tf)
    tfidf.count(texts[2:], df, tf)
    ours = tfidf.from_counts(df, tf, len(texts), min_df=2, max_features=15)
    ref = TfidfVectorizer(
        **tfidf.PARAMS, min_df=2, max_features=15, sublinear_tf=True, dtype=np.float32
    )
    expected = ref.fit_transform(texts)
    assert np.array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    assert np.allclose(ours.transform(texts).toarray(), expected.toarray(), atol=1e-7)


def base_vectorizer():
    v = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(1, 4), lowercase=False, dtype=np.float32
    )
    return v.fit([n.lower() for n in NAMES])


def test_roles():
    v = base_vectorizer()
    roles = RoleVectorizer(v, {"kim", "lee"})
    raw = v.transform([normalize(s) for s in NAMES])
    assert (raw[0] - raw[1]).nnz == 0, "whole-name TF-IDF ignores word order"
    parts = roles.parts(NAMES)
    # "Kim Wilson": surname first; "Wilson Kim": surname last
    assert parts[2][0].nnz > 0 and parts[3][0].nnz == 0
    assert parts[2][1].nnz == 0 and parts[3][1].nnz > 0
    # "Lee Kim": both ends are surnames; "John Smith": neither
    assert parts[2][3].nnz > 0 and parts[3][3].nnz > 0
    assert parts[2][4].nnz == 0 and parts[3][4].nnz == 0
    x = roles.transform(NAMES)
    assert x.shape[1] == roles.n_features
    assert np.allclose(x.power(2).sum(axis=1), 1)
    assert (x[0] - x[1]).nnz > 0, "role vector separates the two orders"


def test_held_out_profiles():
    """A fold's own counts never change the model used to score it."""
    folds = [empty_counts() for _ in range(3)]
    for f in range(3):
        for kind, word in enumerate(["minsoo", "xiaoming", "daniel"]):
            add_counts(folds[f], kind, [word], 1)
    without_0 = CharacterProfiles.from_counts(
        [folds[1][n] + folds[2][n] for n in range(4)]
    )
    before = without_0.log_probs.copy()
    add_counts(folds[0], 2, ["zzz"], 100)
    after = CharacterProfiles.from_counts([folds[1][n] + folds[2][n] for n in range(4)])
    assert np.array_equal(before, after.log_probs)
    full = CharacterProfiles.from_counts([sum(f[n] for f in folds) for n in range(4)])
    assert not np.array_equal(before, full.log_probs)

    names = [
        "Kim Minsoo",
        "Minsoo Kim",
        "Daniel Minsoo Kim",
        "Xiaoming Wang",
        "Y. M. Lee",
    ]
    raw = without_0.features(names, {"kim", "lee"})
    assert raw[0, 0] == raw[1, 1]
    assert np.all(raw[3, 2:] == 0), "no surname last, no mixed-name scores"
    assert np.all(raw[4, 1:] == 0), "initials are skipped"

    roles = RoleVectorizer(base_vectorizer(), {"kim", "lee"})
    style = StyleVectorizer(roles, without_0, np.ones(6))
    x = style.transform(names)
    size = roles.n_features
    assert x.shape == (len(names), size + 6)
    assert (x[:, :size] - roles.transform(names)).nnz == 0
    assert np.allclose(x[:, size:].toarray(), scale_features(raw, np.ones(6)))


def test_donor_and_words():
    assert roman_word("C.Y.") == "" and roman_word("Éun-ah") == "eun-ah"
    assert donor({"text": "Daniel Minsoo Kim", "pattern_class": 2}, set()) is None
    assert donor({"text": "Daniel Kim", "pattern_class": 2}, set()) == (
        2,
        ("daniel",),
        "daniel",
    )
    row = {"text": "Kim Minsoo", "pattern_class": 1, "group_id": "g"}
    assert donor(row, {"kim"}) == (0, ("minsoo",), "g")


def test_folds():
    folds = FoldMap()
    folds.union("group:a", "given:daniel")
    folds.union("group:b", "given:daniel")
    folds.union("group:b", "given:danny")
    folds.union("group:c", "given:danny")
    assert len({folds.fold(g) for g in "abc"}) == 1, "linked groups share a fold"


def test_metric():
    m = metric(np.array([0, 1, 2]), np.array([0, 2, 2]))
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
