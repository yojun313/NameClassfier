"""Checks for the numpy KN language model and the classifier. No dataset needed.

python -m pytest tests        # or: python tests/test_ngram_lm.py
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from charlm import CharNgramLM, NamePatternClassifier, normalize  # noqa: E402
from reference_dict_lm import CharNgramLM as ReferenceLM  # noqa: E402

KOREAN = [
    "ji",
    "hoon",
    "min",
    "jun",
    "seo",
    "yeon",
    "kim",
    "lee",
    "park",
    "choi",
    "jung",
    "soo",
    "hye",
    "won",
]
WESTERN = [
    "david",
    "susan",
    "michael",
    "grace",
    "daniel",
    "emma",
    "smith",
    "brown",
    "wilson",
    "taylor",
]


def fake_names(parts, k, seed):
    rng = random.Random(seed)
    return [
        " ".join(
            rng.choice(parts) + rng.choice(parts) for _ in range(rng.choice([2, 3]))
        )
        for _ in range(k)
    ]


def test_matches_reference_implementation():
    train, test = (
        fake_names(KOREAN + WESTERN, 3000, 0),
        fake_names(KOREAN + WESTERN, 300, 1) + ["zzz qq", "x"],
    )
    new, ref = CharNgramLM(7).fit(train), ReferenceLM(7).fit(train)
    for n in (3, 5, 7):
        a = new.logprob(test, n)
        b = np.array([ref.logprob(s, n, "kn") for s in test])
        assert np.abs(a - b).max() < 1e-9, n


def test_unseen_strings_get_finite_logprob():
    lm = CharNgramLM(4).fit(fake_names(KOREAN, 500, 2))
    lp = lm.logprob(
        ["qxz", "kim", ""], 4
    )  # smoothing: unseen characters never get probability 0
    assert np.all(np.isfinite(lp)) and np.all(lp < 0) and lp[1] > lp[0]


def test_normalize():
    assert normalize("Ji-hoon  KIM") == "jihoon kim"
    assert normalize("José Núñez") == "jose nunez"


def test_classifier_separates_toy_classes():
    rng = random.Random(3)
    ko = fake_names(KOREAN, 2000, 4)
    we = fake_names(WESTERN, 2000, 5)
    mix = [
        f"{rng.choice(WESTERN)} {rng.choice(['kim', 'lee', 'park', 'choi'])}"
        for _ in range(2000)
    ]
    D = pd.DataFrame({"norm": ko + we + mix, "y": [1] * 2000 + [0] * 2000 + [2] * 2000})
    D["sub"] = np.where(D.y == 0, "other", "-")
    tr, va = D.sample(frac=0.8, random_state=0), None
    va = D.drop(tr.index)
    clf = NamePatternClassifier(n=5, words_n=5).fit(tr, va)
    pred = clf.predict(["Jihoon Minsoo", "David Smith", "Grace Kim"])
    assert list(pred) == [1, 0, 2], pred


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
