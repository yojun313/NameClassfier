"""3-class name-pattern classifier built from character n-gram language models.

Classes: 0 non-Korean, 1 Korean, 2 Western given name + Korean surname.

  1. Whole-name LMs   one Kneser-Ney char LM per class -> log P(name | class).
                      Class 0 is a prior-weighted mixture of Chinese-sphere / Japanese / other sub-LMs.
  2. Per-word scores  Korean-word LM vs foreign-word LM -> log-likelihood ratio per word, aggregated into 7 features.
  3. Calibration      multinomial logistic regression on 2 whole-name ratios + 7 per-word features,
                      fitted on validation -> P(0), P(1), P(2).
"""

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ngram_lm import CharNgramLM
from .normalize import normalize

CHINESE_SPHERE = {"CN", "TW", "HK", "MO", "SG", "MY"}


def subgroup(y, country):
    """Sub-LM key for one row: class-0 names are split by source country, other classes are one group."""
    if y != 0:
        return "-"
    if country in CHINESE_SPHERE:
        return "chinese_sphere"
    return "japanese" if country == "JP" else "other"


class WholeNameLMs:
    """Step 1: one char LM per class (class 0 optionally a mixture of sub-LMs)."""

    def __init__(self, nmax=7, mixture=True, dedup=False):
        self.nmax, self.mixture, self.dedup = nmax, mixture, dedup

    def fit(self, D):
        """D: DataFrame with columns norm, y, sub."""
        self.lms, self.prior = {}, {}
        keys = D.y.astype(str) + "|" + (D["sub"] if self.mixture else "-")
        for key, g in D.groupby(keys):
            y, sub = key.split("|")
            names = g.norm.unique() if self.dedup else g.norm.values
            self.lms[(int(y), sub)] = CharNgramLM(self.nmax).fit(names)
            self.prior[(int(y), sub)] = len(names)
        for y in (0, 1, 2):
            tot = sum(v for k, v in self.prior.items() if k[0] == y)
            for k in [k for k in self.prior if k[0] == y]:
                self.prior[k] = np.log(self.prior[k] / tot)
        return self

    def loglik(self, norms, n=None):
        """(N, 3) array of log P(name | class)."""
        n = n or self.nmax
        norms = list(norms)
        out = np.zeros((len(norms), 3))
        for y in (0, 1, 2):
            parts = [
                self.prior[k] + self.lms[k].logprob(norms, n)
                for k in self.lms
                if k[0] == y
            ]
            out[:, y] = logsumexp(np.vstack(parts), axis=0)
        return out


class PerWordScores:
    """Step 2: per-word log-likelihood ratio, Korean-word LM vs foreign-word LM.
    A class-2 name ("Isaac Jang") has one strongly foreign word and one strongly Korean word."""

    def __init__(self, nmax=7):
        self.nmax = nmax

    def fit(self, D):
        words = lambda names: [w for s in names for w in s.split()]
        self.korean = CharNgramLM(self.nmax).fit(words(D.norm[D.y == 1].unique()))
        self.foreign = CharNgramLM(self.nmax).fit(words(D.norm[D.y == 0].unique()))
        return self

    def word_scores(self, norms, n=None):
        """List of per-word scores for each name (positive = Korean-like word)."""
        n = n or self.nmax
        split = [s.split() or [""] for s in norms]
        flat = [w for ws in split for w in ws]
        r = self.korean.logprob(flat, n) - self.foreign.logprob(flat, n)
        out, i = [], 0
        for ws in split:
            out.append(r[i : i + len(ws)])
            i += len(ws)
        return out

    def features(self, norms, n=None):
        """(N, 7): max, min, mean, first word, last word, number of Korean-like words, number of words."""
        n = n or self.nmax
        split = [s.split() or [""] for s in norms]
        who = np.repeat(np.arange(len(split)), [len(t) for t in split])
        flat = [w for ws in split for w in ws]
        s = pd.Series(
            self.korean.logprob(flat, n) - self.foreign.logprob(flat, n)
        ).groupby(who)
        return np.c_[
            s.max().values,
            s.min().values,
            s.mean().values,
            s.first().values,
            s.last().values,
            s.apply(lambda v: (v > 0).sum()).values,
            s.size().values.astype(float),
        ]


def feature_matrix(ll, word_feats=None):
    """2 whole-name log-likelihood ratios (class 1 vs 0, class 2 vs 0) [+ 7 per-word features]."""
    f = np.c_[ll[:, 1] - ll[:, 0], ll[:, 2] - ll[:, 0]]
    return f if word_feats is None else np.c_[f, word_feats]


def make_calibrator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e4, max_iter=2000))


class NamePatternClassifier:
    """End-to-end model: fit LMs on train, calibration on validation, then predict_proba on raw name strings."""

    def __init__(self, n=7, words_n=7, mixture=True, dedup=False):
        self.n, self.words_n = n, words_n
        self.whole = WholeNameLMs(n, mixture, dedup)
        self.words = PerWordScores(words_n) if words_n else None

    def _features(self, norms):
        ll = self.whole.loglik(norms, self.n)
        return feature_matrix(
            ll, self.words.features(norms, self.words_n) if self.words else None
        )

    def fit(self, train, validation):
        """train / validation: DataFrames with columns norm, y, sub (see scripts/run_experiment.py:load)."""
        self.whole.fit(train)
        if self.words:
            self.words.fit(train)
        self.calibrator = make_calibrator().fit(
            self._features(validation.norm.values), validation.y.values
        )
        return self

    def predict_proba(self, names, normalized=False):
        norms = list(names) if normalized else [normalize(x) for x in names]
        return self.calibrator.predict_proba(self._features(norms))

    def predict(self, names, normalized=False):
        return self.predict_proba(names, normalized).argmax(1)
