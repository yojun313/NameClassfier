"""Vectorized character n-gram LM with interpolated Kneser-Ney (same math as tests/reference_dict_lm.py, numpy instead of dicts).

Each n-gram of length <= nmax is packed into one int64 (5 bits per character, first character in the high bits),
so counting is np.unique and scoring is np.searchsorted over sorted key arrays. Handles millions of names on a laptop.
"""
import numpy as np

BITS, B = 5, 32
BOS, EOS = 28, 29
V = 28                                         # predictable symbols: a-z, space, EOS (BOS is never predicted)
_LUT = np.zeros(128, dtype=np.int64)
for _i, _c in enumerate("abcdefghijklmnopqrstuvwxyz"):
    _LUT[ord(_c)] = _i + 1
_LUT[ord(" ")] = 27


def encode(names, nmax):
    """Concatenate names as [BOS]*(nmax-1) + chars + [EOS]. Returns (ids, target positions, name index per target)."""
    P = nmax - 1
    raw = np.frombuffer("".join(names).encode("ascii", "replace"), dtype=np.uint8).astype(np.int64)
    chars = _LUT[np.minimum(raw, 127)]
    lens = np.fromiter((len(s) for s in names), dtype=np.int64, count=len(names))
    tot = lens + P + 1
    starts = np.concatenate([[0], np.cumsum(tot)[:-1]])
    ids = np.full(int(tot.sum()), BOS, dtype=np.int64)
    ids[starts + P + lens] = EOS
    # positions of real characters inside the padded array
    name_of_char = np.repeat(np.arange(len(names)), lens)
    offs = np.arange(len(chars)) - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    ids[starts[name_of_char] + P + offs] = chars
    # targets: every real character and the EOS
    name_of_tgt = np.repeat(np.arange(len(names)), lens + 1)
    toffs = np.arange(int((lens + 1).sum())) - np.repeat(np.concatenate([[0], np.cumsum(lens + 1)[:-1]]), lens + 1)
    tgt = starts[name_of_tgt] + P + toffs
    return ids, tgt, name_of_tgt


def gram_keys(ids, tgt, L):
    """Packed key of the length-L gram ending at each target position."""
    k = np.zeros(len(tgt), dtype=np.int64)
    for j in range(L - 1, -1, -1):
        k = (k << BITS) | ids[tgt - j]
    return k


def _lookup(keys, counts, q):
    """counts[q] where q is in keys (sorted), else 0."""
    if len(keys) == 0:
        return np.zeros(len(q), dtype=np.float64)
    i = np.searchsorted(keys, q)
    i[i == len(keys)] = 0
    hit = keys[i] == q
    return np.where(hit, counts[i], 0).astype(np.float64)


def _by_ctx(keys, vals):
    """Group gram keys by their context (key >> BITS): (ctx keys, sum of vals, number of grams)."""
    ctx = keys >> BITS
    u, idx, n = np.unique(ctx, return_index=True, return_counts=True)
    s = np.add.reduceat(vals, idx) if len(vals) else np.zeros(0)
    return u, s.astype(np.float64), n.astype(np.float64)


def _discount(counts):
    n1, n2 = np.sum(counts == 1), np.sum(counts == 2)
    d = n1 / (n1 + 2 * n2) if n1 + n2 else 0.75
    return float(min(max(d, 0.1), 0.95))


class CharNgramLM:
    def __init__(self, nmax=7):
        self.nmax = nmax

    def fit(self, names, weights=None):
        ids, tgt, who = encode(list(names), self.nmax)
        w = None if weights is None else np.asarray(weights, dtype=np.float64)[who]
        self.raw = {}                                       # length L -> (sorted keys, counts)
        for L in range(1, self.nmax + 1):
            k = gram_keys(ids, tgt, L)
            if w is None:
                u, c = np.unique(k, return_counts=True)
                c = c.astype(np.float64)
            else:
                u, inv = np.unique(k, return_inverse=True)
                c = np.bincount(inv, weights=w)
            self.raw[L] = (u, c)
        self.cont = {}                                      # length L -> (keys, N1+(. g)) from distinct (L+1)-grams
        for L in range(1, self.nmax):
            suf = self.raw[L + 1][0] & ((1 << (BITS * L)) - 1)
            u, c = np.unique(suf, return_counts=True)
            self.cont[L] = (u, c.astype(np.float64))
        L = self.nmax
        self.raw_ctx = _by_ctx(*self.raw[L])                # only the highest order uses raw counts
        self.cont_ctx = {L: _by_ctx(*self.cont[L]) for L in self.cont}
        self.d_raw = {L: _discount(self.raw[L][1]) for L in self.raw}
        self.d_cont = {L: _discount(self.cont[L][1]) for L in self.cont}
        return self

    def logprob(self, names, n=None):
        """log P(name) under interpolated KN of order n (<= nmax), one value per name."""
        n = n or self.nmax
        names = list(names)
        ids, tgt, who = encode(names, self.nmax)
        p = np.full(len(tgt), 1.0 / V)
        for L in range(1, n + 1):                           # gram length L = context length L-1
            g = gram_keys(ids, tgt, L)
            ctx = g >> BITS
            if L == n:                                      # highest order of this model: raw counts
                if n == self.nmax:
                    cu, cs, cn = self.raw_ctx
                else:
                    cu, cs, cn = _by_ctx(*self.raw[L])
                num, D = _lookup(*self.raw[L], g), self.d_raw[L]
            else:
                cu, cs, cn = self.cont_ctx[L]
                num, D = _lookup(*self.cont[L], g), self.d_cont[L]
            den, types = _lookup(cu, cs, ctx), _lookup(cu, cn, ctx)
            ok = den > 0
            p = np.where(ok, np.maximum(num - D, 0) / np.where(ok, den, 1) + D * types / np.where(ok, den, 1) * p, p)
        return np.bincount(who, weights=np.log(p), minlength=len(names))
