"""Reference implementation (plain dicts) of the interpolated Kneser-Ney char LM.
Used only by the tests to check that charlm/ngram_lm.py (numpy) computes the same probabilities."""

import math
from collections import Counter, defaultdict

BOS, EOS = "^", "$"
V = 28  # predictable symbols: a-z, space, $


class CharNgramLM:
    def __init__(self, nmax=7):
        self.nmax = nmax

    # ------------------------------------------------------------------ training
    def fit(self, strings):
        P = self.nmax - 1
        cnt = Counter()
        for s in strings:
            s = BOS * P + s + EOS
            for i in range(P, len(s)):
                for k in range(self.nmax):
                    cnt[s[i - k : i + 1]] += 1
        self.cnt = cnt
        tot, typ = defaultdict(int), defaultdict(int)
        for g, c in cnt.items():
            tot[g[:-1]] += c
            typ[g[:-1]] += 1
        self.tot, self.typ = dict(tot), dict(typ)
        self._kn_ready = False
        return self

    def _prepare_kn(self):
        """Continuation counts N1+(. g) for every gram g shorter than nmax, and count-of-count discounts."""
        cont = Counter()
        for g in self.cnt:
            if len(g) >= 2:
                cont[g[1:]] += 1
        ctot, ctyp = defaultdict(int), defaultdict(int)
        for g, c in cont.items():
            ctot[g[:-1]] += c
            ctyp[g[:-1]] += 1
        self.cont, self.ctot, self.ctyp = cont, dict(ctot), dict(ctyp)

        def discount(counter, k):
            n1 = sum(1 for g, c in counter.items() if len(g) == k and c == 1)
            n2 = sum(1 for g, c in counter.items() if len(g) == k and c == 2)
            d = n1 / (n1 + 2 * n2) if n1 + n2 else 0.75
            return min(max(d, 0.1), 0.95)  # keep some mass for unseen characters

        self.d_raw = {k: discount(self.cnt, k) for k in range(1, self.nmax + 1)}
        self.d_cont = {k: discount(cont, k) for k in range(1, self.nmax)}
        self._kn_ready = True

    # ------------------------------------------------------------------ scoring
    def prob(self, s, i, n, smoothing="wb", k_add=0.1):
        """P(s[i] | up to n-1 preceding characters of the padded string s)."""
        c = s[i]
        if smoothing == "wb":
            p = 1.0 / V
            for k in range(n):  # context length 0 .. n-1
                ctx = s[i - k : i]
                t = self.tot.get(ctx)
                if t is None:
                    break
                T = self.typ[ctx]
                p = (self.cnt.get(ctx + c, 0) + T * p) / (t + T)
            return p
        if smoothing == "kn":
            if not self._kn_ready:
                self._prepare_kn()
            p = 1.0 / V
            for k in range(n):
                ctx = s[i - k : i]
                if k == n - 1:  # highest order: raw counts
                    den, types, num, D = (
                        self.tot.get(ctx),
                        self.typ.get(ctx),
                        self.cnt.get(ctx + c, 0),
                        self.d_raw[k + 1],
                    )
                else:  # lower orders: continuation counts
                    den, types, num, D = (
                        self.ctot.get(ctx),
                        self.ctyp.get(ctx),
                        self.cont.get(ctx + c, 0),
                        self.d_cont[k + 1],
                    )
                if not den:
                    continue
                p = max(num - D, 0.0) / den + D * types / den * p
            return p
        for k in range(n - 1, -1, -1):  # add-k on the longest seen context
            ctx = s[i - k : i]
            t = self.tot.get(ctx)
            if t is not None:
                return (self.cnt.get(ctx + c, 0) + k_add) / (t + k_add * V)
        return 1.0 / V

    def logprob(self, s, n, smoothing="wb"):
        P = self.nmax - 1
        s = BOS * P + s + EOS
        return sum(math.log(self.prob(s, i, n, smoothing)) for i in range(P, len(s)))
