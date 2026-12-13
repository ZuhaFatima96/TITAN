"""Integer version of the scorer: exactly what the FPGA computes.

All scales are powers of two, so every rescale is a shift.
  inputs:   8-bit ints, real value = int / 2^6
  weights:  8-bit ints (-127..127), real value = int / 2^eW (one eW per matrix)
  phi, h:   8-bit ints (0..127) after ReLU, real value = int / 2^e (e from calibration)
  sums:     32-bit ints; the pre-activation of h uses one common exponent EZ
Rounding: add half then arithmetic shift right (round half up). Clamp after rounding.
"""
import json

import numpy as np

from .model import SCALE

IN_EXP = 6          # integer features = real * 2^6  (matches model.SCALE = 1/64)
MAX_EXP = 12        # cap on weight exponents keeps sums small


def pow2_exp(maxabs, limit=127.0):
    """Largest e with maxabs * 2^e <= limit."""
    if maxabs <= 0:
        return MAX_EXP
    return int(min(MAX_EXP, np.floor(np.log2(limit / maxabs))))


def shift_round(x, k):
    """Round-half-up right shift by k (k > 0); left shift for k <= 0. Works on int64 arrays."""
    if k > 0:
        return (x + (1 << (k - 1))) >> k
    return x << (-k)


def calib_ranges(p, data, n=20000, q=99.99):
    """Upper percentiles of phi and pre-activation h on real training states."""
    from .model import as_float, forward
    idx = np.arange(min(n, len(data["S"])))
    S, X, G, M = as_float(data, idx)
    _, (_, _, _, _, _, Phi, _, Z, Hd) = forward(p, S, X, G, M)
    phi_max = np.percentile(Phi[M], q)
    h_max = np.percentile(Hd[M], q)
    return float(phi_max), float(h_max)


class IntModel:
    """Quantised weights, shift amounts, and the bit-exact integer forward pass."""

    def __init__(self, p, phi_max, h_max):
        self.e = {}
        self.W = {}
        for k in ("Ws", "Wa", "Wb", "Wc", "Wd", "wo"):
            ek = pow2_exp(np.abs(p[k]).max())
            self.e[k] = ek
            self.W[k] = np.clip(np.round(p[k] * 2.0 ** ek), -127, 127).astype(np.int64)
        e_s = self.e["Ws"] + IN_EXP                       # exponent of Ws s + bs
        self.e_phi = min(pow2_exp(phi_max), e_s)          # keeps the phi shift >= 0
        self.W["bs"] = np.round(p["bs"] * 2.0 ** e_s).astype(np.int64)
        self.sh_phi = e_s - self.e_phi                    # right shift to get phi
        terms = dict(a=self.e["Wa"] + self.e_phi, b=self.e["Wb"] + self.e_phi,
                     c=self.e["Wc"] + IN_EXP, d=self.e["Wd"] + IN_EXP)
        self.EZ = max(terms.values())
        self.sh = {k: self.EZ - v for k, v in terms.items()}  # left shifts to the common exponent
        self.W["b"] = np.round(p["b"] * 2.0 ** self.EZ).astype(np.int64)
        self.e_h = min(pow2_exp(h_max), self.EZ)          # keeps the h shift >= 0
        self.sh_h = self.EZ - self.e_h                    # right shift to get h

    # ---- the three hardware operations ----
    def arrive(self, s):
        """Job arrival: static features -> (phi, a). phi is kept for the pooled sum, a is stored."""
        acc = self.W["Ws"] @ np.asarray(s, np.int64) + self.W["bs"]
        phi = np.clip(shift_round(acc, self.sh_phi), 0, 127)
        a = (self.W["Wa"] @ phi) << self.sh["a"]
        return phi, a

    def base(self, P, g):
        """Once per decision: u = Wb P + Wc g + b at the common exponent."""
        return (((self.W["Wb"] @ np.asarray(P, np.int64)) << self.sh["b"])
                + ((self.W["Wc"] @ np.asarray(g, np.int64)) << self.sh["c"]) + self.W["b"])

    def score(self, a, x, u):
        """One job: returns (score, h)."""
        z = a + ((self.W["Wd"] @ np.asarray(x, np.int64)) << self.sh["d"]) + u
        h = np.clip(shift_round(z, self.sh_h), 0, 127)
        return int(self.W["wo"] @ h), h, z

    def __call__(self, S, X, g):
        """Same interface as model.FloatScorer: pick a job index (first highest score wins)."""
        best, best_s = 0, None
        phis, As = zip(*(self.arrive(s) for s in S))
        u = self.base(np.sum(phis, axis=0), g)
        for k, (a, x) in enumerate(zip(As, X)):
            s, _, _ = self.score(a, x, u)
            if best_s is None or s > best_s:
                best, best_s = k, s
        return best

    def to_dict(self):
        return dict(e=self.e, e_phi=self.e_phi, e_h=self.e_h, sh_phi=self.sh_phi, sh=self.sh,
                    EZ=self.EZ, sh_h=self.sh_h, W={k: v.tolist() for k, v in self.W.items()})

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_json(cls, path):
        """Load a model written by save()."""
        with open(path) as f:
            dct = json.load(f)
        q = cls.__new__(cls)
        q.e, q.e_phi, q.e_h, q.sh_phi = dct["e"], dct["e_phi"], dct["e_h"], dct["sh_phi"]
        q.sh, q.EZ, q.sh_h = dct["sh"], dct["EZ"], dct["sh_h"]
        q.W = {k: np.array(v, dtype=np.int64) for k, v in dct["W"].items()}
        return q


def float_params_from_int(q):
    """The real-valued weights the integer model stands for (for QAT checks)."""
    p = {k: q.W[k] / 2.0 ** q.e[k] for k in ("Ws", "Wa", "Wb", "Wc", "Wd", "wo")}
    p["bs"] = q.W["bs"] / 2.0 ** (q.e["Ws"] + IN_EXP)
    p["b"] = q.W["b"] / 2.0 ** q.EZ
    return p
