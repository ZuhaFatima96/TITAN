"""Collect training states: run a behaviour policy, and at every decision where the
guard fails, record the integer features and the votes of teachers A, B and C."""
import numpy as np

from .features import guard_scan, state_feats
from .simulator import simulate
from .teachers import label
from .workload import REGIMES, make_instance

DELTA = 5       # context-switch cost (ticks = us)
LATENCY = 3     # decision cost (ticks); about what the FPGA co-processor needs


def make_policy(spec):
    from .policies import Guarded, Reject
    if spec == "reject":
        return Reject()
    if isinstance(spec, dict) and spec.get("kind") == "student":
        from .model import FloatScorer
        return Guarded(FloatScorer(spec["params"]))
    raise ValueError(spec)


def collect_episode(args):
    """args = (seed, regime, load, behaviour spec, K). Returns a list of records."""
    seed, regime, load, spec, K = args
    inst = make_instance(seed, regime, load)
    rng = np.random.default_rng(seed + 17)
    recs = []

    def hook(view, job):
        lax, margin, total = guard_scan(view.t, view.ids, view.C, view.d, view.e)
        if margin >= 0:
            return
        S, X, g = state_feats(view, lax, margin, total)
        votes = label(view, inst, rng, K=K)
        recs.append(dict(S=S, X=X, g=g, A=votes["A"], B=votes["B"], C=votes["C"],
                         regime=REGIMES.index(regime), load=load, seed=seed, t=view.t))

    simulate(inst, make_policy(spec), delta=DELTA, latency=LATENCY, on_decision=hook)
    return recs


def pack(recs, nmax=None):
    """Pad a list of records into arrays. Masks mark real jobs."""
    n = np.array([len(r["S"]) for r in recs])
    nmax = nmax or int(n.max())
    B = len(recs)
    S = np.zeros((B, nmax, 4), np.int16)
    X = np.zeros((B, nmax, 4), np.int16)
    G = np.zeros((B, 4), np.int16)
    votes = {k: np.zeros((B, nmax), np.float32) for k in "ABC"}
    for i, r in enumerate(recs):
        k = len(r["S"])
        S[i, :k] = r["S"]
        X[i, :k] = r["X"]
        G[i] = r["g"]
        for m in "ABC":
            votes[m][i, :k] = r[m]
    mask = np.arange(nmax)[None, :] < n[:, None]
    meta = np.array([(r["regime"], r["load"], r["seed"], r["t"]) for r in recs], dtype=np.float64)
    return dict(S=S, X=X, G=G, mask=mask, n=n, meta=meta,
                vA=votes["A"], vB=votes["B"], vC=votes["C"])
