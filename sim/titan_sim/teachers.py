"""Teachers that say which pending job to run next.

At a decision point, a teacher solves "best subset" (opt.py) for the pending jobs
(released now, with their remaining work) plus some future jobs, then runs EDF on the
chosen set: the action is the chosen pending job with the earliest deadline.

  A  clairvoyant: true remaining run times and the real future arrivals (one solve).
  B  sample-and-solve: K guesses of the remaining run times and of future arrivals,
     each solved exactly; the votes over K guesses are the label. Uses only what a
     real scheduler could know (Bent & Van Hentenryck style consensus).
  C  like B but without future arrivals (only the jobs already here).
"""
import numpy as np
from scipy.stats import truncnorm

from .opt import best_subset
from .workload import SAFE_LO, SIGMA, sample_jobs

W_CAP = 6000      # look-ahead window cap in ticks


def sample_remaining(rng, C, e, regime, K):
    """K guesses of each pending job's remaining run time, given it has run e ticks and is not done."""
    C = np.asarray(C, dtype=float)
    e = np.asarray(e, dtype=float)
    if regime == "safe":
        lo = np.maximum(SAFE_LO, e / C)
        p = np.ceil(C * rng.uniform(lo, 1.0, size=(K, len(C))))
    else:
        a = np.where(e > 0, np.log(np.maximum(e + 0.5, 1e-9) / C) / SIGMA, -np.inf)
        z = truncnorm.rvs(a, np.inf, size=(K, len(C)), random_state=rng)
        p = np.round(C * np.exp(SIGMA * z))
    p = np.maximum(p, e + 1)
    return (p - e).astype(np.int64)


def sample_future(rng, t, window, lam, regime):
    m = rng.poisson(lam * window)
    if m == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z
    rel = t + 1 + np.floor(rng.uniform(0, window, m)).astype(np.int64)
    C, D, v, p = sample_jobs(rng, m, regime)
    return rel, rel + D, p, v


def _first_chosen(chosen_pending):
    """Pending jobs are in EDF order, so the first chosen one has the earliest deadline."""
    hits = np.nonzero(chosen_pending)[0]
    return int(hits[0]) if len(hits) else -1


def label(view, inst, rng, K=8, modes=("A", "B", "C")):
    """Vote counts over the pending jobs (EDF order) for each teacher in `modes`."""
    ids = view.ids
    t = view.t
    n = len(ids)
    C = np.array([view.C[j] for j in ids], dtype=np.int64)
    e = np.array([view.e[j] for j in ids], dtype=np.int64)
    d = np.array([view.d[j] for j in ids], dtype=np.int64)
    v = np.array([view.v[j] for j in ids], dtype=np.int64)
    window = int(min(d.max() - t, W_CAP))
    rel_now = np.full(n, t, dtype=np.int64)
    out = {}

    if "A" in modes:
        votes = np.zeros(n)
        p_true = np.array([inst["p"][j] for j in ids], dtype=np.int64)
        lo, hi = view.nxt, np.searchsorted(inst["r"], t + window, side="right")
        fr, fd, fp, fv = (inst[k][lo:hi] for k in ("r", "d", "p", "v"))
        chosen, _, _ = best_subset(np.concatenate([rel_now, fr]), np.concatenate([d, fd]),
                                   np.concatenate([p_true - e, fp]), np.concatenate([v, fv]),
                                   gap=1e-4, time_limit=5.0)
        k = _first_chosen(chosen[:n])
        if k >= 0:
            votes[k] = 1
        out["A"] = votes

    for mode in ("B", "C"):
        if mode not in modes:
            continue
        votes = np.zeros(n)
        rem = sample_remaining(rng, C, e, view.regime, K)
        for s in range(K):
            if mode == "B":
                fr, fd, fp, fv = sample_future(rng, t, window, view.lam, view.regime)
            else:
                fr = fd = fp = fv = np.zeros(0, dtype=np.int64)
            chosen, _, _ = best_subset(np.concatenate([rel_now, fr]), np.concatenate([d, fd]),
                                       np.concatenate([rem[s], fp]), np.concatenate([v, fv]),
                                       gap=1e-4, time_limit=5.0)
            k = _first_chosen(chosen[:n])
            if k >= 0:
                votes[k] += 1
        out[mode] = votes
    return out
