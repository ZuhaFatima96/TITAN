"""Job sets outside the training distribution (robustness study) and with critical jobs.

make_instance_x(seed, regime, load) with no other options gives exactly
workload.make_instance(seed, regime, load): same random calls in the same order.

Options:
  sigma=0.75            noisy regime: p = C x exp(N(0, sigma^2))       (training: 0.5)
  k_range=(1.05, 2.0)   relative deadline = C x U[k_range]             (training: 1.25..4)
  dens_range=(1, 2)     value density, log-uniform                     (training: 0.25..8)
  c_dist=("pareto", alpha, lo, hi) or ("loguniform", lo, hi)            (training: log-uniform 100..4000)
  burst=4               batch arrivals: batches are Poisson, batch size is geometric with this mean
  crit_frac=0.2         each job is critical (HI) with this probability (drawn last)
The arrival rate is always set from the mean actual run time of the chosen job mix,
so `load` keeps its meaning (offered utilisation).
"""
import numpy as np

from . import workload as W


def mean_budget_x(c_dist=None):
    if c_dist is None:
        return W.mean_budget()
    if c_dist[0] == "loguniform":
        lo, hi = c_dist[1], c_dist[2]
        return (hi - lo) / np.log(hi / lo)
    if c_dist[0] == "pareto":
        a, lo, hi = c_dist[1], c_dist[2], c_dist[3]
        return a * lo ** a * (lo ** (1 - a) - hi ** (1 - a)) / ((a - 1) * (1 - (lo / hi) ** a))
    raise ValueError(c_dist)


def mean_runtime_x(regime, c_dist=None, sigma=None):
    if regime == "safe":
        return mean_budget_x(c_dist) * (1 + W.SAFE_LO) / 2
    s = W.SIGMA if sigma is None else sigma
    return mean_budget_x(c_dist) * np.exp(s ** 2 / 2)


def sample_C(rng, n, c_dist=None):
    if c_dist is None:
        return np.round(np.exp(rng.uniform(np.log(W.C_MIN), np.log(W.C_MAX), n))).astype(np.int64)
    if c_dist[0] == "loguniform":
        return np.round(np.exp(rng.uniform(np.log(c_dist[1]), np.log(c_dist[2]), n))).astype(np.int64)
    if c_dist[0] == "pareto":                      # truncated Pareto, inverse CDF
        a, lo, hi = c_dist[1], c_dist[2], c_dist[3]
        u = rng.uniform(0.0, 1.0, n)
        return np.round(lo / (1.0 - u * (1.0 - (lo / hi) ** a)) ** (1.0 / a)).astype(np.int64)
    raise ValueError(c_dist)


def make_instance_x(seed, regime, load, n_jobs=150, sigma=None, k_range=None, dens_range=None,
                    c_dist=None, burst=None, crit_frac=0.0):
    rng = np.random.default_rng(seed)
    lam = load / mean_runtime_x(regime, c_dist, sigma)
    if burst is None:
        r = np.floor(np.cumsum(rng.exponential(1.0 / lam, n_jobs))).astype(np.int64)
    else:
        sizes = rng.geometric(1.0 / burst, n_jobs)
        starts = np.cumsum(rng.exponential(burst / lam, n_jobs))
        r = np.floor(np.repeat(starts, sizes)[:n_jobs]).astype(np.int64)
    C = sample_C(rng, n_jobs, c_dist)
    k_lo, k_hi = k_range if k_range is not None else (W.K_MIN, W.K_MAX)
    D = np.ceil(C * rng.uniform(k_lo, k_hi, n_jobs)).astype(np.int64)
    d_lo, d_hi = dens_range if dens_range is not None else (W.DENS_MIN, W.DENS_MAX)
    dens = np.exp(rng.uniform(np.log(d_lo), np.log(d_hi), n_jobs))
    v = np.maximum(1, np.round(C * dens / 100)).astype(np.int64)
    Cf = C.astype(float)
    if regime == "safe":
        p = np.ceil(Cf * rng.uniform(W.SAFE_LO, 1.0, n_jobs))
    else:
        p = np.round(Cf * np.exp(rng.normal(0.0, W.SIGMA if sigma is None else sigma, n_jobs)))
    p = np.maximum(p, 1).astype(np.int64)
    inst = dict(r=r, C=C, D=D, d=r + D, v=v, p=p, regime=regime, load=load, lam=lam, seed=seed)
    if crit_frac > 0:
        inst["crit"] = (rng.random(n_jobs) < crit_frac).astype(np.int32)
    return inst
