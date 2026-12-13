"""Random job sets for the scheduling experiments.

Time is in integer ticks (1 tick = 1 microsecond).
Each job j has: release time r, budget C (what the scheduler is told),
relative deadline D, absolute deadline d = r + D, value v,
and actual run time p (hidden from the scheduler).
"""
import numpy as np

C_MIN, C_MAX = 100, 4000         # budgets: log-uniform, 0.1 ms to 4 ms
K_MIN, K_MAX = 1.25, 4.0         # relative deadline = budget x U[K_MIN, K_MAX]
DENS_MIN, DENS_MAX = 0.25, 8.0   # value per 100 ticks of budget: log-uniform (32x spread)
SAFE_LO = 0.5                    # "safe" regime: p = budget x U[0.5, 1]  (budget is a WCET)
SIGMA = 0.5                      # "noisy" regime: p = budget x exp(N(0, SIGMA^2))  (budget is an estimate)
REGIMES = ("safe", "noisy")
LOADS = (0.8, 1.2, 1.6, 2.0)


def mean_budget():
    """Mean of the log-uniform budget distribution."""
    return (C_MAX - C_MIN) / np.log(C_MAX / C_MIN)


def mean_runtime(regime):
    if regime == "safe":
        return mean_budget() * (1 + SAFE_LO) / 2
    return mean_budget() * np.exp(SIGMA ** 2 / 2)


def sample_runtime(rng, C, regime):
    C = np.asarray(C, dtype=float)
    if regime == "safe":
        p = np.ceil(C * rng.uniform(SAFE_LO, 1.0, C.shape))
    else:
        p = np.round(C * np.exp(rng.normal(0.0, SIGMA, C.shape)))
    return np.maximum(p, 1).astype(np.int64)


def sample_jobs(rng, n, regime):
    C = np.round(np.exp(rng.uniform(np.log(C_MIN), np.log(C_MAX), n))).astype(np.int64)
    D = np.ceil(C * rng.uniform(K_MIN, K_MAX, n)).astype(np.int64)
    dens = np.exp(rng.uniform(np.log(DENS_MIN), np.log(DENS_MAX), n))
    v = np.maximum(1, np.round(C * dens / 100)).astype(np.int64)
    p = sample_runtime(rng, C, regime)
    return C, D, v, p


def make_instance(seed, regime, load, n_jobs=150):
    """Poisson arrivals with utilisation `load` (= arrival rate x mean actual run time)."""
    rng = np.random.default_rng(seed)
    lam = load / mean_runtime(regime)
    r = np.floor(np.cumsum(rng.exponential(1.0 / lam, n_jobs))).astype(np.int64)
    C, D, v, p = sample_jobs(rng, n_jobs, regime)
    return dict(r=r, C=C, D=D, d=r + D, v=v, p=p,
                regime=regime, load=load, lam=lam, seed=seed)


def seed_for(split, regime, load, i):
    """Separate, repeatable seeds for train / val / test sets."""
    base = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}[split]
    return base + 100_000 * REGIMES.index(regime) + 10_000 * LOADS.index(load) + i
