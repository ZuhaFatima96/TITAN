"""Fine-tune the scorer on the real objective (value / clairvoyant optimum) with evolution strategies.

No gradients through the simulator are needed: each candidate weight vector runs the
same batch of episodes, candidates are ranked, and the weights move toward the better
ones (antithetic sampling, rank-based fitness, Adam step; Salimans et al. 2017 style).
The guard stays on, so the scorer is only used in overload, as in the final system.
"""
from multiprocessing import get_context

import numpy as np

from .model import FloatScorer, LinearScorer
from .policies import Guarded
from .simulator import simulate
from .workload import make_instance


def flatten(p):
    return np.concatenate([np.asarray(p[k], float).ravel() for k in p])


def unflatten(theta, like):
    out, i = {}, 0
    for k in like:
        n = like[k].size
        out[k] = theta[i:i + n].reshape(like[k].shape).copy()
        i += n
    return out


def fitness(args):
    """Mean value ratio of one weight vector over a list of (seed, regime, load, opt) episodes."""
    theta, like, episodes, delta, latency, guard_noisy = args
    params = unflatten(theta, like)
    scorer = LinearScorer(params) if "w" in params else FloatScorer(params)
    total = 0.0
    for seed, regime, load, opt in episodes:
        pol = Guarded(scorer, guard_noisy=guard_noisy)
        out = simulate(make_instance(seed, regime, load), pol, delta=delta, latency=latency)
        total += out["value"] / opt
    return total / len(episodes)


def es_train(p0, pool, iters=150, pop=24, sigma=0.05, lr=0.02, batch=16, seed=0,
             workers=2, delta=5, latency=3, guard_noisy=False, val=None, val_every=10, log=None):
    """pool / val: lists of (seed, regime, load, opt). Returns (best params on val, info).
    Search runs in a rescaled space: each weight matrix is divided by its own RMS size,
    so sigma and lr are relative changes (5% and 2% by default)."""
    like = {k: np.asarray(v, float) for k, v in p0.items()}
    scale = np.concatenate([np.full(like[k].size, max(0.05, float(np.sqrt(np.mean(like[k] ** 2))))) for k in like])
    theta = flatten(p0) / scale
    rng = np.random.default_rng(seed)
    m1 = np.zeros_like(theta)
    m2 = np.zeros_like(theta)
    groups = {}
    for ep in pool:                                   # stratify batches by (regime, load)
        groups.setdefault((ep[1], ep[2]), []).append(ep)
    keys = sorted(groups)
    per_group = max(1, batch // len(keys))
    history, best = [], (-1.0, theta.copy(), -1)
    half = pop // 2
    with get_context("fork").Pool(workers) as P:
        for it in range(iters + 1):
            if val is not None and it % val_every == 0:
                shards = [val[i::workers] for i in range(workers)]
                fits_v = P.map(fitness, [(theta * scale, like, s, delta, latency, guard_noisy) for s in shards])
                vfit = float(sum(f * len(s) for f, s in zip(fits_v, shards)) / len(val))
                if vfit > best[0]:
                    best = (vfit, theta.copy(), it)
                history.append(dict(it=it, val=vfit))
                if log:
                    log(history[-1])
            if it == iters:
                break
            eps = [groups[k][j] for k in keys for j in rng.choice(len(groups[k]), per_group, replace=False)]
            noise = rng.standard_normal((half, theta.size))
            cands = [theta + sigma * n for n in noise] + [theta - sigma * n for n in noise]
            fits = np.array(P.map(fitness, [(c * scale, like, eps, delta, latency, guard_noisy) for c in cands]))
            ranks = fits.argsort().argsort() / (len(fits) - 1) - 0.5
            grad = ((ranks[:half] - ranks[half:])[:, None] * noise).sum(0) / (pop * sigma)
            m1 = 0.9 * m1 + 0.1 * grad
            m2 = 0.999 * m2 + 0.001 * grad ** 2
            step = it + 1
            theta = theta + lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-8)
            history.append(dict(it=it, batch_mean=float(fits.mean()), batch_max=float(fits.max())))
    return unflatten(best[1] * scale, like), dict(history=history, best_val=best[0], best_iter=best[2])
