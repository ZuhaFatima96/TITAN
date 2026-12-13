"""ES fine-tuning, same algorithm and random numbers as es.py, but the fitness runs the C
simulator (fastsim). fastsim gives the same values as simulator.py, so with the same seed this
reproduces es.es_train; it is just ~100x faster. Runs in one process (run several ES runs side by side).
"""
import numpy as np

from . import fastsim as F
from .es import flatten, unflatten
from .workload import make_instance

_INST = {}


def instance(seed, regime, load):
    key = (seed, regime, load)
    if key not in _INST:
        _INST[key] = make_instance(seed, regime, load)
    return _INST[key]


def policy_spec(params, guard_noisy=False, mc=False):
    if "w" in params:
        return F.spec_linear(params["w"], guard_noisy=guard_noisy, mc=mc)
    return F.spec_float(params, guard_noisy=guard_noisy, mc=mc)


def fitness(params, episodes, delta=5, latency=3, guard_noisy=False):
    sp = policy_spec(params, guard_noisy)
    tot = 0.0
    for seed, regime, load, opt in episodes:
        tot += F.run(instance(seed, regime, load), sp, delta=delta, latency=latency)["value"] / opt
    return tot / len(episodes)


def es_train(p0, pool, iters=150, pop=24, sigma=0.05, lr=0.02, batch=16, seed=0,
             delta=5, latency=3, guard_noisy=False, val=None, val_every=10, log=None):
    """Same as es.es_train (workers are not needed here)."""
    like = {k: np.asarray(v, float) for k, v in p0.items()}
    scale = np.concatenate([np.full(like[k].size, max(0.05, float(np.sqrt(np.mean(like[k] ** 2))))) for k in like])
    theta = flatten(p0) / scale
    rng = np.random.default_rng(seed)
    m1 = np.zeros_like(theta)
    m2 = np.zeros_like(theta)
    groups = {}
    for ep in pool:
        groups.setdefault((ep[1], ep[2]), []).append(ep)
    keys = sorted(groups)
    per_group = max(1, batch // len(keys))
    history, best = [], (-1.0, theta.copy(), -1)
    half = pop // 2
    for it in range(iters + 1):
        if val is not None and it % val_every == 0:
            vfit = fitness(unflatten(theta * scale, like), val, delta, latency, guard_noisy)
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
        fits = np.array([fitness(unflatten(c * scale, like), eps, delta, latency, guard_noisy) for c in cands])
        ranks = fits.argsort().argsort() / (len(fits) - 1) - 0.5
        grad = ((ranks[:half] - ranks[half:])[:, None] * noise).sum(0) / (pop * sigma)
        m1 = 0.9 * m1 + 0.1 * grad
        m2 = 0.999 * m2 + 0.001 * grad ** 2
        step = it + 1
        theta = theta + lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-8)
        history.append(dict(it=it, batch_mean=float(fits.mean()), batch_max=float(fits.max())))
    return unflatten(best[1] * scale, like), dict(history=history, best_val=best[0], best_iter=best[2])
