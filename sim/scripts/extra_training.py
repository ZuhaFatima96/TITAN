"""Extra training runs (all with the fast C fitness, titan_sim/es_fast.py).

  python scripts/extra_training.py overrun     # overrun input vs none, warm start, 3 seeds each (~2 min)
  python scripts/extra_training.py sizes       # H = 4, 8, 32: imitation + ES, 3 seeds each (~6 min)

Overrun experiment: both arms start from the final network (ES from teacher A, seed 3).
  "with overrun": the network gets a 5th per-job input, max(e - C, 0) >> 5, whose weights start at 0
                  (so it starts as exactly the final network).
  "control":      same ES run without the new input.
Same ES settings as the main runs (pop 32, sigma 5%, lr 0.02, batch 24, 200 iterations, best on validation).
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "out")

from titan_sim import fastsim as F                    # noqa: E402
from titan_sim import model as M                      # noqa: E402
from titan_sim.es_fast import es_train, instance      # noqa: E402

ES = dict(iters=200, pop=32, sigma=0.05, lr=0.02, batch=24, guard_noisy=False, val_every=10)


def opt_list(name):
    df = pd.read_csv(os.path.join(OUT, "opt_%s.csv" % name))
    return [(int(r.seed), r.regime, float(r.load), float(r.opt)) for r in df.itertuples()]


def test_ratios(spec, episodes):
    """Value / optimum on each episode."""
    return np.array([F.run(instance(s, rg, ld), spec)["value"] / o for s, rg, ld, o in episodes])


def with_overrun_input(p):
    q = {k: np.array(v, float) for k, v in p.items()}
    q["Wd"] = np.concatenate([q["Wd"], np.zeros((q["Wd"].shape[0], 1))], axis=1)
    return q


def run_overrun(seeds=(11, 12, 13)):
    pool, val, test = opt_list("es_pool"), opt_list("es_val"), opt_list("test")
    start = pickle.load(open(os.path.join(OUT, "final_float_params.pkl"), "rb"))["network"]
    res = {}
    for arm, p0 in (("control", start), ("overrun", with_overrun_input(start))):
        for s in seeds:
            t0 = time.time()
            p, info = es_train(p0, pool, seed=s, val=val, **ES)
            r = test_ratios(F.spec_float(p, guard_noisy=False), test)
            res[(arm, s)] = dict(params=p, info=info, test=r)
            print("%-8s seed %d: val %.4f (it %d), test %.4f  [%.0f s]"
                  % (arm, s, info["best_val"], info["best_iter"], r.mean(), time.time() - t0), flush=True)
    pickle.dump(res, open(os.path.join(OUT, "overrun_es.pkl"), "wb"))
    return res


def imitation_data():
    d = dict(np.load(os.path.join(OUT, "labels_iter0.npz")))
    nmax = int(d["n"].max())
    for k in ("S", "X", "mask", "vA", "vB", "vC"):
        d[k] = d[k][:, :nmax]
    ep = d["meta"][:, 2] % 10_000
    return {k: v[ep < 14] for k, v in d.items()}, {k: v[ep >= 14] for k, v in d.items()}


def run_sizes(Hs=(4, 8, 32), seeds=(1, 2, 3)):
    pool, val, test = opt_list("es_pool"), opt_list("es_val"), opt_list("test")
    train, vald = imitation_data()
    res = {}
    for H in Hs:
        t0 = time.time()
        p0, hist = M.train(train, teacher="A", epochs=40, batch=256, lr=3e-3, seed=0, H=H, val=vald)
        print("H=%d imitation: val agree %.3f [%.0f s]" % (H, hist[-1]["val_agree"], time.time() - t0), flush=True)
        for s in seeds:
            t0 = time.time()
            p, info = es_train(p0, pool, seed=s, val=val, **ES)
            r = test_ratios(F.spec_float(p, guard_noisy=False), test)
            res[(H, s)] = dict(params=p, info=info, test=r, imitation=p0)
            print("H=%d seed %d: val %.4f (it %d), test %.4f  [%.0f s]"
                  % (H, s, info["best_val"], info["best_iter"], r.mean(), time.time() - t0), flush=True)
    pickle.dump(res, open(os.path.join(OUT, "size_es.pkl"), "wb"))
    return res


def quantize(p):
    """int8 model from float params, calibrated as pipeline.step_quantize does
    (48 training episodes, seeds 140-145 of every regime and load). Returns (IntModel, agreement)."""
    from titan_sim.data import DELTA, LATENCY
    from titan_sim.model import FloatScorer
    from titan_sim.policies import Guarded
    from titan_sim.quant import IntModel, calib_ranges
    from titan_sim.simulator import simulate
    from titan_sim.workload import LOADS, REGIMES, make_instance, seed_for
    S_, X_, G_ = [], [], []
    base = FloatScorer(p)
    nx = p["Wd"].shape[1]

    def tap(S, X, g):
        S_.append(np.array(S)); X_.append(np.array(X)); G_.append(np.array(g))
        return base(S, X, g)
    for rg in REGIMES:
        for ld in LOADS:
            for i in range(140, 146):
                simulate(make_instance(seed_for("train", rg, ld, i), rg, ld),
                         Guarded(tap, guard_noisy=False, overrun=nx > 4), delta=DELTA, latency=LATENCY)
    n = max(len(s) for s in S_)
    calib = dict(S=np.zeros((len(S_), n, 4)), X=np.zeros((len(S_), n, nx)), G=np.array(G_),
                 mask=np.zeros((len(S_), n), bool))
    for k, (S, X) in enumerate(zip(S_, X_)):
        calib["S"][k, :len(S)] = S
        calib["X"][k, :len(X)] = X
        calib["mask"][k, :len(S)] = True
    q = IntModel(p, *calib_ranges(p, calib, n=len(S_)))
    agree = float(np.mean([q(S, X, g) == base(S, X, g) for S, X, g in zip(S_, X_, G_)]))
    return q, agree


def run_sizes_seeded(Hs=(4, 8, 16, 32), seeds=(1, 2, 3, 4, 5)):
    """Size sweep where each run has its own imitation start too (imitation seed = ES seed),
    so the spread across seeds includes both sources of randomness."""
    pool, val, test = opt_list("es_pool"), opt_list("es_val"), opt_list("test")
    train, vald = imitation_data()
    res = {}
    for H in Hs:
        for s in seeds:
            t0 = time.time()
            p0, hist = M.train(train, teacher="A", epochs=40, batch=256, lr=3e-3, seed=s, H=H, val=vald)
            p, info = es_train(p0, pool, seed=s, val=val, **ES)
            r = test_ratios(F.spec_float(p, guard_noisy=False), test)
            res[(H, s)] = dict(params=p, info=info, test=r, imitation_agree=hist[-1]["val_agree"])
            print("H=%d seed %d: imitation agree %.3f, val %.4f (it %d), test %.4f  [%.0f s]"
                  % (H, s, hist[-1]["val_agree"], info["best_val"], info["best_iter"], r.mean(), time.time() - t0),
                  flush=True)
    pickle.dump(res, open(os.path.join(OUT, "size_es_seeded.pkl"), "wb"))
    return res


if __name__ == "__main__":
    {"overrun": run_overrun, "sizes": run_sizes, "sizes_seeded": run_sizes_seeded}[sys.argv[1]]()
