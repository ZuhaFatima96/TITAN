"""Whole training and evaluation pipeline, step by step (same settings as the results).

  python scripts/pipeline.py labels      # teacher labels on 128 heuristic episodes  (~17 min on 2 cores)
  python scripts/pipeline.py imitate     # stage 1: imitation students for teachers A, B, C (~20 s)
  python scripts/pipeline.py opt         # clairvoyant optimum tables (ES pool, ES validation, test) (~7 min)
  python scripts/pipeline.py es A 1      # stage 2: ES fine-tuning from student A, seed 1 (~5 min)
  python scripts/pipeline.py quantize A 1   # int8 model from that ES result -> out/model_int.json
  python scripts/pipeline.py test        # all policies on the 400 test episodes -> out/test_results.csv
Everything is written to out/ (created next to this folder).
"""
import os
import pickle
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

from titan_sim import model as M                                       # noqa: E402
from titan_sim.data import DELTA, LATENCY, collect_episode, pack       # noqa: E402
from titan_sim.workload import LOADS, REGIMES, seed_for                # noqa: E402


def load(name):
    with open(os.path.join(OUT, name), "rb") as f:
        return pickle.load(f)


def save(obj, name):
    with open(os.path.join(OUT, name), "wb") as f:
        pickle.dump(obj, f)


def opt_list(name):
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT, "opt_%s.csv" % name))
    return [(int(r.seed), r.regime, float(r.load), float(r.opt)) for r in df.itertuples()]


def step_labels():
    jobs = [(seed_for("train", rg, ld, i), rg, ld, "reject", 8) for rg in REGIMES for ld in LOADS for i in range(16)]
    with get_context("fork").Pool(2) as pool:
        recs = [r for ep in pool.map(collect_episode, jobs, chunksize=1) for r in ep]
    np.savez_compressed(os.path.join(OUT, "labels_iter0.npz"), **pack(recs, nmax=32))
    print(len(recs), "labelled states")


def step_imitate():
    d = dict(np.load(os.path.join(OUT, "labels_iter0.npz")))
    nmax = int(d["n"].max())
    for k in ("S", "X", "mask", "vA", "vB", "vC"):
        d[k] = d[k][:, :nmax]
    ep = d["meta"][:, 2] % 10_000
    train = {k: v[ep < 14] for k, v in d.items()}
    val = {k: v[ep >= 14] for k, v in d.items()}
    students = {}
    for t in "ABC":
        p, hist = M.train(train, teacher=t, epochs=40, batch=256, lr=3e-3, seed=0, val=val)
        students[t] = p
        print("student", t, hist[-1])
    save(students, "students_iter0.pkl")


def step_opt():
    import csv
    from scripts.opt_table import one
    for name, split, a, b in [("es_pool", "train", 100, 140), ("es_val", "val", 20, 28), ("test", "test", 0, 50)]:
        jobs = [(seed_for(split, rg, ld, i), rg, ld) for rg in REGIMES for ld in LOADS for i in range(a, b)]
        with get_context("fork").Pool(2) as pool:
            rows = pool.map(one, jobs, chunksize=4)
        with open(os.path.join(OUT, "opt_%s.csv" % name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


def step_es(start, seed):
    from titan_sim.es import es_train
    if start == "random":
        p0 = M.init_params(seed=0 if seed == 1 else seed)   # as in the reported runs
    else:
        p0 = load("students_iter0.pkl")[start]
    t0 = time.time()
    p, info = es_train(p0, opt_list("es_pool"), iters=200, pop=32, sigma=0.05, lr=0.02, batch=24, seed=seed,
                       workers=2, guard_noisy=False, val=opt_list("es_val"), val_every=10)
    save(dict(params=p, info=info), "es_from_%s_seed%d.pkl" % (start, seed))
    print("best validation %.4f at iteration %d (%.1f min)" % (info["best_val"], info["best_iter"], (time.time() - t0) / 60))


def step_quantize(start, seed):
    from titan_sim.model import FloatScorer
    from titan_sim.policies import Guarded
    from titan_sim.quant import IntModel, calib_ranges
    from titan_sim.simulator import simulate
    from titan_sim.workload import make_instance
    p = load("es_from_%s_seed%d.pkl" % (start, seed))["params"]
    S_, X_, G_ = [], [], []
    base = FloatScorer(p)

    def tap(S, X, g):
        S_.append(np.array(S)); X_.append(np.array(X)); G_.append(np.array(g))
        return base(S, X, g)
    for rg in REGIMES:
        for ld in LOADS:
            for i in range(140, 146):
                simulate(make_instance(seed_for("train", rg, ld, i), rg, ld), Guarded(tap, guard_noisy=False),
                         delta=DELTA, latency=LATENCY)
    n = max(len(s) for s in S_)
    calib = dict(S=np.zeros((len(S_), n, 4)), X=np.zeros((len(S_), n, 4)), G=np.array(G_), mask=np.zeros((len(S_), n), bool))
    for k, (S, X) in enumerate(zip(S_, X_)):
        calib["S"][k, :len(S)] = S
        calib["X"][k, :len(X)] = X
        calib["mask"][k, :len(S)] = True
    q = IntModel(p, *calib_ranges(p, calib, n=len(S_)))
    agree = np.mean([q(S, X, g) == base(S, X, g) for S, X, g in zip(S_, X_, G_)])
    q.save(os.path.join(OUT, "model_int.json"))
    save(q, "model_int.pkl")
    print("int8 agrees with float on %.4f of %d states" % (agree, len(S_)))


def step_test():
    import pandas as pd
    from titan_sim.evaluate import eval_episode
    students = load("students_iter0.pkl")
    q = load("model_int.pkl")
    specs = {"EDF": ("edf",), "HVDF": ("hvdf",), "Guard+HVDF": ("guard-hvdf",), "RED-density": ("reject", "density"),
             "RED-value": ("reject", "value"), "Random": ("random",),
             "IL (teacher A)": ("student", students["A"], False), "IL (teacher B)": ("student", students["B"], False),
             "IL (teacher C)": ("student", students["C"], False), "Ours int8": ("int", q, False)}
    jobs = [(s, rg, ld, specs, DELTA, LATENCY, o, 150) for s, rg, ld, o in opt_list("test")]
    with get_context("fork").Pool(2) as pool:
        rows = [x for ep in pool.map(eval_episode, jobs, chunksize=4) for x in ep]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "test_results.csv"), index=False)
    print(df.groupby("policy")["ratio"].mean().round(4).to_string())


if __name__ == "__main__":
    step = sys.argv[1]
    if step in ("es", "quantize"):
        globals()["step_" + step](sys.argv[2], int(sys.argv[3]))
    else:
        globals()["step_" + step]()
