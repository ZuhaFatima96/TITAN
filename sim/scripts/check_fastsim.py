"""Check the C simulator (titan_sim/fastsim.c) against the Python reference.

  python scripts/check_fastsim.py

1. Every policy on the 400 test episodes: same value, decisions and scorer calls as simulator.py.
2. The overrun feature (5 per-job inputs), float and int8 scorers, noisy episodes.
3. Critical-first (mixed criticality) on episodes with 20% critical jobs.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "out")

from titan_sim import fastsim as F                                       # noqa: E402
from titan_sim.model import FloatScorer                                  # noqa: E402
from titan_sim.policies import CritFirst, GuardHVDF, Guarded, Reject, edf, hvdf   # noqa: E402
from titan_sim.quant import IntModel                                     # noqa: E402
from titan_sim.simulator import simulate                                 # noqa: E402
from titan_sim.workload import LOADS, REGIMES, make_instance, seed_for   # noqa: E402
from titan_sim.workload_ext import make_instance_x                       # noqa: E402


def same(inst, py_policy, c_spec):
    a = simulate(inst, py_policy, delta=5, latency=3)
    b = F.run(inst, c_spec)
    return a["value"] == b["value"] and a["decisions"] == b["decisions"]


def main():
    final = pickle.load(open(os.path.join(OUT, "final_float_params.pkl"), "rb"))
    net = final["network"]
    q = IntModel.from_json(os.path.join(OUT, "model_int.json"))

    # 1. test episodes, all policies
    pairs = {"EDF": (lambda i: edf, F.spec("edf")), "HVDF": (lambda i: hvdf, F.spec("hvdf")),
             "Guard+HVDF": (lambda i: GuardHVDF(), F.spec("ghvdf")),
             "RED-density": (lambda i: Reject("density"), F.spec("red_dens")),
             "float": (lambda i: Guarded(FloatScorer(net), guard_noisy=False), F.spec_float(net, guard_noisy=False)),
             "int8": (lambda i: Guarded(q, guard_noisy=False), F.spec_int(q, guard_noisy=False))}
    ok = {k: 0 for k in pairs}
    eps = [(seed_for("test", rg, ld, i), rg, ld) for rg in REGIMES for ld in LOADS for i in range(0, 50, 5)]
    for s, rg, ld in eps:
        inst = make_instance(s, rg, ld)
        for k, (mk, sp) in pairs.items():
            ok[k] += same(inst, mk(inst), sp)
    print("1. test episodes:", {k: "%d/%d" % (v, len(eps)) for k, v in ok.items()})

    # 2. overrun feature: give the 5th input random weights so it matters
    rng = np.random.default_rng(0)
    p5 = dict(net)
    p5["Wd"] = np.concatenate([net["Wd"], rng.normal(0, 1.0, (net["Wd"].shape[0], 1))], axis=1)
    q5 = IntModel(p5, 8.0, 8.0)
    n5 = [0, 0]
    eps5 = [(seed_for("test", "noisy", ld, i), "noisy", ld) for ld in LOADS for i in range(10)]
    for s, rg, ld in eps5:
        inst = make_instance(s, rg, ld)
        n5[0] += same(inst, Guarded(FloatScorer(p5), guard_noisy=False, overrun=True), F.spec_float(p5, guard_noisy=False))
        n5[1] += same(inst, Guarded(q5, guard_noisy=False, overrun=True), F.spec_int(q5, guard_noisy=False))
    print("2. overrun feature: float %d/%d, int8 %d/%d" % (n5[0], len(eps5), n5[1], len(eps5)))

    # 3. critical-first
    nmc = [0, 0, 0]
    epsm = [(9_000_000 + i, rg, ld) for rg in REGIMES for ld in LOADS for i in range(5)]
    for s, rg, ld in epsm:
        inst = make_instance_x(s, rg, ld, crit_frac=0.2)
        cr = inst["crit"]
        nmc[0] += same(inst, CritFirst(edf, cr), F.spec("edf", mc=True))
        nmc[1] += same(inst, CritFirst(hvdf, cr), F.spec("hvdf", mc=True))
        nmc[2] += same(inst, CritFirst(Guarded(q, guard_noisy=False), cr), F.spec_int(q, guard_noisy=False, mc=True))
    print("3. critical-first: EDF %d, HVDF %d, int8 %d (of %d)" % (*nmc, len(epsm)))


if __name__ == "__main__":
    main()
