"""Mixed criticality: 20% of jobs are critical (HI), the rest best-effort (LO).

Goal: every HI job meets its deadline (hard), and LO jobs earn as much value as possible (soft).
Critical-first rule (in the co-processor): if any HI job is pending, run the HI job with the
earliest deadline; otherwise the normal guarded scheduler (EDF guard + learned scorer) picks among
the LO jobs. The trained network is used as is (no retraining).

  python scripts/mixed_crit.py        (~3 min)

Writes out/mc_opt.csv and out/mc_results.csv.
Optimum: MILP with HI jobs worth more than all LO value together (so it first finishes as many HI
jobs as possible, then maximises LO value), clairvoyant, no overheads.
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "out")

from titan_sim import fastsim as F                    # noqa: E402
from titan_sim.opt import best_subset, edf_feasible   # noqa: E402
from titan_sim.workload import LOADS, REGIMES         # noqa: E402
from titan_sim.workload_ext import make_instance_x    # noqa: E402

CRIT_FRAC = 0.2
N_PER = 50
BOOST = 100          # "importance as value" baseline: HI jobs look 100x more valuable


def episodes():
    return [(7_000_000 + 10_000 * REGIMES.index(rg) + 1_000 * li + i, rg, ld)
            for rg in REGIMES for li, ld in enumerate(LOADS) for i in range(N_PER)]


def instance(seed, regime, load):
    return make_instance_x(seed, regime, load, crit_frac=CRIT_FRAC)


def opt_one(ep):
    seed, rg, ld = ep
    inst = instance(seed, rg, ld)
    crit = inst["crit"].astype(bool)
    v = inst["v"].astype(np.int64)
    big = int(v[~crit].sum()) + 1
    t0 = time.time()
    chosen, _, status = best_subset(inst["r"], inst["d"], inst["p"], v + big * crit)
    hi = np.nonzero(crit)[0]
    r, d, C, p = (inst[k][hi].tolist() for k in ("r", "d", "C", "p"))
    return dict(seed=seed, regime=rg, load=ld, hi_n=int(crit.sum()), opt_hi_done=int((chosen & crit).sum()),
                opt_lo=int(v[chosen & ~crit].sum()), lo_total=int(v[~crit].sum()),
                hi_budget_feasible=bool(edf_feasible(r, d, C)), hi_actual_feasible=bool(edf_feasible(r, d, p)),
                status=status, seconds=round(time.time() - t0, 3))


def opt_table(workers=2):
    path = os.path.join(OUT, "mc_opt.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(workers) as pool:
        rows = pool.map(opt_one, episodes(), chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def policies(q, lin):
    """name -> (spec, boost critical values?)"""
    return {
        "EDF, criticality-blind": (F.spec("edf"), False),
        "HVDF, criticality-blind": (F.spec("hvdf"), False),
        "Ours, criticality-blind": (F.spec_int(q, guard_noisy=False), False),
        "HVDF, critical value x100": (F.spec("hvdf"), True),
        "Ours, critical value x100": (F.spec_int(q, guard_noisy=False), True),
        "Critical-first + EDF": (F.spec("edf", mc=True), False),
        "Critical-first + HVDF": (F.spec("hvdf", mc=True), False),
        "Critical-first + RED-density": (F.spec("red_dens", mc=True), False),
        "Critical-first + linear": (F.spec_linear(lin, guard_noisy=False, mc=True), False),
        "Critical-first + ours": (F.spec_int(q, guard_noisy=False, mc=True), False),
    }


def run_policies(opt_df, specs, delta=5, latency=3):
    rows = []
    for r in opt_df.itertuples():
        inst = instance(int(r.seed), r.regime, float(r.load))
        vp_boost = inst["v"] * np.where(inst["crit"] == 1, BOOST, 1)
        for name, (sp, boost) in specs.items():
            o = F.run(inst, sp, delta=delta, latency=latency, vp=vp_boost if boost else None)
            rows.append(dict(seed=int(r.seed), regime=r.regime, load=float(r.load), policy=name,
                             delta=delta, latency=latency, hi_n=o["hi_n"], hi_done=o["hi_done"],
                             hi_missed=o["hi_n"] - o["hi_done"], lo_value=o["lo_value"], opt_lo=r.opt_lo,
                             lo_ratio=o["lo_value"] / r.opt_lo if r.opt_lo > 0 else np.nan,
                             hi_budget_feasible=r.hi_budget_feasible, opt_hi_done=r.opt_hi_done))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import pickle
    from titan_sim.quant import IntModel
    q = IntModel.from_json(os.path.join(OUT, "model_int.json"))
    lin = pickle.load(open(os.path.join(OUT, "final_float_params.pkl"), "rb"))["linear"]["w"]
    opt = opt_table()
    df = pd.concat([run_policies(opt, policies(q, lin), 5, 3), run_policies(opt, policies(q, lin), 0, 0)])
    df.to_csv(os.path.join(OUT, "mc_results.csv"), index=False)
    print(df[df.delta == 5].groupby("policy")[["hi_missed", "lo_ratio"]].mean().round(4))
