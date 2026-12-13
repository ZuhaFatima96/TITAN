"""Robustness study: the trained scheduler on job mixes it never saw in training. No retraining.

  python scripts/robustness.py          (~10 min on 2 cores; almost all of it is the exact optimum)

Each condition changes one thing about the job mix (see CONDITIONS). 25 episodes per
(regime, load) cell. Every policy is scored as value / clairvoyant optimum (MILP), as in the
main results. Writes out/robust_opt.csv, out/robust_results.csv.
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
from titan_sim.opt import best_subset                 # noqa: E402
from titan_sim.workload import LOADS, REGIMES         # noqa: E402
from titan_sim.workload_ext import make_instance_x    # noqa: E402

N_PER = 25
# name, group, generator options, regimes, loads
CONDITIONS = [
    ("training mix", "base", {}, REGIMES, LOADS),
    ("noise sigma 0.25", "noise", dict(sigma=0.25), ("noisy",), LOADS),
    ("noise sigma 0.75", "noise", dict(sigma=0.75), ("noisy",), LOADS),
    ("noise sigma 1.0", "noise", dict(sigma=1.0), ("noisy",), LOADS),
    ("tight deadlines 1.05-2x", "deadlines", dict(k_range=(1.05, 2.0)), REGIMES, LOADS),
    ("loose deadlines 2-8x", "deadlines", dict(k_range=(2.0, 8.0)), REGIMES, LOADS),
    ("narrow values 2x", "values", dict(dens_range=(1.0, 2.0)), REGIMES, LOADS),
    ("wide values 2048x", "values", dict(dens_range=(1 / 32, 64.0)), REGIMES, LOADS),
    ("bursty arrivals", "arrivals", dict(burst=4), REGIMES, LOADS),
    ("heavy-tailed budgets", "budgets", dict(c_dist=("pareto", 1.2, 100, 32000)), REGIMES, LOADS),
    ("load 0.5", "load", {}, REGIMES, (0.5,)),
    ("load 2.5", "load", {}, REGIMES, (2.5,)),
    ("load 3.0", "load", {}, REGIMES, (3.0,)),
]


def episodes():
    """(condition index, seed, regime, load) for every episode of the study."""
    out = []
    for c, (_, _, _, regimes, loads) in enumerate(CONDITIONS):
        for rg in regimes:
            for li, ld in enumerate(loads):
                for i in range(N_PER):
                    seed = 5_000_000 + 100_000 * c + 10_000 * REGIMES.index(rg) + 1_000 * li + i
                    out.append((c, seed, rg, ld))
    return out


def instance(c, seed, regime, load):
    return make_instance_x(seed, regime, load, **CONDITIONS[c][2])


def opt_one(ep):
    c, seed, rg, ld = ep
    inst = instance(c, seed, rg, ld)
    t0 = time.time()
    _, value, status = best_subset(inst["r"], inst["d"], inst["p"], inst["v"])
    return dict(cond=c, seed=seed, regime=rg, load=ld, opt=value, status=status, seconds=round(time.time() - t0, 3))


def opt_table(workers=2):
    path = os.path.join(OUT, "robust_opt.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(workers) as pool:
        rows = pool.map(opt_one, episodes(), chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def run_policies(opt_df, specs):
    rows = []
    for r in opt_df.itertuples():
        inst = instance(int(r.cond), int(r.seed), r.regime, float(r.load))
        for name, sp in specs.items():
            o = F.run(inst, sp)
            rows.append(dict(cond=int(r.cond), condition=CONDITIONS[int(r.cond)][0], group=CONDITIONS[int(r.cond)][1],
                             seed=int(r.seed), regime=r.regime, load=float(r.load), policy=name,
                             value=o["value"], opt=r.opt, ratio=o["value"] / r.opt if r.opt > 0 else np.nan,
                             missed=o["missed"], decisions=o["decisions"], scorer_calls=o["scorer_calls"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import pickle
    from titan_sim.quant import IntModel
    q = IntModel.from_json(os.path.join(OUT, "model_int.json"))
    lin = pickle.load(open(os.path.join(OUT, "final_float_params.pkl"), "rb"))["linear"]["w"]
    specs = {"EDF": F.spec("edf"), "HVDF": F.spec("hvdf"), "Guard+HVDF": F.spec("ghvdf"),
             "RED-density": F.spec("red_dens"), "Tuned linear rule": F.spec_linear(lin, guard_noisy=False),
             "Ours int8": F.spec_int(q, guard_noisy=False)}
    df = run_policies(opt_table(), specs)
    df.to_csv(os.path.join(OUT, "robust_results.csv"), index=False)
    print(df.pivot_table(index="condition", columns="policy", values="ratio", sort=False).round(3))
