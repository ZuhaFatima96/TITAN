"""Clairvoyant optimum for every episode of a split, saved as CSV (seed, regime, load, opt, status).

usage: python scripts/opt_table.py SPLIT FIRST LAST OUT.csv      (episodes FIRST..LAST-1 per setting)
"""
import csv
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from titan_sim.opt import offline_opt                                 # noqa: E402
from titan_sim.workload import LOADS, REGIMES, make_instance, seed_for  # noqa: E402


def one(args):
    seed, regime, load = args
    t0 = time.time()
    value, status = offline_opt(make_instance(seed, regime, load))
    return dict(seed=seed, regime=regime, load=load, opt=value, status=status, seconds=round(time.time() - t0, 3))


def main():
    split, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    jobs = [(seed_for(split, rg, ld, i), rg, ld) for rg in REGIMES for ld in LOADS for i in range(first, last)]
    with get_context("fork").Pool(2) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("%d episodes, %d not proven optimal" % (len(rows), sum(r["status"] == "time-limit" for r in rows)))


if __name__ == "__main__":
    main()
