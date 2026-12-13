"""Basic checks: exact solver, EDF test, simulator, and Proposition 1.
Run from the sim/ folder:  python -m pytest -q tests
"""
import itertools

import numpy as np

from titan_sim.opt import best_subset, edf_feasible
from titan_sim.policies import Guarded, Reject, edf
from titan_sim.simulator import simulate
from titan_sim.workload import make_instance


def horn_feasible(rel, dl, proc):
    """Interval test: every window [a, b] must hold the work of the jobs inside it."""
    for a in set(rel):
        for b in set(dl):
            if b <= a:
                if any(r >= a and d <= b for r, d in zip(rel, dl)):
                    return False
                continue
            work = sum(p for r, d, p in zip(rel, dl, proc) if r >= a and d <= b)
            if work > b - a:
                return False
    return True


def test_edf_matches_interval_test():
    rng = np.random.default_rng(1)
    for _ in range(400):
        n = rng.integers(1, 8)
        rel = rng.integers(0, 30, n).tolist()
        proc = rng.integers(1, 12, n).tolist()
        dl = [r + rng.integers(1, 25) for r in rel]
        assert edf_feasible(rel, dl, proc) == horn_feasible(rel, dl, proc)


def test_best_subset_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(150):
        n = int(rng.integers(2, 9))
        rel = rng.integers(0, 40, n)
        proc = rng.integers(1, 15, n)
        dl = rel + proc + rng.integers(0, 20, n)
        val = rng.integers(1, 30, n)
        best = 0
        for mask in itertools.product([0, 1], repeat=n):
            idx = [i for i in range(n) if mask[i]]
            if edf_feasible(rel[idx].tolist(), dl[idx].tolist(), proc[idx].tolist()):
                best = max(best, int(val[idx].sum()))
        chosen, value, _ = best_subset(rel, dl, proc, val)
        assert abs(value - best) < 1e-6
        assert edf_feasible(rel[chosen].tolist(), dl[chosen].tolist(), proc[chosen].tolist())


def test_simulator_counts_add_up():
    for regime in ("safe", "noisy"):
        inst = make_instance(5, regime, 1.6, n_jobs=120)
        out = simulate(inst, edf, delta=3, latency=2)
        assert out["done"] + out["missed"] + out["rejected"] == 120
        assert 0 <= out["value"] <= out["total_value"]


def test_proposition_1():
    """Safe regime, budget-feasible instance: the guard never fires, decisions equal EDF,
    and every job meets its deadline (no overheads)."""
    checked = 0
    for seed in range(300):
        inst = make_instance(seed, "safe", 0.5, n_jobs=60)
        budget_world = dict(inst, p=inst["C"])
        if simulate(budget_world, edf)["missed"]:
            continue                                   # not budget-feasible
        checked += 1
        fired = []

        def never(S, X, g):
            fired.append(1)
            return len(S) - 1                          # would differ from EDF

        out = simulate(inst, Guarded(never))
        assert not fired
        assert out["missed"] == 0 and out["rejected"] == 0
    assert checked > 20


def test_reject_beats_edf_in_overload():
    gain = 0
    for seed in range(20):
        inst = make_instance(seed, "safe", 2.0)
        gain += simulate(inst, Reject())["value"] - simulate(inst, edf)["value"]
    assert gain > 0
