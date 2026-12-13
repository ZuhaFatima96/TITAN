"""Check the co-processor model against the simulator policy, and write RTL test vectors.

usage: python scripts/make_vectors.py MODEL.json OUT_DIR [episodes_per_regime] [loads, e.g. 0.8,1.6]
                                      [guard_noisy 0/1] [critical fraction, e.g. 0.2]
MODEL.json is an IntModel saved with IntModel.save (use 'random' for an untrained model).
A model whose Wd has 5 columns uses the overrun input. With a critical fraction > 0, that share of
jobs is marked critical and the reference policy is critical-first (policies.CritFirst).
Writes OUT_DIR/weights.mem and OUT_DIR/vectors.txt.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from titan_sim.data import DELTA, LATENCY, pack                      # noqa: E402
from titan_sim.export import weight_words, write_mem, write_vectors  # noqa: E402
from titan_sim.features import guard_scan, state_feats               # noqa: E402
from titan_sim.hwmodel import CoProcPolicy                           # noqa: E402
from titan_sim.model import init_params                              # noqa: E402
from titan_sim.policies import CritFirst, Guarded, Reject            # noqa: E402
from titan_sim.quant import IntModel, calib_ranges                   # noqa: E402
from titan_sim.simulator import simulate                             # noqa: E402
from titan_sim.workload import make_instance                         # noqa: E402
from titan_sim.workload_ext import make_instance_x                   # noqa: E402


def feature_states(n=6):
    """States (features only) for calibrating an untrained model."""
    recs = []
    for i in range(n):
        for regime in ("safe", "noisy"):
            inst = make_instance(500 + i, regime, 1.6)

            def hook(view, job):
                lax, margin, total = guard_scan(view.t, view.ids, view.C, view.d, view.e)
                if margin < 0:
                    S, X, g = state_feats(view, lax, margin, total)
                    z = np.zeros(len(S))
                    recs.append(dict(S=S, X=X, g=g, A=z, B=z, C=z, regime=0, load=1.6, seed=0, t=0))
            simulate(inst, Reject(), on_decision=hook)
    return pack(recs, nmax=32)


class Recorder:
    def __init__(self, policy):
        self.policy = policy
        self.picks = []

    def __call__(self, view):
        j = self.policy(view)
        self.picks.append((view.t, j))
        return j


def load_model(path, H=16):
    if path == "random":
        p = init_params(seed=123, H=H)
        p["bs"] += 0.2
        p["b"] += 0.1
        return IntModel(p, *calib_ranges(p, feature_states()))
    return IntModel.from_json(path)


def run_one(q, regime, load, i, guard_noisy, log, counts, crit_frac=0.0):
    seed = 4_000_000 + 100_000 * (regime == "noisy") + int(load * 1000) * 10 + i
    inst = make_instance_x(seed, regime, load, crit_frac=crit_frac)
    crit = inst.get("crit")
    hw = Recorder(CoProcPolicy(q, regime == "noisy", log=log, guard_noisy=guard_noisy, crit=crit))
    base = Guarded(q, guard_noisy=guard_noisy, overrun=q.W["Wd"].shape[1] > 4)
    ref = Recorder(CritFirst(base, crit) if crit is not None else base)
    a = simulate(inst, hw, delta=DELTA, latency=LATENCY)
    b = simulate(inst, ref, delta=DELTA, latency=LATENCY)
    assert hw.picks == ref.picks and a == b, "co-processor model disagrees with the policy"
    counts[0] += len(hw.picks)
    counts[1] += base.calls
    log.append(("CLEAR",))


def main():
    model, out = sys.argv[1], sys.argv[2]
    per_regime = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    loads = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.6]
    guard_noisy = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True
    crit_frac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    os.makedirs(out, exist_ok=True)
    q = load_model(model)
    log = []
    counts = [0, 0]
    for regime in ("safe", "noisy"):
        for load in loads:
            for i in range(per_regime):
                run_one(q, regime, load, i, guard_noisy, log, counts, crit_frac)
    decisions, scorer_calls = counts
    words = weight_words(q, guard_noisy)
    write_mem(words, os.path.join(out, "weights.mem"))
    write_vectors(log, words, os.path.join(out, "vectors.txt"))
    n_crit = sum(1 for c in log if c[0] == "DECIDE" and c[5] == 2)
    print("ok: %d decisions (%d used the scorer, %d critical-first), identical in both models; %d commands written"
          % (decisions, scorer_calls, n_crit, len(log)))


if __name__ == "__main__":
    main()
