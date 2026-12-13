"""What did the network learn that the tuned linear rule did not?

  python scripts/interpret.py

1. Run the deployed int8 network on the 400 test episodes and record every state where the
   scorer is asked (the guard did not answer). In each state also ask the tuned linear rule.
2. Where the two disagree, replay the episode with the linear rule's choice at that one decision
   (the network decides everything else) and measure the change in value: the counterfactual
   value of the network's choice.
3. Describe the disagreements: what kind of job each rule picks.
4. Effective weights: for the float network, the gradient of a job's score with respect to its
   own inputs (through its own path, not the pooled sum), averaged per state, by how overloaded
   the state is. The linear rule has fixed weights.
Writes out/interp_states.csv, out/interp_effective_weights.csv.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "out")

from titan_sim import fastsim as F                    # noqa: E402
from titan_sim.model import SCALE, LinearScorer       # noqa: E402
from titan_sim.policies import Guarded                # noqa: E402
from titan_sim.quant import IntModel                  # noqa: E402
from titan_sim.simulator import simulate              # noqa: E402
from titan_sim.workload import make_instance          # noqa: E402

FEATS = ["log budget", "log rel. deadline", "log value", "value/4", "remaining budget",
         "time to deadline", "EDF laxity", "running now"]


class Counter:
    """Wraps a policy and counts its calls (= decision index in the simulator)."""
    def __init__(self, pol):
        self.pol, self.k = pol, -1

    def __call__(self, view):
        self.k += 1
        return self.pol(view)


def collect(q, lin_w, test):
    lin = LinearScorer(dict(w=lin_w))
    rows, states = [], []
    for e, (seed, rg, ld, opt) in enumerate(test):
        inst = make_instance(seed, rg, ld)
        ctr = None

        def scorer(S, X, g):
            a = q(S, X, g)
            b = lin(S, X, g)
            states.append(dict(ep=e, k=ctr.k, S=np.array(S), X=np.array(X), g=np.array(g), ours=a, lin=b))
            return a
        pol = Guarded(scorer, guard_noisy=False)
        ctr = Counter(pol)
        out = simulate(inst, ctr, delta=5, latency=3)
        rows.append(dict(ep=e, seed=seed, regime=rg, load=ld, opt=opt, value=out["value"]))
    return pd.DataFrame(rows), states


def run(q, lin_w, net, test):
    eps, states = collect(q, lin_w, test)
    spec = F.spec_int(q, guard_noisy=False)
    recs = []
    by_ep = {}
    for st in states:
        by_ep.setdefault(st["ep"], []).append(st)
    for e, sts in by_ep.items():
        seed, rg, ld, opt = test[e]
        inst = make_instance(seed, rg, ld)
        dis = {st["k"]: st for st in sts if st["ours"] != st["lin"]}
        ids_at = {}
        if dis:
            def hook(view, job, _c=[-1]):
                _c[0] += 1
                if _c[0] in dis:
                    ids_at[_c[0]] = list(view.ids)
            simulate(inst, Guarded(q, guard_noisy=False), delta=5, latency=3, on_decision=hook)
        v0 = F.run(inst, spec)["value"]
        for st in sts:
            S, X, g = st["S"], st["X"], st["g"]
            a, b = st["ours"], st["lin"]
            rec = dict(ep=e, regime=rg, load=ld, k=st["k"], n=len(S), margin=int(g[2]), disagree=int(a != b))
            for name, i in (("ours", a), ("lin", b)):
                rec[name + "_logC"] = S[i][0]; rec[name + "_logD"] = S[i][1]; rec[name + "_logv"] = S[i][2]
                rec[name + "_R"] = X[i][0]; rec[name + "_ttd"] = X[i][1]; rec[name + "_lax"] = X[i][2]
                rec[name + "_cur"] = int(X[i][3] > 0); rec[name + "_rank"] = i
                rec[name + "_dens"] = S[i][2] - S[i][0]
            if a != b:
                job_lin = ids_at[st["k"]][b]
                v1 = F.run(inst, spec, override=(st["k"], job_lin))["value"]
                rec["delta"] = (v0 - v1) / opt          # > 0: the network's choice was better
            recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, "interp_states.csv"), index=False)
    ew = effective_weights(net, states)
    ew.to_csv(os.path.join(OUT, "interp_effective_weights.csv"), index=False)
    return eps, df, ew


def effective_weights(p, states):
    """d score_j / d (own input), averaged over the pending jobs of each state. Scaled inputs (int/64)."""
    rows = []
    for st in states:
        S = st["S"] * SCALE
        X = st["X"][:, :4] * SCALE
        g = st["g"] * SCALE
        zs = S @ p["Ws"].T + p["bs"]
        Phi = np.maximum(zs, 0)
        u = p["Wb"] @ Phi.sum(0) + p["Wc"] @ g + p["b"]
        Z = Phi @ p["Wa"].T + X @ p["Wd"].T + u
        act = (Z > 0) * p["wo"]                         # (n, H): wo_h where unit h is on
        gx = act @ p["Wd"]                              # (n, 4)
        gphi = act @ p["Wa"]                            # (n, H) d score / d phi
        gs = (gphi * (zs > 0)) @ p["Ws"]                # (n, 4)
        w = np.concatenate([gs, gx], 1).mean(0)
        rows.append(dict(ep=st["ep"], k=st["k"], n=len(S), margin=int(st["g"][2]), noisy=int(st["g"][3] > 0),
                         **{f: w[i] for i, f in enumerate(FEATS)}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    q = IntModel.from_json(os.path.join(OUT, "model_int.json"))
    fin = pickle.load(open(os.path.join(OUT, "final_float_params.pkl"), "rb"))
    test = [(int(r.seed), r.regime, float(r.load), float(r.opt)) for r in pd.read_csv(os.path.join(OUT, "opt_test.csv")).itertuples()]
    eps, df, ew = run(q, fin["linear"]["w"], fin["network"], test)
    print("scorer states %d, disagreements %d (%.1f%%), mean counterfactual gain %.5f"
          % (len(df), df.disagree.sum(), 100 * df.disagree.mean(), df.delta.mean()))
