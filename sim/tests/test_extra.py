"""Checks for the extensions: C simulator, overrun input, critical-first (Proposition 2),
weight-file layout. Run from the sim/ folder:  python -m pytest -q tests
"""
import os

import numpy as np

from titan_sim import fastsim as F
from titan_sim.export import layout, weight_words
from titan_sim.model import FloatScorer, init_params
from titan_sim.opt import edf_feasible
from titan_sim.policies import CritFirst, Guarded, edf, hvdf
from titan_sim.quant import IntModel
from titan_sim.simulator import simulate
from titan_sim.workload import make_instance
from titan_sim.workload_ext import make_instance_x

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")


def _model():
    return IntModel.from_json(os.path.join(OUT, "model_int.json"))


def test_extended_generator_defaults_match():
    for s, rg, ld in [(11, "safe", 0.8), (12, "noisy", 2.0)]:
        a, b = make_instance(s, rg, ld), make_instance_x(s, rg, ld)
        assert all(np.array_equal(a[k], b[k]) for k in ("r", "C", "D", "d", "v", "p"))


def test_fastsim_matches_python():
    q = _model()
    p = init_params(seed=3)
    for s in range(6):
        inst = make_instance(100 + s, ("safe", "noisy")[s % 2], (0.8, 1.6, 2.0)[s % 3])
        for py, c in [(edf, F.spec("edf")), (hvdf, F.spec("hvdf")),
                      (Guarded(q, guard_noisy=False), F.spec_int(q, guard_noisy=False)),
                      (Guarded(FloatScorer(p)), F.spec_float(p))]:
            a = simulate(inst, py, delta=5, latency=3)
            b = F.run(inst, c)
            assert a["value"] == b["value"] and a["decisions"] == b["decisions"]


def test_overrun_input_matches_python():
    p = init_params(seed=4, Fd=5)
    q = IntModel(p, 8.0, 8.0)
    for s in range(4):
        inst = make_instance(200 + s, "noisy", 1.6)
        for py, c in [(Guarded(FloatScorer(p), overrun=True), F.spec_float(p)),
                      (Guarded(q, overrun=True), F.spec_int(q))]:
            assert simulate(inst, py, delta=5, latency=3)["value"] == F.run(inst, c)["value"]


def test_proposition_2_critical_first():
    """Zero overheads, safe budgets: if the critical jobs alone are budget-feasible, none misses,
    whatever decides among the best-effort jobs (here also a random untrained network)."""
    q = _model()
    rand = IntModel(init_params(seed=9), 8.0, 8.0)
    checked = 0
    for s in range(150):
        inst = make_instance_x(300 + s, "safe", (1.2, 1.6, 2.0)[s % 3], crit_frac=0.2)
        hi = np.nonzero(inst["crit"])[0]
        if not edf_feasible(inst["r"][hi].tolist(), inst["d"][hi].tolist(), inst["C"][hi].tolist()):
            continue
        checked += 1
        for sp in (F.spec("hvdf", mc=True), F.spec_int(q, mc=True), F.spec_int(rand, mc=True)):
            out = F.run(inst, sp, delta=0, latency=0, slots=64)
            assert out["hi_done"] == out["hi_n"]
        py = simulate(inst, CritFirst(hvdf, inst["crit"]), delta=5, latency=3)
        assert py["value"] == F.run(inst, F.spec("hvdf", mc=True))["value"]
    assert checked > 50


def test_weight_layout_h16_unchanged():
    """H = 16 keeps the original addresses (0..213); the overrun column follows at 214..217."""
    L = layout(16)
    assert (L["ADDR_WD"], L["ADDR_WO"], L["ADDR_BS"], L["ADDR_BB"], L["ADDR_SH"], L["ADDR_CFG"]) == \
        (160, 176, 180, 196, 212, 213)
    words = weight_words(_model(), guard_noisy=False)
    old = os.path.join(HERE, "..", "..", "tb", "vec_trained_big", "weights.mem")
    if os.path.exists(old):
        prev = [int(x, 16) for x in open(old).read().split()]
        assert words[:214] == prev[:214]
    assert words[214:218] == [0, 0, 0, 0]
