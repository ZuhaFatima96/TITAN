"""Run several policies on the same episodes and compare them with the clairvoyant optimum."""
import numpy as np

from .opt import offline_opt
from .policies import GuardHVDF, Guarded, RandomPick, Reject, TeacherPolicy, edf, hvdf
from .simulator import simulate
from .workload import make_instance


def build(spec, inst):
    """spec examples: ("edf",), ("hvdf",), ("reject", "density"), ("student", params),
    ("student-noguard", params), ("int", IntModel), ("teacher", "B", K), ("random",)."""
    kind = spec[0]
    if kind == "edf":
        return edf
    if kind == "hvdf":
        return hvdf
    if kind == "reject":
        return Reject(spec[1])
    if kind == "random":
        return RandomPick(inst["seed"])
    if kind in ("student", "student-noguard"):
        from .model import FloatScorer
        guard_noisy = spec[2] if len(spec) > 2 else True
        return Guarded(FloatScorer(spec[1]), use_guard=(kind == "student"), guard_noisy=guard_noisy)
    if kind == "linear":
        from .model import LinearScorer
        return Guarded(LinearScorer(spec[1]), guard_noisy=spec[2] if len(spec) > 2 else True)
    if kind == "int":
        guard_noisy = spec[2] if len(spec) > 2 else True
        return Guarded(spec[1], guard_noisy=guard_noisy)
    if kind == "guard-hvdf":
        return GuardHVDF()
    if kind == "teacher":
        return TeacherPolicy(inst, mode=spec[1], K=spec[2], seed=inst["seed"],
                             use_guard=(len(spec) < 4 or spec[3]))
    raise ValueError(kind)


def eval_episode(args):
    """args = (seed, regime, load, {name: spec}, delta, latency, opt, n_jobs).
    opt: True = solve it here, a number = already known, False = skip. Returns one row per policy."""
    seed, regime, load, specs, delta, latency, opt_in, n_jobs = args
    inst = make_instance(seed, regime, load, n_jobs=n_jobs)
    if opt_in is True:
        opt, status = offline_opt(inst)
    elif opt_in is False or opt_in is None:
        opt, status = np.nan, "skipped"
    else:
        opt, status = float(opt_in), "given"
    with_opt = not np.isnan(opt)
    rows = []
    for name, spec in specs.items():
        pol = build(spec, inst)
        out = simulate(inst, pol, delta=delta, latency=latency)
        rows.append(dict(regime=regime, load=load, seed=seed, policy=name, value=out["value"],
                         opt=opt, opt_status=status, ratio=out["value"] / opt if with_opt else np.nan,
                         total_value=out["total_value"], done=out["done"], missed=out["missed"],
                         rejected=out["rejected"], decisions=out["decisions"],
                         preemptions=out["preemptions"], scorer_calls=getattr(pol, "calls", 0),
                         delta=delta, latency=latency))
    return rows
