"""ctypes wrapper for fastsim.c (a C copy of the simulator, the guard and the scorers).

    from titan_sim import fastsim as F
    out = F.run(inst, F.spec_int(q, guard_noisy=False))      # dict like simulator.simulate()

Policy specs are tuples made by the helpers below. The C code is compiled on first use.
"""
import ctypes
import hashlib
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "fastsim.c")
# the library name carries a hash of the source, so an edited fastsim.c is rebuilt and reloaded
SO = os.path.join(HERE, "_fastsim_%s.so" % hashlib.md5(open(SRC, "rb").read()).hexdigest()[:10])
KINDS = dict(edf=0, hvdf=1, ghvdf=2, red_dens=3, red_val=4, netf=5, neti=6, lin=7)
OUT_KEYS = ("value", "done", "missed", "rejected", "decisions", "preemptions", "scorer_calls",
            "total_value", "hi_n", "hi_done", "hi_missed", "hi_rejected", "lo_value", "lo_total")
NAMES = ("Ws", "bs", "Wa", "Wb", "Wc", "b", "Wd", "wo")

_lib = None


def _load():
    global _lib
    if _lib is None:
        if not os.path.exists(SO):
            subprocess.check_call(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC",
                                   "-o", SO, SRC])
        lib = ctypes.CDLL(SO)
        P = ctypes.POINTER
        i64p, ip, dp = P(ctypes.c_longlong), P(ctypes.c_int), P(ctypes.c_double)
        c_int = ctypes.c_int
        lib.simulate.argtypes = [c_int, i64p, i64p, i64p, i64p, i64p, i64p, ip, c_int, c_int, c_int, c_int,
                                 c_int, c_int, c_int, c_int, c_int, c_int, dp, i64p, ip, c_int, c_int, i64p, ip, c_int,
                                 c_int]
        lib.simulate.restype = c_int
        _lib = lib
    return _lib


def _i64(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _ptr(a, ct):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ct))


# ---------------- policy specs ----------------
def spec(kind, use_guard=True, guard_noisy=True, mc=False, filt=False):
    """filt=True: feasibility filter - when choosing by score (or HVDF), skip jobs whose remaining
    budget is longer than the time left to their deadline (unless every pending job is like that)."""
    return dict(kind=KINDS[kind], use_guard=use_guard, guard_noisy=guard_noisy, mc=mc, H=0, Fd=4,
                f=None, w=None, sh=None, filt=filt)


def spec_float(p, use_guard=True, guard_noisy=True, mc=False, filt=False):
    s = spec("netf", use_guard, guard_noisy, mc, filt)
    s["H"], s["Fd"] = p["Ws"].shape[0], p["Wd"].shape[1]
    s["f"] = np.ascontiguousarray(np.concatenate([np.asarray(p[k], float).ravel() for k in NAMES]))
    return s


def spec_int(q, use_guard=True, guard_noisy=True, mc=False, filt=False):
    s = spec("neti", use_guard, guard_noisy, mc, filt)
    s["H"], s["Fd"] = q.W["Ws"].shape[0], q.W["Wd"].shape[1]
    s["w"] = _i64(np.concatenate([np.asarray(q.W[k], np.int64).ravel() for k in NAMES]))
    s["sh"] = np.ascontiguousarray([q.sh_phi, q.sh["a"], q.sh["b"], q.sh["c"], q.sh["d"], q.sh_h], dtype=np.int32)
    return s


def spec_linear(w, use_guard=True, guard_noisy=True, mc=False, filt=False):
    s = spec("lin", use_guard, guard_noisy, mc, filt)
    s["f"] = np.ascontiguousarray(np.asarray(w, float))
    return s


# ---------------- run ----------------
def run(inst, s, delta=5, latency=3, slots=32, override=(-1, -1), log=False, vp=None, mc_crit=True):
    lib = _load()
    n = len(inst["r"])
    r, C, d, v, p = (_i64(inst[k]) for k in ("r", "C", "d", "v", "p"))
    vp_a = None if vp is None else _i64(vp)
    crit = inst.get("crit") if mc_crit else None
    crit_a = None if crit is None else np.ascontiguousarray(crit, dtype=np.int32)
    out = np.zeros(len(OUT_KEYS), np.int64)
    cap = 8 * n + 64 if log else 0
    dlog = np.zeros(3 * cap, np.int32) if log else None
    rc = lib.simulate(n, _ptr(r, ctypes.c_longlong), _ptr(C, ctypes.c_longlong), _ptr(d, ctypes.c_longlong),
                      _ptr(v, ctypes.c_longlong), _ptr(vp_a, ctypes.c_longlong), _ptr(p, ctypes.c_longlong),
                      _ptr(crit_a, ctypes.c_int), int(inst["regime"] == "noisy"), delta, latency, slots,
                      s["kind"], int(s["use_guard"]), int(s["guard_noisy"]), int(s["mc"]), s["H"], s["Fd"],
                      _ptr(s["f"], ctypes.c_double), _ptr(s["w"], ctypes.c_longlong), _ptr(s["sh"], ctypes.c_int),
                      int(override[0]), int(override[1]), _ptr(out, ctypes.c_longlong),
                      _ptr(dlog, ctypes.c_int), cap, int(s.get("filt", False)))
    if rc != 0:
        raise RuntimeError("fastsim failed (%d)" % rc)
    res = dict(zip(OUT_KEYS, (int(x) for x in out)))
    if log:
        k = min(res["decisions"], cap)
        res["log"] = dlog[:3 * k].reshape(k, 3).copy()      # job, pending count, flag (1 guard, 0 scorer, 2 critical)
    return res
