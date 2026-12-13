"""Cycle-free Python model of the FPGA scheduler co-processor (the RTL golden model).

The co-processor keeps a job table (SLOTS entries) and a deadline-sorted queue.
Commands (same as the RTL):
  ARRIVE slot, C, D, v, d, crit   new job: budget C, relative deadline D, value v, absolute deadline d,
                                  crit = 1 for a critical job (mixed criticality)
  REMOVE slot                     job finished or dropped
  RUN    slot, ticks              job ran for `ticks` (remaining budget goes down)
  DECIDE t, cur, noisy            returns (slot to run, status)
Status: 2 = a critical job was pending (earliest-deadline critical job chosen), 1 = EDF guard
passed (queue head chosen), 0 = the scorer chose.
All maths is integer and matches quant.IntModel and features.py bit for bit. A model whose Wd has
5 columns also gets the overrun input (the RTL always computes it; 4-input models have zero weights).
"""
import numpy as np

from .features import K_L, K_R, K_T, ON, clamp_s8, clamp_u7, glob_feats, static_feats

SLOTS = 32


class CoProc:
    def __init__(self, q, slots=SLOTS, guard_noisy=True):
        self.q = q
        self.slots = slots
        self.guard_noisy = guard_noisy        # config bit: use the EDF guard when budgets are estimates
        self.overrun = q.W["Wd"].shape[1] > 4
        self.reset()

    def reset(self):
        H = len(self.q.W["wo"])
        self.queue = []                       # [(d, seq, slot)] sorted
        self.seq = 0
        self.d = [0] * self.slots
        self.R = [0] * self.slots             # remaining budget C - e (may go negative)
        self.crit = [0] * self.slots
        self.phi = [np.zeros(H, np.int64) for _ in range(self.slots)]
        self.a = [np.zeros(H, np.int64) for _ in range(self.slots)]
        self.P = np.zeros(H, np.int64)

    def arrive(self, slot, C, D, v, d, crit=0):
        assert all(s != slot for _, _, s in self.queue), "slot in use"
        phi, a = self.q.arrive(static_feats(C, D, v))
        self.phi[slot], self.a[slot] = phi, a
        self.P = self.P + phi
        self.d[slot], self.R[slot], self.crit[slot] = d, C, int(crit)
        # equal deadlines keep arrival order (same as sorting by (d, job id) in the simulator)
        self.queue.append((d, self.seq, slot))
        self.queue.sort()
        self.seq += 1

    def remove(self, slot):
        self.queue = [x for x in self.queue if x[2] != slot]
        self.P = self.P - self.phi[slot]

    def run(self, slot, ticks):
        self.R[slot] -= ticks

    def decide(self, t, cur, noisy):
        """Returns (slot, status, info dict)."""
        if not self.queue:
            return None, 1, {}
        total, margin, X, order, first_crit = 0, None, [], [], None
        for d, _, s in self.queue:                      # guard pass, EDF order
            R = max(self.R[s], 1)
            total += R
            slack = d - t - total
            margin = slack if margin is None else min(margin, slack)
            x = (clamp_u7(R >> K_R), clamp_u7((d - t) >> K_T), clamp_s8(slack >> K_L), ON if s == cur else 0)
            if self.overrun:
                x = x + (clamp_u7(max(-self.R[s], 0) >> K_R),)
            X.append(x)
            order.append(s)
            if first_crit is None and self.crit[s]:
                first_crit = s
        if first_crit is not None:
            return first_crit, 2, dict(n=len(order))
        if margin >= 0 and (self.guard_noisy or not noisy):
            return order[0], 1, dict(n=len(order))
        g = glob_feats(len(order), total, margin, noisy)
        u = self.q.base(self.P, g)
        best, best_s, scores = 0, None, []
        for k, s in enumerate(order):
            sc, _, _ = self.q.score(self.a[s], X[k], u)
            scores.append(sc)
            if best_s is None or sc > best_s:
                best, best_s = k, sc
        return order[best], 0, dict(n=len(order), g=g, X=X, scores=scores, u=u)


class CoProcPolicy:
    """Drive CoProc from the simulator, the way the host PC drives the FPGA over UART.
    Logs every command so the RTL can be checked against it. crit: per-job 0/1 (mixed criticality)."""

    def __init__(self, q, noisy, log=None, slots=SLOTS, guard_noisy=True, crit=None):
        self.hw = CoProc(q, slots, guard_noisy)
        self.noisy = noisy
        self.crit = crit
        self.slot_of = {}
        self.seen_e = {}
        self.free = list(range(slots))
        self.log = log

    def _cmd(self, *c):
        if self.log is not None:
            self.log.append(c)

    def __call__(self, view):
        live = set(view.ids)
        for j in [j for j in self.slot_of if j not in live]:     # finished or dropped
            s = self.slot_of.pop(j)
            self.hw.remove(s)
            self.free.append(s)
            self._cmd("REMOVE", s)
        for j in sorted(j for j in live if j not in self.slot_of):  # new arrivals, in arrival order
            s = min(self.free)
            self.free.remove(s)
            self.slot_of[j] = s
            self.seen_e[j] = 0
            C, d, D, v = view.C[j], view.d[j], view.d[j] - view.r[j], view.v[j]
            cr = int(self.crit[j]) if self.crit is not None else 0
            self.hw.arrive(s, C, D, v, d, cr)
            self._cmd("ARRIVE", s, C, D, v, d, cr)
        for j in view.ids:                                         # progress of jobs that ran
            ran = view.e[j] - self.seen_e[j]
            if ran:
                self.hw.run(self.slot_of[j], ran)
                self.seen_e[j] = view.e[j]
                self._cmd("RUN", self.slot_of[j], ran)
        cur = self.slot_of.get(view.cur) if view.cur is not None else None
        slot, status, _ = self.hw.decide(view.t, cur, self.noisy)
        self._cmd("DECIDE", view.t, -1 if cur is None else cur, int(self.noisy), slot, status)
        job = next(j for j, s in self.slot_of.items() if s == slot)
        return job
