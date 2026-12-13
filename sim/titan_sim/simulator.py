"""Event-driven simulator: one CPU, preemptive, firm deadlines.

A decision is made at every arrival, every completion, and when the running job
hits its deadline. Each decision costs `latency` ticks of CPU time, and switching
away from an unfinished job costs another `delta` ticks.
A job that is not finished by its deadline is dropped and earns nothing.
"""
import bisect

INF = float("inf")


class View:
    """What the scheduler can see at a decision point (no actual run times, no future jobs)."""
    __slots__ = ("t", "ids", "cur", "C", "d", "v", "r", "e", "regime", "lam", "nxt")


def simulate(inst, policy, delta=0, latency=0, slots=32, on_decision=None):
    r = inst["r"].tolist()
    C = inst["C"].tolist()
    d = inst["d"].tolist()
    v = inst["v"].tolist()
    p = inst["p"].tolist()
    n = len(r)
    e = [0] * n                     # time each job has run so far
    view = View()
    view.C, view.d, view.v, view.r, view.e = C, d, v, r, e
    view.regime, view.lam = inst["regime"], inst["lam"]

    pend = []                       # sorted (deadline, job) pairs = EDF order
    t, nxt, cur = 0, 0, None
    value = done = missed = rejected = decisions = preemptions = 0
    while True:
        while nxt < n and r[nxt] <= t:          # new arrivals
            if len(pend) < slots:
                bisect.insort(pend, (d[nxt], nxt))
            else:
                rejected += 1                   # job table full
            nxt += 1
        while pend and pend[0][0] <= t:         # deadlines passed
            j = pend.pop(0)[1]
            missed += 1
            if cur == j:
                cur = None
        if not pend:
            if nxt >= n:
                break
            t, cur = r[nxt], None               # idle until next arrival
            continue

        view.t, view.ids, view.cur, view.nxt = t, [j for _, j in pend], cur, nxt
        job = policy(view)
        decisions += 1
        if on_decision is not None:
            on_decision(view, job)

        cost = latency
        if cur is not None and job != cur:
            cost += delta
            preemptions += 1
        start = t + cost
        next_arrival = r[nxt] if nxt < n else INF
        end = min(start + p[job] - e[job], next_arrival, d[job])
        cur = job
        if end <= start:                        # overhead used up the time before the next event
            t = start
            continue
        e[job] += end - start
        t = end
        if e[job] >= p[job]:
            value += v[job]
            done += 1
            pend.remove((d[job], job))
            cur = None
    return dict(value=value, done=done, missed=missed, rejected=rejected,
                decisions=decisions, preemptions=preemptions, total_value=int(sum(v)))
