"""Best subset of jobs: which jobs to finish to get the most value.

One machine, preemption allowed, each job has a release time, a deadline and a
processing time. A set of jobs can all be finished iff EDF finishes them, so the
problem is: pick the subset with the largest value that EDF can schedule.

Solved exactly as a small MILP (HiGHS through scipy). The time line is cut at every
release time and deadline; y[j,k] = how much of job j runs in piece k.
    max  sum v_j x_j
    s.t. sum_k y[j,k] = p_j x_j        (job j gets all its time if chosen)
         sum_j y[j,k] <= length of k   (one machine)
         x_j in {0,1}, y >= 0, y[j,k] only inside [r_j, d_j]
"""
import heapq

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def edf_feasible(rel, dl, proc):
    """True if preemptive EDF finishes every job by its deadline."""
    n = len(rel)
    order = sorted(range(n), key=lambda j: rel[j])
    left = list(proc)
    heap = []
    t = 0
    i = 0
    while i < n or heap:
        if not heap and t < rel[order[i]]:
            t = rel[order[i]]
        while i < n and rel[order[i]] <= t:
            j = order[i]
            heapq.heappush(heap, (dl[j], j))
            i += 1
        dj, j = heap[0]
        nxt = rel[order[i]] if i < n else float("inf")
        run = min(left[j], nxt - t)
        t += run
        left[j] -= run
        if left[j] == 0:
            heapq.heappop(heap)
            if t > dj:
                return False
        elif t >= dj:
            return False
    return True


def best_subset(rel, dl, proc, val, gap=1e-6, time_limit=60.0):
    """Returns (chosen mask, total value, solver status string)."""
    rel = np.asarray(rel, dtype=np.int64)
    dl = np.asarray(dl, dtype=np.int64)
    proc = np.asarray(proc, dtype=np.int64)
    val = np.asarray(val, dtype=float)
    n = len(rel)
    chosen = np.zeros(n, dtype=bool)
    idx = np.nonzero(proc <= dl - rel)[0]          # jobs that fit on their own
    if len(idx) == 0:
        return chosen, 0.0, "empty"
    r_, d_, p_, v_ = rel[idx], dl[idx], proc[idx], val[idx]
    if edf_feasible(r_.tolist(), d_.tolist(), p_.tolist()):
        chosen[idx] = True
        return chosen, float(v_.sum()), "all-fit"

    m = len(idx)
    cuts = np.unique(np.concatenate([r_, d_]))
    length = np.diff(cuts).astype(float)
    k_first = np.searchsorted(cuts, r_)
    k_end = np.searchsorted(cuts, d_)
    count = k_end - k_first
    n_y = int(count.sum())
    job_of_y = np.repeat(np.arange(m), count)
    piece_of_y = np.repeat(k_first, count) + (np.arange(n_y) - np.repeat(np.cumsum(count) - count, count))

    rows = np.concatenate([np.arange(m), job_of_y, m + piece_of_y])
    cols = np.concatenate([np.arange(m), m + np.arange(n_y), m + np.arange(n_y)])
    data = np.concatenate([-p_.astype(float), np.ones(n_y), np.ones(n_y)])
    A = coo_matrix((data, (rows, cols)), shape=(m + len(length), m + n_y)).tocsr()
    lo = np.concatenate([np.zeros(m), np.full(len(length), -np.inf)])
    hi = np.concatenate([np.zeros(m), length])
    c = np.concatenate([-v_, np.zeros(n_y)])
    integrality = np.concatenate([np.ones(m), np.zeros(n_y)])
    bounds = Bounds(np.zeros(m + n_y), np.concatenate([np.ones(m), length[piece_of_y]]))
    res = milp(c, integrality=integrality, bounds=bounds,
               constraints=LinearConstraint(A, lo, hi),
               options=dict(mip_rel_gap=gap, time_limit=time_limit))
    if res.x is None:
        raise RuntimeError("MILP found no solution: " + str(res.message))
    x = res.x[:m] > 0.5
    chosen[idx[x]] = True
    status = "optimal" if res.status == 0 else "time-limit"
    return chosen, float(v_[x].sum()), status


def offline_opt(inst):
    """Clairvoyant upper bound for a whole instance (true run times, no overheads)."""
    _, value, status = best_subset(inst["r"], inst["d"], inst["p"], inst["v"])
    return value, status
