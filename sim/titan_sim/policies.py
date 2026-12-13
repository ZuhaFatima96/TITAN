"""Scheduling rules. A policy is called with a View and returns the id of the job to run."""
import numpy as np

from .features import guard_scan, state_feats


def edf(view):
    return view.ids[0]


def hvdf(view):
    """Highest value density (value / budget); ties go to the earlier deadline."""
    best, best_dens = None, -1.0
    for j in view.ids:
        dens = view.v[j] / view.C[j]
        if dens > best_dens:
            best, best_dens = j, dens
    return best


class Reject:
    """EDF with rejection (RED / Locke best-effort style).

    While the guard fails, set aside the job with the lowest value (or value density)
    among the jobs up to the first late one, then run EDF on what is left.
    Set-aside jobs stay pending and can still run later.
    """
    def __init__(self, key="density"):
        self.key = key

    def __call__(self, view):
        ids = list(view.ids)
        while True:
            lax, margin, _ = guard_scan(view.t, ids, view.C, view.d, view.e)
            if margin >= 0 or len(ids) == 1:
                return ids[0]
            first_late = next(i for i, slack in enumerate(lax) if slack < 0)
            if self.key == "density":
                worst = min(range(first_late + 1), key=lambda i: view.v[ids[i]] / view.C[ids[i]])
            else:
                worst = min(range(first_late + 1), key=lambda i: view.v[ids[i]])
            ids.pop(worst)


class RandomPick:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, view):
        return view.ids[self.rng.integers(len(view.ids))]


class Guarded:
    """EDF while the guard passes; otherwise ask the scorer.

    `scorer(S, X, g)` gets integer features for the pending jobs (EDF order) and
    returns the index of the job to run. With use_guard=False the scorer decides always.
    """
    def __init__(self, scorer, use_guard=True, guard_noisy=True, overrun=False):
        self.scorer = scorer
        self.use_guard = use_guard
        self.guard_noisy = guard_noisy      # False: when budgets are only estimates, always ask the scorer
        self.overrun = overrun              # True: the scorer also gets the overrun feature (5 per-job inputs)
        self.calls = 0

    def __call__(self, view):
        lax, margin, total = guard_scan(view.t, view.ids, view.C, view.d, view.e)
        guard_on = self.use_guard and (self.guard_noisy or view.regime != "noisy")
        if guard_on and margin >= 0:
            return view.ids[0]
        self.calls += 1
        S, X, g = state_feats(view, lax, margin, total, self.overrun)
        return view.ids[self.scorer(S, X, g)]


class CritFirst:
    """Mixed criticality. If any critical job is pending, run the one with the earliest deadline;
    otherwise (only best-effort jobs pending) ask the `base` policy."""
    def __init__(self, base, crit):
        self.base = base
        self.crit = crit

    def __call__(self, view):
        for j in view.ids:                  # EDF order
            if self.crit[j]:
                return j
        return self.base(view)

    @property
    def calls(self):
        return getattr(self.base, "calls", 0)


class GuardHVDF:
    """EDF while the guard passes, highest value density otherwise."""
    def __call__(self, view):
        lax, margin, _ = guard_scan(view.t, view.ids, view.C, view.d, view.e)
        if margin >= 0:
            return view.ids[0]
        return hvdf(view)


class TeacherPolicy:
    """Run a teacher online (slow: K MILPs per decision). Guarded like the student unless use_guard=False."""
    def __init__(self, inst, mode="B", K=8, seed=0, use_guard=True):
        from .teachers import label
        self.label = label
        self.inst = inst
        self.mode = mode
        self.K = K
        self.use_guard = use_guard
        self.rng = np.random.default_rng(seed)

    def __call__(self, view):
        lax, margin, _ = guard_scan(view.t, view.ids, view.C, view.d, view.e)
        if self.use_guard and margin >= 0:
            return view.ids[0]
        votes = self.label(view, self.inst, self.rng, K=self.K, modes=(self.mode,))[self.mode]
        if votes.max() <= 0:
            return view.ids[0]
        return view.ids[int(np.argmax(votes))]
