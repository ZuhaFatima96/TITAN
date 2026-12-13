"""Guard check and integer features. Everything here is plain integer maths
(shifts, clamps, a cheap log2), so the FPGA can compute exactly the same numbers.
"""

# right-shift amounts used to bring times into 8-bit range
K_R = 5      # remaining budget        (<= 4000 ticks -> <= 125)
K_T = 7      # time to deadline        (<= 16000 ticks -> <= 125)
K_L = 7      # EDF laxity (signed)
K_RT = 10    # total remaining budget  (<= 128000 -> <= 125)
K_M = 8      # guard margin (signed)
K_V = 2      # value
ON = 64      # value used for a 1-bit flag

N_STATIC, N_DYN, N_GLOBAL = 4, 4, 4


def mlog2(x):
    """Mitchell's log2 with 3 fraction bits: 8*log2(x), roughly. 0 for x <= 0."""
    if x <= 0:
        return 0
    k = x.bit_length() - 1
    return (k << 3) + (((x - (1 << k)) << 3) >> k)


def clamp_u7(x):
    return 0 if x < 0 else (127 if x > 127 else x)


def clamp_s8(x):
    return -128 if x < -128 else (127 if x > 127 else x)


def guard_scan(t, ids, C, d, e):
    """Walk the pending jobs in EDF order with remaining budgets R = max(C - e, 1).

    lax[k] = d_k - t - (R_1 + ... + R_k). The guard passes when every lax[k] >= 0,
    i.e. EDF can finish all pending jobs within their budgets.
    Returns (lax list, smallest lax = margin, total remaining budget).
    """
    total = 0
    lax = []
    margin = None
    for j in ids:
        R = C[j] - e[j]
        if R < 1:
            R = 1
        total += R
        slack = d[j] - t - total
        lax.append(slack)
        if margin is None or slack < margin:
            margin = slack
    return lax, margin, total


def static_feats(C, D, v):
    """Fixed per-job features, worked out once when the job arrives."""
    return (clamp_u7(mlog2(C)), clamp_u7(mlog2(D)), clamp_u7(mlog2(v)), clamp_u7(v >> K_V))


def dyn_feats(t, j, C, d, e, cur, slack, overrun=False):
    """Per-job features that change over time.
    overrun=True adds a 5th one: how far the job has run past its budget (0 if it has not)."""
    R = C[j] - e[j]
    if R < 1:
        R = 1
    x = (clamp_u7(R >> K_R), clamp_u7((d[j] - t) >> K_T), clamp_s8(slack >> K_L), ON if j == cur else 0)
    if overrun:
        over = e[j] - C[j]
        x = x + (clamp_u7((over if over > 0 else 0) >> K_R),)
    return x


def glob_feats(n_pending, total, margin, noisy):
    return (n_pending if n_pending < 127 else 127, clamp_u7(total >> K_RT), clamp_s8(margin >> K_M), ON if noisy else 0)


def state_feats(view, lax, margin, total, overrun=False):
    """Integer features for all pending jobs (EDF order) plus the global ones."""
    C, d, v, r, e = view.C, view.d, view.v, view.r, view.e
    S = [static_feats(C[j], d[j] - r[j], v[j]) for j in view.ids]
    X = [dyn_feats(view.t, j, C, d, e, view.cur, l, overrun) for j, l in zip(view.ids, lax)]
    g = glob_feats(len(view.ids), total, margin, view.regime == "noisy")
    return S, X, g
