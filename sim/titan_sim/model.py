"""Small DeepSets scorer in numpy, trained by imitation (soft cross-entropy).

Integer features are divided by 64 before use. For each pending job j (EDF order):
    phi_j   = relu(Ws s_j + bs)        static part, worked out once when the job arrives
    a_j     = Wa phi_j                 also at arrival
    P       = sum of phi_j             pooled over pending jobs (kept as a running sum)
    u       = Wb P + Wc g + b          once per decision
    h_j     = relu(a_j + Wd x_j + u)
    score_j = wo . h_j                 run the job with the highest score (ties: earlier deadline)
"""
import numpy as np

SCALE = 1.0 / 64.0
NAMES = ("Ws", "bs", "Wa", "Wb", "Wc", "b", "Wd", "wo")


def init_params(seed=0, H=16, Fs=4, Fd=4, G=4):
    rng = np.random.default_rng(seed)

    def he(o, i):
        return rng.normal(0.0, np.sqrt(2.0 / i), (o, i))

    return dict(Ws=he(H, Fs), bs=np.zeros(H), Wa=0.5 * he(H, H), Wb=0.1 * he(H, H),
                Wc=0.5 * he(H, G), b=np.zeros(H), Wd=he(H, Fd), wo=rng.normal(0.0, np.sqrt(1.0 / H), H))


def forward(p, S, X, G, M):
    """S, X: (B, N, 4) floats, G: (B, 4), M: (B, N) bool mask. Returns scores (B, N) and a cache."""
    Zs = S @ p["Ws"].T + p["bs"]
    Phi = np.maximum(Zs, 0.0) * M[..., None]
    P = Phi.sum(1)
    U = P @ p["Wb"].T + G @ p["Wc"].T + p["b"]
    Z = Phi @ p["Wa"].T + X @ p["Wd"].T + U[:, None, :]
    Hd = np.maximum(Z, 0.0)
    sc = np.where(M, Hd @ p["wo"], -1e9)
    return sc, (S, X, G, M, Zs, Phi, P, Z, Hd)


def loss_and_grads(p, S, X, G, M, Y):
    """Soft cross-entropy against target distributions Y (rows sum to 1 over real jobs)."""
    sc, (S, X, G, M, Zs, Phi, P, Z, Hd) = forward(p, S, X, G, M)
    ex = np.exp(sc - sc.max(1, keepdims=True)) * M
    prob = ex / ex.sum(1, keepdims=True)
    B = len(S)
    loss = -(Y * np.log(prob + 1e-12)).sum() / B
    dsc = (prob - Y) * M / B
    g = {}
    g["wo"] = np.einsum("bn,bnh->h", dsc, Hd)
    dZ = dsc[..., None] * p["wo"] * (Z > 0)
    g["Wd"] = np.einsum("bnh,bnf->hf", dZ, X)
    dU = dZ.sum(1)
    g["Wb"] = dU.T @ P
    g["Wc"] = dU.T @ G
    g["b"] = dU.sum(0)
    g["Wa"] = np.einsum("bnh,bni->hi", dZ, Phi)
    dPhi = dZ @ p["Wa"] + (dU @ p["Wb"])[:, None, :]
    dZs = dPhi * (Zs > 0) * M[..., None]
    g["Ws"] = np.einsum("bnh,bnf->hf", dZs, S)
    g["bs"] = dZs.sum((0, 1))
    return loss, g, prob


def targets(votes, mask):
    """Votes -> distributions. Rows with no votes are dropped (returned keep-mask)."""
    tot = votes.sum(1)
    keep = tot > 0
    Y = np.zeros_like(votes, dtype=float)
    Y[keep] = votes[keep] / tot[keep, None]
    return Y * mask, keep


def as_float(d, idx):
    return (d["S"][idx].astype(float) * SCALE, d["X"][idx].astype(float) * SCALE,
            d["G"][idx].astype(float) * SCALE, d["mask"][idx])


def train(data, teacher="B", epochs=40, batch=256, lr=3e-3, seed=0, H=16, val=None, log=None, init=None):
    """Adam on soft cross-entropy. `data` is a packed dict (see data.pack)."""
    Y, keep = targets(data["v" + teacher], data["mask"])
    idx_all = np.nonzero(keep)[0]
    p = init or init_params(seed, H=H)
    m1 = {k: np.zeros_like(v) for k, v in p.items()}
    m2 = {k: np.zeros_like(v) for k, v in p.items()}
    rng = np.random.default_rng(seed)
    step = 0
    history = []
    for ep in range(epochs):
        rng.shuffle(idx_all)
        rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))        # cosine decay
        tot = 0.0
        for i in range(0, len(idx_all), batch):
            idx = idx_all[i:i + batch]
            S, X, G, M = as_float(data, idx)
            loss, g, _ = loss_and_grads(p, S, X, G, M, Y[idx])
            tot += loss * len(idx)
            step += 1
            for k in p:
                m1[k] = 0.9 * m1[k] + 0.1 * g[k]
                m2[k] = 0.999 * m2[k] + 0.001 * g[k] ** 2
                p[k] -= rate * (m1[k] / (1 - 0.9 ** step)) / (np.sqrt(m2[k] / (1 - 0.999 ** step)) + 1e-8)
        row = dict(epoch=ep, train_loss=tot / len(idx_all))
        if val is not None:
            row.update(evaluate(p, val, teacher))
        history.append(row)
        if log:
            log(row)
    return p, history


def evaluate(p, data, teacher="B"):
    """Loss and how often the top score is (one of) the teacher's most-voted jobs."""
    Y, keep = targets(data["v" + teacher], data["mask"])
    idx = np.nonzero(keep)[0]
    S, X, G, M = as_float(data, idx)
    sc, _ = forward(p, S, X, G, M)
    ex = np.exp(sc - sc.max(1, keepdims=True)) * M
    prob = ex / ex.sum(1, keepdims=True)
    loss = -(Y[idx] * np.log(prob + 1e-12)).sum() / len(idx)
    pick = sc.argmax(1)
    votes = data["v" + teacher][idx]
    agree = votes[np.arange(len(idx)), pick] >= votes.max(1)
    return dict(val_loss=float(loss), val_agree=float(agree.mean()))


class FloatScorer:
    """Callable used by policies.Guarded: integer features in, job index out."""
    def __init__(self, params):
        self.p = params

    def __call__(self, S, X, g):
        p = self.p
        S = np.asarray(S, float) * SCALE
        X = np.asarray(X, float) * SCALE
        g = np.asarray(g, float) * SCALE
        Phi = np.maximum(S @ p["Ws"].T + p["bs"], 0.0)
        u = p["Wb"] @ Phi.sum(0) + p["Wc"] @ g + p["b"]
        Hd = np.maximum(Phi @ p["Wa"].T + X @ p["Wd"].T + u, 0.0)
        return int(np.argmax(Hd @ p["wo"]))


class LinearScorer:
    """Baseline: a tuned linear priority over the same 8 per-job integer features."""
    def __init__(self, params):
        self.w = np.asarray(params["w"], float)

    def __call__(self, S, X, g):
        f = np.concatenate([np.asarray(S, float), np.asarray(X, float)], axis=1) * SCALE
        return int(np.argmax(f @ self.w))


def hvdf_like_linear():
    """Start point for the linear rule: log2(value) - log2(budget), i.e. value density."""
    return dict(w=np.array([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
