"""Gradient check for the hand-written backward pass."""
import numpy as np

from titan_sim.model import init_params, loss_and_grads


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    B, N = 5, 6
    S = rng.uniform(0, 2, (B, N, 4))
    X = rng.uniform(-1, 2, (B, N, 4))
    G = rng.uniform(-1, 2, (B, 4))
    M = np.arange(N)[None, :] < rng.integers(2, N + 1, B)[:, None]
    Y = rng.uniform(0, 1, (B, N)) * M
    Y /= Y.sum(1, keepdims=True)
    p = init_params(3)
    p["bs"] += 0.3
    p["b"] += 0.2
    _, g, _ = loss_and_grads(p, S, X, G, M, Y)
    eps = 1e-6
    for k in p:
        flat = p[k].reshape(-1)
        for i in rng.choice(flat.size, min(6, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp = loss_and_grads(p, S, X, G, M, Y)[0]
            flat[i] = old - eps
            lm = loss_and_grads(p, S, X, G, M, Y)[0]
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - g[k].reshape(-1)[i]) < 1e-5 + 1e-4 * abs(num), (k, i, num, g[k].reshape(-1)[i])
