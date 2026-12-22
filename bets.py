import numpy as np
from scipy.optimize import linprog

N = 3

def at_least(i, q):
    g = np.zeros(N)
    g[i] = 1
    return g, q


def at_most(i, q):
    g = np.zeros(N)
    g[i] = -1
    return g, -q


def multiple(i, k, j): #P(i) >= k*P(j)
    g = np.zeros(N)
    g[i] = 1
    g[j] = -k
    return g, 0.0


def opinion(*statements):
    return (np.array([g for g, _ in statements], float),
            np.array([h for _, h in statements], float))


# Returns none if coherent, otherwise a bet that always loses
# Returns weights of bets with the expected loss of the combined bets
def incohrence_check(opinion):
    G, h = opinion
    m, n = G.shape
    W = G - h[:, None]
    r = linprog(np.r_[np.zeros(m), -1],
                A_ub = np.c_[W.T, np.ones(n)], b_ub = np.zeros(n),
                A_eq = [np.r_[np.ones(m), 0]], b_eq = [1],
                bounds = [(0, None)] * m + [(None, None)])
    y, t = r.x[:m], r.x[m]

    return (y, t) if t > 1e-9 else None    


def to_halfspace(x, g, h):
    return x + max(0.0, h - g @ x) / (g @ g) * g


def to_simplex(y):
    u = np.sort(y)[::-1]
    theta = (np.cumsum(u) - 1) / np.arange(1, len(y) + 1)
    k = np.nonzero(u > theta)[0][-1]
    return np.maximum(y - theta[k], 0)


def to_opinion(x, M, runden=20000, tol=1e-13):
    G, h = M
    P = [lambda z, g=g, b=b: to_halfspace(z, g, b)
    for g, b in zip(G, h)] + [to_simplex]
    x = np.array(x, float)
    q = [np.zeros_like(x) for _ in P]
    for _ in range(runden):
        start, q_old = x.copy(), [v.copy() for v in q]
        for i, proj in enumerate(P):
            y = x + q[i]
            x = proj(y)
            q[i] = y - x # Korrektur merken
        delta = abs(x - start).max() + max(abs(a - b).max() for a, b in zip(q, q_old))
        if delta < tol:
            break
    
    return x


def dialogue(C, D, start, max_rounds=1000, tol=1e-10):
    d, path = np.array(start, float), []
    for _ in range(max_rounds):
        c = to_opinion(d, C)
        d_new = to_opinion(c, D)
        path.append((c, d_new, np.linalg.norm(c - d_new)))
        if abs(d_new - d).max() < tol:
            break
        d = d_new

    return path