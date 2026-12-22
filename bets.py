import numpy as np
from scipy.optimize import linprog

N = 3

def at_least(i, q):
    g = np.zeros(N)
    g[i] = 1
    return g, q

def at_most(i, q):
    g = np.zeros(N)
    g[i] = 1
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

