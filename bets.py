import numpy as np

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