import numpy as np
from scipy.optimize import linprog

N = 3

def at_least(i, q):
    """Encode the statement P(i) >= q as a linear inequality.

    Inputs:
        i: index of the outcome
        q: lower bound for its probability

    Outputs:
        tuple (g, h) encoding the statement as g @ p >= h
    """
    g = np.zeros(N)
    g[i] = 1
    return g, q


def at_most(i, q):
    """Encode the statement P(i) <= q as a linear inequality.

    Inputs:
        i: index of the outcome
        q: upper bound for its probability

    Outputs:
        tuple (g, h) encoding the statement as g @ p >= h
    """
    g = np.zeros(N)
    g[i] = -1
    return g, -q


def multiple(i, k, j): #P(i) >= k*P(j)
    """Encode the statement P(i) >= k * P(j) as a linear inequality.

    Inputs:
        i: index of the more likely outcome
        k: factor between the two probabilities
        j: index of the outcome compared against

    Outputs:
        tuple (g, h) encoding the statement as g @ p >= h
    """
    g = np.zeros(N)
    g[i] = 1
    g[j] = -k
    return g, 0.0


def opinion(*statements):
    """Combine several statements into one opinion.

    Inputs:
        *statements: tuples (g, h) as returned by at_least, at_most or multiple

    Outputs:
        tuple (G, h) with one row of G and one entry of h per statement
    """
    return (np.array([g for g, _ in statements], float),
            np.array([h for _, h in statements], float))


def incohrence_check(opinion):
    """Check whether an opinion contradicts itself and prove it with bets that
    lose in every outcome.

    Inputs:
        opinion: opinion as a pair (G, h) with G @ p >= h

    Outputs:
        None if the opinion is coherent, otherwise a tuple (y, t) with the
            weights of the bets and the guaranteed loss of their combination
    """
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
    """Project a point onto the half-space of all p with g @ p >= h.

    Inputs:
        x: point to project, shape (n,)
        g: normal vector of the half-space, shape (n,)
        h: bound of the half-space

    Outputs:
        nearest point in the half-space, shape (n,)
    """
    return x + max(0.0, h - g @ x) / (g @ g) * g


def to_simplex(y):
    """Project a point onto the set of probability distributions.

    Inputs:
        y: point to project, shape (n,)

    Outputs:
        nearest probability distribution, shape (n,)
    """
    u = np.sort(y)[::-1]
    theta = (np.cumsum(u) - 1) / np.arange(1, len(y) + 1)
    k = np.nonzero(u > theta)[0][-1]
    return np.maximum(y - theta[k], 0)


def to_opinion(x, M, runden=20000, tol=1e-13):
    """Project a point onto an opinion with Dykstra's algorithm.

    Inputs:
        x: point to project, shape (n,)
        M: coherent opinion as a pair (G, h) with G @ p >= h
        runden: maximum number of rounds
        tol: change per round below which the algorithm stops

    Outputs:
        nearest distribution that fits the opinion, shape (n,)
    """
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
    """Let two persons answer each other with the nearest distribution they can
    accept.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        start: first proposal, shape (n,)
        max_rounds: maximum number of rounds
        tol: change per round below which the dialogue stops

    Outputs:
        list of tuples (c, d, gap) with both answers and their Euclidean
            distance per round
    """
    d, path = np.array(start, float), []
    for _ in range(max_rounds):
        c = to_opinion(d, C)
        d_new = to_opinion(c, D)
        path.append((c, d_new, np.linalg.norm(c - d_new)))
        if abs(d_new - d).max() < tol:
            break
        d = d_new

    return path


def value(ticket, M, sign):
    """Compute the highest or lowest expected payout of a ticket over an
    opinion.

    Inputs:
        ticket: payout of the ticket for each outcome, shape (n,)
        M: opinion as a pair (G, h) with G @ p >= h
        sign: 1 for the highest value, -1 for the lowest value

    Outputs:
        extreme expected payout as a float, raises ValueError if the linear
            program has no solution
    """
    G, h = M
    r = linprog(-sign * ticket, A_ub=-G, b_ub=-h,
                A_eq=np.ones((1, len(ticket))), b_eq=[1])
    if r.status != 0:
        raise ValueError(f"no expected value available: {r.message}")
    return -sign * r.fun


def best_bet(C, D, tol=1e-9):
    """Find the bet with the largest guaranteed gap between the valuations of
    two persons.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        tol: strength below which agreement is assumed

    Outputs:
        None if agreement is possible, otherwise a tuple (strength, ticket,
            price) where person 2 buys the ticket from person 1, raises
            ValueError if an opinion is contradictory
    """
    (G1, h1), (G2, h2) = C, D
    n, m1, m2 = G1.shape[1], len(h1), len(h2)
    I, ones, zeros = np.eye(n), np.ones((1, n)), np.zeros
    A = np.block([[-I, I, -I],
                  [I, -I, -I],
                  [-G1, zeros((m1, 2 * n))],
                  [zeros((m2, n)), -G2, zeros((m2, n))]])
    r = linprog(np.r_[zeros(2 * n), np.full(n, 0.5)],
                A_ub=A, b_ub=np.r_[zeros(2 * n), -h1, -h2],
                A_eq=np.block([[ones, zeros((1, 2 * n))],
                               [zeros((1, n)), ones, zeros((1, n))]]),
                b_eq=[1, 1])
    if r.status != 0:
        raise ValueError(f"no bet available: {r.message}")
    if r.fun < tol:
        return None

    prices = -r.ineqlin.marginals
    ticket = prices[:n] - prices[n:2 * n]
    ticket = ticket - ticket.min()
    price = (value(ticket, C, 1) + value(ticket, D, -1)) / 2
    return r.fun, ticket, price
