import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from bets import *

ANNA, BEN, CLARA = 0, 1, 2

# Running example, written out as (G, h) with G @ p >= h. The coherence and
# projection tests therefore do not depend on the statement functions.
PERSON_1 = (np.array([[1., -2, 0], [0, 0, -1]]), np.array([0, -0.2]))
PERSON_2 = (np.array([[-1., 1, 0], [0, 0, -1]]), np.array([0, -0.3]))
VERTICES_1 = np.array([[1, 0, 0], [2/3, 1/3, 0], [8/15, 4/15, 3/15], [4/5, 0, 1/5]])
VERTICES_2 = np.array([[0, 1, 0], [1/2, 1/2, 0], [7/20, 7/20, 6/20], [0, 7/10, 3/10]])


def close(actual, expected, tol=1e-6):
    """Assert that two values agree up to an absolute tolerance.

    Inputs:
        actual: computed value or array
        expected: expected value or array
        tol: allowed absolute difference

    Outputs:
        None, raises AssertionError on a mismatch
    """
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)


def satisfies(p, M, tol=1e-6):
    """Check whether p is a probability distribution that fits opinion M.

    Inputs:
        p: candidate distribution, shape (n,)
        M: opinion as a pair (G, h) with G @ p >= h
        tol: allowed violation

    Outputs:
        True if p fits the opinion, otherwise False
    """
    G, h = M
    return bool(abs(np.sum(p) - 1) <= tol and np.min(p) >= -tol
                and np.all(G @ p >= h - tol))


def is_empty(M):
    """Check independently of the tested code whether no distribution fits an
    opinion.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h

    Outputs:
        True if the opinion is empty, otherwise False
    """
    G, h = M
    n = G.shape[1]
    status = linprog(np.zeros(n), A_ub=-G, b_ub=-h,
                     A_eq=np.ones((1, n)), b_eq=[1]).status
    assert status in (0, 2)                     # solved or infeasible
    return status == 2


# --------------------------------------------------------------- statements

@pytest.mark.parametrize("statement, g, h", [
    (at_least(ANNA, 0.3), [1, 0, 0], 0.3),
    (at_least(CLARA, 0.5), [0, 0, 1], 0.5),
    (at_most(CLARA, 0.2), [0, 0, -1], -0.2),
    (at_most(ANNA, 0.7), [-1, 0, 0], -0.7),
    (multiple(ANNA, 2, BEN), [1, -2, 0], 0),
    (multiple(CLARA, 1.5, ANNA), [-1.5, 0, 1], 0),
], ids=["at_least_anna", "at_least_clara", "at_most_clara", "at_most_anna",
        "anna_2x_ben", "clara_1.5x_anna"])
def test_statement_coefficients(statement, g, h):
    """Each statement must produce the expected coefficients.

    Inputs:
        statement: tuple (g, h) to check
        g: expected coefficients
        h: expected bound

    Outputs:
        None
    """
    close(statement[0], g)
    close(statement[1], h)


@pytest.mark.parametrize("statement, meaning", [
    (at_least(BEN, 0.4), lambda p: p[BEN] >= 0.4),
    (at_most(BEN, 0.4), lambda p: p[BEN] <= 0.4),
    (multiple(ANNA, 2, BEN), lambda p: p[ANNA] >= 2 * p[BEN]),
], ids=["at_least", "at_most", "multiple"])
def test_statement_meaning(statement, meaning):
    """The inequality g @ p >= h must agree with the sentence it encodes.

    Inputs:
        statement: tuple (g, h) to check
        meaning: function that evaluates the sentence for a distribution

    Outputs:
        None
    """
    g, h = statement
    for p in np.random.default_rng(0).dirichlet(np.ones(3), 300):
        assert (g @ p >= h) == meaning(p)


# ------------------------------------------------------------------ opinion

def test_opinion_stacks_statements_in_order():
    """The rows of an opinion must follow the order of the statements.

    Inputs:
        None

    Outputs:
        None
    """
    G, h = opinion(at_least(BEN, 0.1), multiple(ANNA, 2, BEN))
    assert G.shape == (2, 3) and h.shape == (2,)
    assert G.dtype == float and h.dtype == float
    close(G, [[0, 1, 0], [1, -2, 0]])
    close(h, [0.1, 0])


def test_opinion_with_a_single_statement():
    """A single statement must still produce a matrix and a vector.

    Inputs:
        None

    Outputs:
        None
    """
    G, h = opinion(at_least(ANNA, 0.3))
    assert G.shape == (1, 3) and h.shape == (1,)


def test_opinion_running_example():
    """The statements of person 1 must produce the opinion of the running
    example.

    Inputs:
        None

    Outputs:
        None
    """
    M = opinion(multiple(ANNA, 2, BEN), at_most(CLARA, 0.2))
    close(M[0], PERSON_1[0])
    close(M[1], PERSON_1[1])
    assert satisfies(np.array([0.8, 0, 0.2]), M)
    assert not satisfies(np.array([0.5, 0.4, 0.1]), M)      # Anna < 2 * Ben
    assert not satisfies(np.array([0.6, 0.1, 0.3]), M)      # Clara > 20 %


# --------------------------------------------------------- incohrence_check

CYCLE = (np.array([[1., -2, 0], [0, 1, -2], [-2, 0, 1]]), np.zeros(3))
OVERPROMISED = (np.eye(3), np.array([0.5, 0.4, 0.2]))


def assert_dutch_book(M, result):
    """Assert that the result proves the contradiction and is not merely
    different from None.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h
        result: tuple (weights, loss) returned by incohrence_check

    Outputs:
        None, raises AssertionError if the bets do not always lose
    """
    G, h = M
    weights, loss = result
    assert loss > 0
    assert np.min(weights) >= -1e-9
    close(np.sum(weights), 1)
    payoff = weights @ (G - h[:, None])         # one entry per outcome
    assert payoff.max() <= -loss + 1e-7         # loses in EVERY outcome


@pytest.mark.parametrize("M, loss", [(CYCLE, 1/3), (OVERPROMISED, 1/30)],
                         ids=["cycle", "overpromised"])
def test_incoherent_examples(M, loss):
    """Known contradictions must be found with the expected weights and loss.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h
        loss: expected guaranteed loss

    Outputs:
        None
    """
    result = incohrence_check(M)
    assert result is not None, "contradiction not detected"
    assert_dutch_book(M, result)
    close(result[0], [1/3, 1/3, 1/3])
    close(result[1], loss)


@pytest.mark.parametrize("M", [PERSON_1, PERSON_2], ids=["person_1", "person_2"])
def test_running_example_is_coherent(M):
    """Both opinions of the running example must be free of contradictions.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h

    Outputs:
        None
    """
    assert incohrence_check(M) is None


def test_exactly_one_distribution_left_is_coherent():
    """An opinion that only allows one distribution (0.5 + 0.3 + 0.2 = 1) must
    still count as coherent.

    Inputs:
        None

    Outputs:
        None
    """
    assert incohrence_check((np.eye(3), np.array([0.5, 0.3, 0.2]))) is None


def test_single_impossible_statement():
    """A single probability above 100 % must be detected as a contradiction.

    Inputs:
        None

    Outputs:
        None
    """
    M = (np.array([[1., 0, 0]]), np.array([1.2]))           # P(Anna) >= 120 %
    result = incohrence_check(M)
    assert result is not None
    assert_dutch_book(M, result)
    close(result[1], 0.2)


def test_both_persons_together_are_incoherent():
    """The combined statements of both persons must contradict each other.

    Inputs:
        None

    Outputs:
        None
    """
    M = (np.r_[PERSON_1[0], PERSON_2[0]], np.r_[PERSON_1[1], PERSON_2[1]])
    result = incohrence_check(M)
    assert result is not None
    assert_dutch_book(M, result)


@pytest.mark.parametrize("n", [3, 5])
def test_incoherence_matches_feasibility_on_random_opinions(n):
    """The check must agree with an independent feasibility test on random
    opinions.

    Inputs:
        n: number of outcomes

    Outputs:
        None
    """
    rng, seen = np.random.default_rng(0), {True: 0, False: 0}
    for _ in range(200):
        M = rng.normal(size=(3, n)), rng.normal(size=3) * 0.5
        empty, result = is_empty(M), incohrence_check(M)
        assert (result is not None) == empty
        if empty:
            assert_dutch_book(M, result)
        seen[empty] += 1
    assert min(seen.values()) >= 10             # both cases really occurred


# ------------------------------------------------------------- to_halfspace

@pytest.mark.parametrize("x, g, h, expected", [
    ([0.2, 0.4, 0.4], [1, -2, 0], 0, [0.32, 0.16, 0.4]),    # outside
    ([0.8, 0.1, 0.1], [1, -2, 0], 0, [0.8, 0.1, 0.1]),      # inside
    ([0.4, 0.2, 0.4], [1, -2, 0], 0, [0.4, 0.2, 0.4]),      # on the boundary
    ([0, 0, 0], [0, 2, 0], 1, [0, 0.5, 0]),                 # h != 0
], ids=["outside", "inside", "boundary", "nonzero_h"])
def test_halfspace(x, g, h, expected):
    """The projection onto a half-space must match values computed by hand.

    Inputs:
        x: point to project
        g: normal vector of the half-space
        h: bound of the half-space
        expected: expected projection

    Outputs:
        None
    """
    close(to_halfspace(np.array(x, float), np.array(g, float), h), expected)


# --------------------------------------------------------------- to_simplex

@pytest.mark.parametrize("y, expected", [
    ([0.9, 0.5, -0.2], [0.7, 0.3, 0]),
    ([-0.2, 0.9, 0.5], [0, 0.7, 0.3]),
    ([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]),
    ([0, 0, 0], [1/3, 1/3, 1/3]),
    ([5, 0, 0], [1, 0, 0]),
], ids=["example", "unsorted", "already_inside", "zeros", "far_away"])
def test_simplex(y, expected):
    """The projection onto the simplex must match values computed by hand.

    Inputs:
        y: point to project
        expected: expected projection

    Outputs:
        None
    """
    close(to_simplex(np.array(y, float)), expected)


def test_simplex_is_the_nearest_point():
    """The projection z must satisfy the variational inequality <y - z, e - z>
    <= 0 for every vertex e.

    Inputs:
        None

    Outputs:
        None
    """
    for y in np.random.default_rng(0).normal(size=(200, 4)) * 2:
        z = to_simplex(y)
        close(z.sum(), 1)
        assert z.min() >= 0
        assert ((np.eye(4) - z) @ (y - z)).max() <= 1e-9


# --------------------------------------------------------------- to_opinion

TRAP = (np.array([[1., -2, 0], [0, 0, 1]]), np.array([0, 0.4]))


def test_opinion_projection_dykstra_trap():
    """The projection must be the nearest point, whereas (0.41, 0.19, 0.40)
    means the corrections q are missing.

    Inputs:
        None

    Outputs:
        None
    """
    close(to_opinion([0.1, 0.9, 0], TRAP), [0.4, 0.2, 0.4], 1e-5)


def test_opinion_projection_hand_calculation():
    """The projection onto a single statement must match the calculation by
    hand.

    Inputs:
        None

    Outputs:
        None
    """
    M = (np.array([[1., -2, 0]]), np.zeros(1))
    close(to_opinion([0.2, 0.4, 0.4], M), [13/35, 13/70, 31/70], 1e-5)


def test_opinion_projection_between_the_two_persons():
    """The closest pair of the running example must map onto itself.

    Inputs:
        None

    Outputs:
        None
    """
    c, d = np.array([8, 4, 3]) / 15, np.array([6, 6, 3]) / 15
    close(to_opinion(d, PERSON_1), c, 1e-5)
    close(to_opinion(c, PERSON_2), d, 1e-5)


@pytest.mark.parametrize("M, vertices", [(PERSON_1, VERTICES_1),
                                         (PERSON_2, VERTICES_2)],
                         ids=["person_1", "person_2"])
def test_opinion_projection_is_the_nearest_point(M, vertices):
    """The projection must be valid, nearest to the start and unchanged when
    repeated.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h
        vertices: corners of the opinion, shape (k, 3)

    Outputs:
        None
    """
    for x in np.random.default_rng(0).normal(size=(50, 3)):
        z = to_opinion(x, M)
        assert satisfies(z, M, 1e-5)
        assert ((vertices - z) @ (x - z)).max() <= 1e-5
        close(to_opinion(z, M), z, 1e-5)        # projecting twice = once


def test_opinion_projection_keeps_points_inside():
    """Points inside an opinion must not move.

    Inputs:
        None

    Outputs:
        None
    """
    for M, vertices in [(PERSON_1, VERTICES_1), (PERSON_2, VERTICES_2)]:
        inside = vertices.mean(axis=0)
        close(to_opinion(inside, M), inside)


def test_opinion_projection_does_not_modify_its_input():
    """The projection must leave the point and the opinion unchanged.

    Inputs:
        None

    Outputs:
        None
    """
    x = np.array([0.1, 0.9, 0])
    G, h = TRAP[0].copy(), TRAP[1].copy()
    to_opinion(x, (G, h))
    close(x, [0.1, 0.9, 0], 0)
    close(G, TRAP[0], 0)
    close(h, TRAP[1], 0)


def test_opinion_projection_matches_slsqp():
    """The projection must agree with a general-purpose solver on 100 random
    opinions.

    Inputs:
        None

    Outputs:
        None
    """
    rng, compared = np.random.default_rng(0), 0
    for _ in range(100):
        inner = rng.dirichlet(np.ones(4))       # guarantees a non-empty opinion
        G = rng.normal(size=(2, 4))
        h = G @ inner - rng.uniform(0.01, 0.1, 2)
        x = rng.dirichlet(np.ones(4))
        r = minimize(lambda p: ((p - x) ** 2).sum(), np.ones(4) / 4,
                     jac=lambda p: 2 * (p - x), bounds=[(0, 1)] * 4,
                     constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1},
                                  {"type": "ineq", "fun": lambda p: G @ p - h}],
                     method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
        if not (r.success and satisfies(r.x, (G, h))):
            continue                            # the reference solver failed
        compared += 1
        close(to_opinion(x, (G, h)), r.x, 1e-4)
    assert compared >= 90


# -------------------------------------------------------------- all together

def test_full_chain_from_statements_to_projection():
    """Statements, coherence check and projection must work together.

    Inputs:
        None

    Outputs:
        None
    """
    person_1 = opinion(multiple(ANNA, 2, BEN), at_most(CLARA, 0.2))
    person_2 = opinion(multiple(BEN, 1, ANNA), at_most(CLARA, 0.3))
    assert incohrence_check(person_1) is None
    assert incohrence_check(person_2) is None
    # Starting from "Clara is certain", both upper limits on Clara matter.
    close(to_opinion([0, 0, 1], person_1), [8/15, 4/15, 3/15], 1e-5)
    close(to_opinion([0, 0, 1], person_2), [0.35, 0.35, 0.3], 1e-5)



# -------------------------------------------------------------- dialogue
PERSON_1 = (np.array([[1., -2, 0], [0, 0, -1]]), np.array([0, -0.2]))
PERSON_2 = (np.array([[-1., 1, 0], [0, 0, -1]]), np.array([0, -0.3]))
# "Anna at least as likely as Ben, Clara at least 10 %": can agree with person 2
PARTNER = (np.array([[1., -1, 0], [0, 0, 1]]), np.array([0, 0.1]))
C_STAR = np.array([8, 4, 3]) / 15
D_STAR = np.array([6, 6, 3]) / 15


@pytest.mark.parametrize("start", np.eye(3), ids=["anna", "ben", "clara"])
def test_dissent_ends_at_the_closest_pair(start):
    """The dialogue must end at the closest pair from every starting point.

    Inputs:
        start: first proposal, shape (3,)

    Outputs:
        None
    """
    c, d, gap = dialogue(PERSON_1, PERSON_2, start)[-1]
    close(c, C_STAR)
    close(d, D_STAR)
    close(gap, np.sqrt(8) / 15)


def test_first_rounds_match_the_workbook():
    """The first rounds must match the table in the workbook.

    Inputs:
        None

    Outputs:
        None
    """
    path = dialogue(PERSON_1, PERSON_2, [1, 0, 0])
    close(path[0][0], [1, 0, 0])
    close(path[0][1], [0.5, 0.5, 0])
    close([gap for _, _, gap in path[:3]], [0.7071, 0.2273, 0.2192], 1e-4)


def test_every_round_is_valid():
    """Each person must only propose what they believe and the gap must be
    correct and never grow.

    Inputs:
        None

    Outputs:
        None
    """
    for start in np.random.default_rng(0).dirichlet(np.ones(3), 20):
        path = dialogue(PERSON_1, PERSON_2, start)
        for c, d, gap in path:
            assert satisfies(c, PERSON_1) and satisfies(d, PERSON_2)
            close(gap, np.linalg.norm(c - d), 1e-12)
        gaps = [gap for _, _, gap in path]
        assert np.all(np.diff(gaps) <= 1e-6)            # never grows again


@pytest.mark.parametrize("start, end", [
    ([1, 0, 0], [0.45, 0.45, 0.10]),
    ([0, 0, 1], [0.35, 0.35, 0.30]),
], ids=["from_anna", "from_clara"])
def test_agreement_depends_on_the_start(start, end):
    """The dialogue must reach the agreement that belongs to the starting
    point.

    Inputs:
        start: first proposal, shape (3,)
        end: expected agreement, shape (3,)

    Outputs:
        None
    """
    c, d, gap = dialogue(PERSON_2, PARTNER, start)[-1]
    close(gap, 0)
    close(c, end)
    close(d, end)


def test_identical_opinions_agree_immediately():
    """Two identical opinions must agree after one round.

    Inputs:
        None

    Outputs:
        None
    """
    path = dialogue(PERSON_1, PERSON_1, [0.8, 0.1, 0.1])
    assert len(path) == 1
    close(path[0][0], [0.8, 0.1, 0.1])


def test_swapping_the_speakers_swaps_the_closest_pair():
    """Swapping both persons must swap the two final answers.

    Inputs:
        None

    Outputs:
        None
    """
    c, d, _ = dialogue(PERSON_2, PERSON_1, [0, 0, 1])[-1]
    close(c, D_STAR)
    close(d, C_STAR)


def test_max_rounds_is_respected():
    """The dialogue must stop after max_rounds rounds.

    Inputs:
        None

    Outputs:
        None
    """
    assert len(dialogue(PERSON_1, PERSON_2, [1, 0, 0], max_rounds=3)) == 3


def test_stops_early_once_nothing_changes():
    """The dialogue must stop as soon as the answers no longer change.

    Inputs:
        None

    Outputs:
        None
    """
    assert len(dialogue(PERSON_1, PERSON_2, [1, 0, 0])) < 50


def test_start_is_not_modified():
    """The dialogue must leave the starting point unchanged.

    Inputs:
        None

    Outputs:
        None
    """
    start = np.array([1., 0, 0])
    dialogue(PERSON_1, PERSON_2, start)
    close(start, [1, 0, 0], 0)


def test_calls_do_not_share_their_path():
    """A second dialogue must not change the path of the first one.

    Inputs:
        None

    Outputs:
        None
    """
    first = dialogue(PERSON_1, PERSON_2, [1, 0, 0])
    rounds = len(first)
    dialogue(PERSON_1, PERSON_2, [0, 1, 0])
    assert len(first) == rounds


COUNTER_1 = opinion(at_most(BEN, 0.2), multiple(BEN, 3, ANNA))
COUNTER_2 = opinion(at_most(CLARA, 0.2), multiple(CLARA, 3, BEN))


def assert_fair_to_both(C, D, bet):
    """Assert that a bet is normalised and gives both persons the same
    guaranteed expected gain.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        bet: tuple (strength, ticket, price) returned by best_bet

    Outputs:
        None, raises AssertionError if the bet is not valid
    """
    strength, ticket, price = bet
    seller, buyer = value(ticket, C, 1), value(ticket, D, -1)
    assert strength > 0
    close(ticket.min(), 0, 1e-7)
    close(ticket.max(), 1, 1e-7)
    assert seller < price < buyer
    close(buyer - seller, strength, 1e-6)
    close(price - seller, strength / 2, 1e-6)


@pytest.mark.parametrize("ticket, M, highest, lowest", [
    ([0, 1, 0.5], PERSON_1, 11/30, 0),
    ([0, 1, 0.5], PERSON_2, 1, 0.5),
    ([1, 0, 0], COUNTER_1, 1/15, 0),
    ([1, 0, 0], COUNTER_2, 1, 11/15),
], ids=["person_1", "person_2", "counter_1", "counter_2"])
def test_value_is_the_extreme_expectation(ticket, M, highest, lowest):
    """The highest and lowest value must match results computed by hand.

    Inputs:
        ticket: payout of the ticket for each outcome, shape (n,)
        M: opinion as a pair (G, h) with G @ p >= h
        highest: expected highest value
        lowest: expected lowest value

    Outputs:
        None
    """
    close(value(np.array(ticket, float), M, 1), highest, 1e-7)
    close(value(np.array(ticket, float), M, -1), lowest, 1e-7)


@pytest.mark.parametrize("M, vertices", [(PERSON_1, VERTICES_1),
                                         (PERSON_2, VERTICES_2)],
                         ids=["person_1", "person_2"])
def test_value_matches_the_vertices(M, vertices):
    """The extreme values must be attained at the corners of the opinion.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h
        vertices: corners of the opinion, shape (k, 3)

    Outputs:
        None
    """
    for ticket in np.random.default_rng(0).normal(size=(50, 3)):
        close(value(ticket, M, 1), (vertices @ ticket).max(), 1e-7)
        close(value(ticket, M, -1), (vertices @ ticket).min(), 1e-7)


def test_best_bet_running_example():
    """The best bet of the running example must match the workbook.

    Inputs:
        None

    Outputs:
        None
    """
    bet = best_bet(PERSON_1, PERSON_2)
    close(bet[0], 2/15, 1e-7)
    close(bet[1], [0, 1, 0.5], 1e-7)
    close(bet[2], 13/30, 1e-7)
    assert_fair_to_both(PERSON_1, PERSON_2, bet)


def test_best_bet_swapping_the_roles_reverses_the_ticket():
    """Swapping buyer and seller must reverse the ticket.

    Inputs:
        None

    Outputs:
        None
    """
    strength, ticket, price = best_bet(PERSON_2, PERSON_1)
    close(strength, 2/15, 1e-7)
    close(ticket, [1, 0, 0.5], 1e-7)
    close(price, 17/30, 1e-7)


def test_best_bet_beats_the_ticket_of_the_closest_pair():
    """The best bet must be stronger than the ticket built from the closest
    Euclidean pair.

    Inputs:
        None

    Outputs:
        None
    """
    bet = best_bet(COUNTER_1, COUNTER_2)
    close(bet[0], 2/3, 1e-7)
    close(bet[1], [1, 0, 0], 1e-7)
    close(bet[2], 0.4, 1e-7)
    assert_fair_to_both(COUNTER_1, COUNTER_2, bet)

    c, d, _ = dialogue(COUNTER_1, COUNTER_2, [1, 0, 0])[-1]
    ticket = (d - c - (d - c).min()) / np.ptp(d - c)
    close(ticket, [1, 1/3, 0], 1e-5)
    gap = value(ticket, COUNTER_2, -1) - value(ticket, COUNTER_1, 1)
    close(gap, 28/45, 1e-5)
    assert gap < bet[0]


@pytest.mark.parametrize("C, D", [
    (PERSON_1, PERSON_1),
    (PERSON_2, PARTNER),
    (opinion(at_least(ANNA, 0.5)), opinion(at_most(ANNA, 0.5))),
], ids=["identical", "shared_segment", "touching"])
def test_no_bet_when_agreement_is_possible(C, D):
    """Opinions that share a distribution must not produce a bet.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h

    Outputs:
        None
    """
    assert best_bet(C, D) is None


@pytest.mark.parametrize("C, D", [(OVERPROMISED, PERSON_1),
                                  (PERSON_1, OVERPROMISED)],
                         ids=["first", "second"])
def test_best_bet_rejects_contradictory_opinions(C, D):
    """A contradictory opinion must raise a ValueError in best_bet.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h

    Outputs:
        None
    """
    with pytest.raises(ValueError):
        best_bet(C, D)


def test_value_rejects_contradictory_opinions():
    """A contradictory opinion must raise a ValueError in value.

    Inputs:
        None

    Outputs:
        None
    """
    with pytest.raises(ValueError):
        value(np.array([1., 0, 0]), OVERPROMISED, 1)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_either_agreement_or_bet_on_random_opinions(n):
    """Random opinions must allow either an agreement or a bet, but never both
    or neither.

    Inputs:
        n: number of outcomes

    Outputs:
        None
    """
    rng, seen = np.random.default_rng(1), {True: 0, False: 0}
    for _ in range(300):
        C, D = [(rng.normal(size=(2, n)), rng.normal(size=2) * 0.3)
                for _ in range(2)]
        if is_empty(C) or is_empty(D):
            continue
        disjoint = is_empty((np.r_[C[0], D[0]], np.r_[C[1], D[1]]))
        bet = best_bet(C, D)
        assert (bet is not None) == disjoint
        if disjoint:
            assert_fair_to_both(C, D, bet)
        seen[disjoint] += 1
    assert min(seen.values()) > 20
