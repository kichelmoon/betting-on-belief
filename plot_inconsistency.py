from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

from bets import *
from plot_dialogue import *

EMBER = "#C1440E"
STATEMENT_COLORS = [FOREST, TAN, EMBER]


def forced_bets(M, weights, stake):
    """Compute what the bets on the own statements pay in each outcome.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h
        weights: weight of the bet on each statement, shape (m,)
        stake: total amount of money spread over the bets

    Outputs:
        payoff per statement and outcome, shape (m, n)
    """
    G, h = M
    return stake * weights[:, None] * (G - h[:, None])


def format_money(amount):
    """Format an amount of money with an explicit sign.

    Inputs:
        amount: amount of money in euros

    Outputs:
        formatted amount as a string
    """
    if abs(amount) < 0.005:
        return "€0"
    return f"{'+' if amount > 0 else '−'}€{abs(amount):.2f}"


def draw_statements(ax, M, labels, names):
    """Draw the triangle with one region per statement and their overlaps.

    Inputs:
        ax: matplotlib axes to draw on
        M: opinion as a pair (G, h) with G @ p >= h
        labels: description of each statement
        names: names of the outcomes

    Outputs:
        None, the axes are modified in place
    """
    G, h = M
    for k, (label, color) in enumerate(zip(labels, STATEMENT_COLORS)):
        corners = region((G[[k]], h[[k]]))
        if len(corners) == 0:
            continue
        ax.fill(*to_xy(corners).T, facecolor=color, edgecolor=color, alpha=0.5,
                lw=1.5, label=f"{k + 1}: {label}")
        ax.text(*to_xy(corners).mean(axis=0), str(k + 1), ha="center",
                va="center", color=INK, weight="bold", fontsize=16)

    overlap = "Two statements hold, the third fails"
    for pair in combinations(range(len(h)), 2):
        corners = region((G[list(pair)], h[list(pair)]))
        if len(h) == 3 and len(corners) > 2:
            ax.fill(*to_xy(corners).T, facecolor=INK, edgecolor=INK, alpha=0.6,
                    lw=1, label=overlap)
            overlap = None

    ax.fill([], [], facecolor=PARCHMENT, edgecolor=MUTED, lw=1,
            label="No statement holds")
    ax.fill(*CORNERS.T, facecolor="none", edgecolor=MUTED, lw=1.3)
    for corner, name, offset, va in zip(CORNERS, names,
                                        [(0, -10), (0, -10), (0, 8)],
                                        ["top", "top", "bottom"]):
        ax.annotate(f"{name} certain", corner, offset, ha="center", va=va,
                    textcoords="offset points", fontsize=12, color=INK)
    ax.set_title("No distribution satisfies all statements", fontsize=12,
                 weight="bold", color=INK, pad=14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False,
              fontsize=11)


def draw_payoffs(ax, payoffs, colors, tags, names, limit, title):
    """Draw the payoff of one or several bets for each outcome.

    Inputs:
        ax: matplotlib axes to draw on
        payoffs: payoff per bet and outcome, shape (k, n)
        colors: color of each bet
        tags: text in front of the amounts of each bet
        names: names of the outcomes
        limit: largest absolute value on the horizontal axis
        title: heading of the axes

    Outputs:
        None, the axes are modified in place
    """
    rows, height = np.arange(len(names)), 0.78 / len(payoffs)
    for k, (payoff, color, tag) in enumerate(zip(payoffs, colors, tags)):
        positions = rows + (k - (len(payoffs) - 1) / 2) * height
        ax.barh(positions, payoff, height=height, color=color,
                edgecolor=PARCHMENT, lw=2)
        for position, amount in zip(positions, payoff):
            side = -1 if amount < -0.005 else 1
            ax.annotate(tag + format_money(amount), (amount, position),
                        (5 * side, 0), textcoords="offset points", va="center",
                        ha="left" if side > 0 else "right", color=INK,
                        fontsize=10)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(rows, [f"{name} wins" for name in names], fontsize=11,
                  color=INK)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.set_xlim(-limit, limit)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK)


def plot_inconsistency(M, labels, stake=300, names=("Anna", "Ben", "Clara"),
                       filename=None):
    """Plot why an opinion contradicts itself and the sure loss that follows.

    Inputs:
        M: contradictory opinion as a pair (G, h) with at most three statements
        labels: description of each statement
        stake: total amount of money spread over the bets
        names: names of the outcomes
        filename: name of the image inside the plots folder, None to skip
            saving

    Outputs:
        matplotlib figure, raises ValueError if the opinion is coherent or has
            more than three statements
    """
    if len(M[1]) > len(STATEMENT_COLORS):
        raise ValueError("only opinions with up to three statements supported")
    result = incohrence_check(M)
    if result is None:
        raise ValueError("the opinion is coherent, no sure loss to plot")

    weights, loss = result
    payoffs = forced_bets(M, weights, stake)
    limit = abs(payoffs).max() * 1.75

    fig = plt.figure(figsize=(14, 7.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[2, 1],
                            hspace=0.25, wspace=0.22, left=0.03, right=0.97,
                            top=0.84, bottom=0.19)
    draw_statements(fig.add_subplot(grid[:, 0]), M, labels, names)
    draw_payoffs(fig.add_subplot(grid[0, 1]), payoffs, STATEMENT_COLORS,
                 [f"{k + 1}: " for k in range(len(payoffs))], names, limit,
                 "Bets this person must consider fair")
    draw_payoffs(fig.add_subplot(grid[1, 1]), payoffs.sum(axis=0)[None], [INK],
                 [""], names, limit, "All bets combined")
    fig.suptitle(f"A sure loss of at least €{stake * loss:.2f}, whoever wins",
                 fontsize=16, color=INK)
    if filename:
        save_plot(fig, filename)
    return fig


if __name__ == "__main__":
    ANNA, BEN, CLARA = 0, 1, 2
    NAMES, STAKE = ("Anna", "Ben", "Clara"), 300

    ring = opinion(multiple(ANNA, 2, BEN), multiple(BEN, 2, CLARA),
                   multiple(CLARA, 2, ANNA))
    labels = ["Anna is at least twice as likely as Ben",
              "Ben is at least twice as likely as Clara",
              "Clara is at least twice as likely as Anna"]

    plot_inconsistency(ring, labels, STAKE, NAMES, "inconsistency_ring.png")

    weights, loss = incohrence_check(ring)
    combined = forced_bets(ring, weights, STAKE).sum(axis=0)
    print("Weights of the bets: " + ", ".join(f"{w:.3f}" for w in weights))
    print(f"Sure loss: €{STAKE * loss:.2f}")
    for name, amount in zip(NAMES, combined):
        print(f"{name} wins: {format_money(amount)}")
    plt.show()
