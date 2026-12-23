import matplotlib.pyplot as plt
import numpy as np

from bets import *
from plot_dialogue import *


def dividing_line(ticket, price):
    """Compute where the line of distributions with an expected payout equal to
    the price meets the edges of the triangle.

    Inputs:
        ticket: payout of the ticket for each outcome, shape (n,)
        price: price of the ticket as a share of the pot

    Outputs:
        end points of the line, shape (k, 3)
    """
    corners = clip(list(np.eye(len(ticket))), ticket, price)
    return np.array([p for p in corners if abs(ticket @ p - price) < 1e-9])


def settle(ticket, price, pot):
    """Compute the stakes and the net results of both persons.

    Inputs:
        ticket: payout of the ticket for each outcome, shape (n,)
        price: price of the ticket as a share of the pot
        pot: total amount of money in the bet

    Outputs:
        tuple (stakes, results) with the stake per person, shape (2,), and the
            net result per person and outcome, shape (2, n)
    """
    stakes = pot * np.array([1 - price, price])
    buyer = pot * (ticket - price)
    return stakes, np.array([-buyer, buyer])


def draw_triangle(ax, C, D, ticket, price, names):
    """Draw the triangle with both opinions and the dividing line.

    Inputs:
        ax: matplotlib axes to draw on
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        ticket: payout of the ticket for each outcome, shape (n,)
        price: price of the ticket as a share of the pot
        names: names of the outcomes

    Outputs:
        None, the axes are modified in place
    """
    ax.fill(*CORNERS.T, facecolor="none", edgecolor=MUTED, lw=1.3)
    for M, color, label in [(C, FOREST, "Person 1"), (D, TAN, "Person 2")]:
        corners = to_xy(region(M))
        ax.fill(*corners.T, facecolor=color, edgecolor=color, alpha=0.5,
                lw=1.5)
        ax.text(*corners.mean(axis=0), label, ha="center", va="center",
                color=INK, weight="bold", fontsize=12)
    ax.plot(*to_xy(dividing_line(ticket, price)).T, "--", color=RUST, lw=2,
            label=f"Dividing line: expected payout = price ({price:.2%} of the pot)")
    for corner, name, offset, va in zip(CORNERS, names,
                                        [(0, -10), (0, -10), (0, 8)],
                                        ["top", "top", "bottom"]):
        ax.annotate(f"{name} certain", corner, offset, ha="center", va=va,
                    textcoords="offset points", fontsize=12, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False,
              fontsize=11)


def draw_stakes(ax, stakes, pot):
    """Draw the stakes of both persons as shares of the pot.

    Inputs:
        ax: matplotlib axes to draw on
        stakes: stake per person, shape (2,)
        pot: total amount of money in the bet

    Outputs:
        None, the axes are modified in place
    """
    left = 0
    for person, stake, color in zip(["Person 1", "Person 2"], stakes,
                                    [FOREST, TAN]):
        ax.barh(0, stake, left=left, height=0.5, color=color, edgecolor=PARCHMENT,
                lw=2)
        ax.text(left + stake / 2, 0.36, f"{person} stakes €{stake:.2f}",
                ha="center", va="bottom", color=INK, fontsize=11)
        left += stake
    ax.set_title(f"Stakes in the pot of €{pot:.2f}", loc="left", fontsize=12,
                 weight="bold", color=INK)
    ax.set_xlim(0, pot)
    ax.set_ylim(-0.3, 0.75)
    ax.axis("off")


def draw_results(ax, results, names):
    """Draw the net result of both persons for each outcome.

    Inputs:
        ax: matplotlib axes to draw on
        results: net result per person and outcome, shape (2, n)
        names: names of the outcomes

    Outputs:
        None, the axes are modified in place
    """
    rows, height = np.arange(len(names)), 0.34
    limit = abs(results).max() * 1.4
    for shift, person, gains, color in zip([-height / 2, height / 2],
                                           ["Person 1", "Person 2"], results,
                                           [FOREST, TAN]):
        ax.barh(rows + shift, gains, height=height, color=color,
                edgecolor=PARCHMENT, lw=2, label=person)
        for row, gain in zip(rows + shift, gains):
            side = 1 if gain >= 0 else -1
            sign = "+" if gain >= 0 else "−"
            ax.annotate(f"{sign}€{abs(gain):.2f}", (gain, row), (5 * side, 0),
                        textcoords="offset points", va="center", color=INK,
                        ha="left" if side > 0 else "right", fontsize=10)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(rows, [f"{name} wins" for name in names], fontsize=11,
                  color=INK)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.set_xlim(-limit, limit)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_title("Net result by election outcome", loc="left", fontsize=12,
                 weight="bold", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
              frameon=False, fontsize=11)


def plot_bet(C, D, pot=100, names=("Anna", "Ben", "Clara"), filename=None):
    """Find the best bet between two persons and plot the triangle, the stakes
    and the results.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        pot: total amount of money in the bet
        names: names of the outcomes
        filename: name of the image inside the plots folder, None to skip
            saving

    Outputs:
        matplotlib figure, raises ValueError if an opinion is contradictory or
            agreement is possible
    """
    for person, M in [("Person 1", C), ("Person 2", D)]:
        if incohrence_check(M) is not None:
            raise ValueError(f"{person} contradicts themselves, no bet possible")
    bet = best_bet(C, D)
    if bet is None:
        raise ValueError("agreement is possible, no bet to plot")

    strength, ticket, price = bet
    stakes, results = settle(ticket, price, pot)

    fig = plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1],
                            height_ratios=[1, 2.6], hspace=0.3, wspace=0.22,
                            left=0.03, right=0.97, top=0.86, bottom=0.1)
    draw_triangle(fig.add_subplot(grid[:, 0]), C, D, ticket, price, names)
    draw_stakes(fig.add_subplot(grid[0, 1]), stakes, pot)
    draw_results(fig.add_subplot(grid[1, 1]), results, names)
    fig.suptitle(f"Both expect to gain at least €{pot * strength / 2:.2f}",
                 fontsize=16, color=INK)
    if filename:
        save_plot(fig, filename)
    return fig


if __name__ == "__main__":
    ANNA, BEN, CLARA = 0, 1, 2
    NAMES, POT = ("Anna", "Ben", "Clara"), 100

    person_1 = opinion(multiple(ANNA, 3, BEN), at_most(CLARA, 0.3))
    person_2 = opinion(multiple(BEN, 1, ANNA), at_least(CLARA, 0.1))

    plot_bet(person_1, person_2, POT, NAMES, "example_bet.png")

    strength, ticket, price = best_bet(person_1, person_2)
    stakes, results = settle(ticket, price, POT)
    print(f"Strength of the dissent: {strength:.4f}")
    print(f"Stakes: Person 1 €{stakes[0]:.2f}, Person 2 €{stakes[1]:.2f}")
    print(f"Guaranteed expected gain: "
          f"Person 1 €{POT * (price - value(ticket, person_1, 1)):.2f}, "
          f"Person 2 €{POT * (value(ticket, person_2, -1) - price):.2f}")
    for name, payout, first, second in zip(NAMES, ticket, *results):
        print(f"{name} wins: ticket pays €{POT * payout:.2f}, "
              f"Person 1 {first:+.2f}, Person 2 {second:+.2f}")
    plt.show()
