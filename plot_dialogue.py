from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bets import *

CORNERS = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
FOREST, TAN = "#2F4F2F", "#B98A56"
RUST, PARCHMENT = "#9C3D1E", "#F4EAD5"
INK, MUTED = "#3B2A1A", "#6B5640"
PLOTS = Path(__file__).resolve().parent / "plots"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua",
                   "Georgia", "DejaVu Serif"],
    "figure.facecolor": PARCHMENT,
    "axes.facecolor": PARCHMENT,
    "text.color": INK,
})


def to_xy(p):
    """Convert distributions from barycentric coordinates to points in the
    plane.

    Inputs:
        p: one distribution of shape (3,) or several of shape (k, 3)

    Outputs:
        points in the plane, shape (k, 2)
    """
    return np.atleast_2d(p) @ CORNERS


def clip(polygon, g, h):
    """Cut a polygon of distributions down to the part with g @ p >= h.

    Inputs:
        polygon: list of corners in order
        g: normal vector of the cutting line
        h: bound of the cutting line

    Outputs:
        list of the corners of the remaining polygon
    """
    result = []
    for k, q in enumerate(polygon):
        p = polygon[k - 1]                          # previous corner
        slack_p, slack_q = g @ p - h, g @ q - h
        if (slack_p >= 0) != (slack_q >= 0):        # the edge crosses the line
            s = slack_p / (slack_p - slack_q)
            result.append(p + s * (q - p))
        if slack_q >= 0:
            result.append(q)
    return result


def region(M):
    """Compute the corners of an opinion by cutting the whole triangle once per
    statement.

    Inputs:
        M: opinion as a pair (G, h) with G @ p >= h

    Outputs:
        corners of the opinion in order, shape (k, 3)
    """
    polygon = list(np.eye(3))
    for g, h in zip(*M):
        polygon = clip(polygon, g, h - 1e-12)       # tolerance for rounding
    return np.array(polygon)


def save_plot(fig, filename):
    """Save a figure in the plots folder and create the folder if necessary.

    Inputs:
        fig: matplotlib figure to save
        filename: name of the image inside the plots folder

    Outputs:
        path of the saved image
    """
    PLOTS.mkdir(exist_ok=True)
    path = PLOTS / filename
    fig.savefig(path, dpi=160)
    return path


def plot_dialogue(C, D, start, names=("Anna", "Ben", "Clara"), filename=None):
    """Plot two opinions, their dialogue and the resulting agreement or
    dissent.

    Inputs:
        C: opinion of person 1 as a pair (G, h) with G @ p >= h
        D: opinion of person 2 as a pair (G, h) with G @ p >= h
        start: first proposal, shape (3,)
        names: names of the outcomes
        filename: name of the image inside the plots folder, None to skip
            saving

    Outputs:
        matplotlib figure, raises ValueError if an opinion is contradictory
    """
    for person, M in [("Person 1", C), ("Person 2", D)]:
        if incohrence_check(M) is not None:
            raise ValueError(f"{person} contradicts themselves, nothing to plot")

    path = dialogue(C, D, start)
    c, d, gap = path[-1]
    agreement = gap < 1e-6

    fig, ax = plt.subplots(figsize=(8, 7.4))
    ax.fill(*CORNERS.T, facecolor="none", edgecolor=MUTED, lw=1.3)
    for M, color, label in [(C, FOREST, "Person 1"), (D, TAN, "Person 2")]:
        ax.fill(*to_xy(region(M)).T, facecolor=color, edgecolor=color,
                alpha=0.5, lw=1.5, label=label)

    # The conversation: start, c1, d1, c2, d2, ...
    steps = [np.array(start, float)] + [p for c_k, d_k, _ in path
                                        for p in (c_k, d_k)]
    ax.plot(*to_xy(steps).T, "-", color=INK, lw=0.9,
            label=f"Dialogue ({len(path)} rounds)")
    ax.plot(*to_xy(start).T, "s", color=INK, ms=8, mfc=PARCHMENT,
            label="Start", zorder=4)

    if agreement:
        ax.plot(*to_xy(d).T, "*", color=RUST, ms=16, zorder=5,
                label="Agreement at (" + ", ".join(f"{v:.2f}" for v in d) + ")")
        title = "Agreement possible"
    else:
        for p, text, dx, align in [(c, "c*", -8, "right"), (d, "d*", 8, "left")]:
            if to_xy(c)[0, 0] > to_xy(d)[0, 0]:     # keep labels outside
                dx, align = -dx, {"left": "right", "right": "left"}[align]
            ax.plot(*to_xy(p).T, "o", color=INK, ms=7, zorder=5)
            ax.annotate(text, to_xy(p)[0], (dx, 7), textcoords="offset points",
                        ha=align, weight="bold", fontsize=13)
        # Dividing line: all p with w @ p = w @ midpoint
        w = d - c
        triangle, level = list(np.eye(3)), w @ (c + d) / 2
        ends = [p for p in clip(triangle, w, level)
                if abs(w @ p - level) < 1e-9]
        ax.plot(*to_xy(ends).T, "--", color=RUST, lw=1.4,
                label="Dividing line")
        title = f"Genuine dissent, remaining gap {gap:.4f}"

    for corner, name, offset, va in zip(CORNERS, names,
                                        [(0, -10), (0, -10), (0, 8)],
                                        ["top", "top", "bottom"]):
        ax.annotate(f"{name} certain", corner, offset, ha="center", va=va,
                    textcoords="offset points", fontsize=12)
    ax.set_title(title, fontsize=14, pad=14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.margins(0.08)
    fig.tight_layout()
    if filename:
        saved = save_plot(fig, filename)
        print(f"{title} after {len(path)} rounds, saved as {saved}")
    return fig


if __name__ == "__main__":
    ANNA, BEN, CLARA = 0, 1, 2
    person_1 = opinion(multiple(ANNA, 2, BEN), at_most(CLARA, 0.2))
    person_2 = opinion(multiple(BEN, 1, ANNA), at_most(CLARA, 0.3))
    partner = opinion(multiple(ANNA, 1, BEN), at_least(CLARA, 0.1))

    plot_dialogue(person_1, person_2, start=[1, 0, 0],
                  filename="dialogue_dissent.png")
    plot_dialogue(partner, person_2, start=[1, 0, 0],
                  filename="dialogue_agreement.png")
    plt.show()
