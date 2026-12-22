import matplotlib.pyplot as plt
import numpy as np

from bets import *

CORNERS = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
BLUE, GREEN = "#052346", "#129304"

def to_xy(p):
    """Barycentric coordinates: distribution(s) -> point(s) in the plane."""
    return np.atleast_2d(p) @ CORNERS


def clip(polygon, g, h):
    """Cut a polygon of distributions down to the part with g @ p >= h."""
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
    """Corners of an opinion: the whole triangle, cut once per statement."""
    polygon = list(np.eye(3))
    for g, h in zip(*M):
        polygon = clip(polygon, g, h - 1e-12)       # tolerance for rounding
    return np.array(polygon)


def plot_dialogue(C, D, start, names=("Anna", "Ben", "Clara"), filename=None):
    for person, M in [("Person 1", C), ("Person 2", D)]:
        if incohrence_check(M) is not None:
            raise ValueError(f"{person} contradicts themselves, nothing to plot")

    path = dialogue(C, D, start)
    c, d, gap = path[-1]
    agreement = gap < 1e-6

    fig, ax = plt.subplots(figsize=(8, 7.4))
    ax.fill(*CORNERS.T, facecolor="none", edgecolor="#444444", lw=1.3)
    for M, color, label in [(C, BLUE, "Person 1"), (D, GREEN, "Person 2")]:
        ax.fill(*to_xy(region(M)).T, facecolor=color, edgecolor=color,
                alpha=0.35, lw=1.5, label=label)

    # The conversation: start, c1, d1, c2, d2, ...
    steps = [np.array(start, float)] + [p for c_k, d_k, _ in path
                                        for p in (c_k, d_k)]
    ax.plot(*to_xy(steps).T, "-", color="#222222", lw=0.9,
            label=f"Dialogue ({len(path)} rounds)")
    ax.plot(*to_xy(start).T, "s", color="#222222", ms=8, mfc="white",
            label="Start", zorder=4)

    if agreement:
        ax.plot(*to_xy(d).T, "*", color="#222222", ms=16, zorder=5,
                label="Agreement at (" + ", ".join(f"{v:.2f}" for v in d) + ")")
        title = "Agreement possible"
    else:
        for p, text, dx, align in [(c, "c*", -8, "right"), (d, "d*", 8, "left")]:
            if to_xy(c)[0, 0] > to_xy(d)[0, 0]:     # keep labels outside
                dx, align = -dx, {"left": "right", "right": "left"}[align]
            ax.plot(*to_xy(p).T, "o", color="#222222", ms=7, zorder=5)
            ax.annotate(text, to_xy(p)[0], (dx, 7), textcoords="offset points",
                        ha=align, weight="bold", fontsize=13)
        # Dividing line: all p with w @ p = w @ midpoint
        w = d - c
        triangle, level = list(np.eye(3)), w @ (c + d) / 2
        ends = [p for p in clip(triangle, w, level)
                if abs(w @ p - level) < 1e-9]
        ax.plot(*to_xy(ends).T, "--", color="#222222", lw=1.4,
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
        fig.savefig(filename, dpi=160)
        print(f"{title} after {len(path)} rounds, saved as {filename}")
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