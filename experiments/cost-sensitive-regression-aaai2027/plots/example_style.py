"""
Shared style of the example figure, Fig. 1 of the paper (salt_three_panel.py). It draws cost vectors c, ĉ and c̃ of a
two-dimensional linear problem
max_{x in X} c^T x with X = {x >= 0 : x_1 + x_2 <= 1}, whose solutions are the vertices (1, 0) and (0, 1).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

FONT_SIZE = 8
FIG_SIZE = (3.375, 1.6)  # one AAAI column wide
X_MAX = 1.7
Y_MAX = 1.1
DPI = 300

# seaborn's cubehelix_palette(6, start=0.2, rot=-0.3, dark=0.2, light=0.8, hue=1) as hex, light to dark blue
_palette = ["#aadadf", "#86bcd1", "#6a99c1", "#5573a9", "#444e87", "#312c5b"]
COLOR_C = _palette[5]  # true cost vector c
COLOR_C_HAT = _palette[2]  # prediction ĉ, with a different solution than c
COLOR_C_TILDE = _palette[3]  # prediction c̃, with the same solution as c
COLOR_BASE_LOSS = "#2F7A39"  # base loss l (dark green, as MSE in the scale figure)
COLOR_S = "#F77F00"  # l_S (orange, as S in the component figure)
COLOR_A = "#F77F00"  # l_A (orange, as l_S in Fig. 1: orange marks the proposed loss in both examples)
COLOR_VERTEX = "black"
COLOR_FEASIBLE = "#EFEFEF"  # feasible region and the line c_1 = c_2
COLOR_EQUAL_COST_LABEL = "#9E9E9E"
COLOR_TEXT = "black"

# True: draw the \text{..} subscripts of the loss labels one size smaller than mathtext does.
SMALL_SUBSCRIPTS = False
SUB_SCALE = 0.62  # subscript size relative to the label (mathtext's own is 0.7)
SUB_DROP = 1.6  # points that the subscript baseline sits below the label baseline

plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times"],
        "mathtext.fontset": "cm",
        "font.size": FONT_SIZE,
        "hatch.linewidth": 0.5,
    }
)


def unit(x: float) -> np.ndarray:
    """The unit vector in the first quadrant with first coordinate x."""
    return np.array([x, np.sqrt(1.0 - x**2)])


def draw_vector(ax: plt.Axes, tip: np.ndarray, color, zorder: int) -> None:
    """A cost vector: an arrow from the origin; drawn even if its tip is past the end of the x-axis."""
    ax.annotate(
        "",
        xy=tuple(tip),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": color, "linewidth": 2, "shrinkA": 0, "shrinkB": 0},
        annotation_clip=False,
        zorder=zorder,
    )


def draw_problem(ax: plt.Axes) -> None:
    """The feasible region, its two vertices, the line c_1 = c_2 where the solution switches, and their labels."""
    xs = np.linspace(0.0, 1.0, 200)
    ax.fill_between(xs, 0.0, 1.0 - xs, color=COLOR_FEASIBLE, zorder=0)
    ax.scatter([0.0, 1.0], [1.0, 0.0], color=COLOR_VERTEX, s=15, zorder=10, clip_on=False)
    ax.plot([0.0, 1.0], [0.0, 1.0], color=COLOR_FEASIBLE, linewidth=1, zorder=1)
    ax.text(1.02, 1.0, r"$c_1=c_2$", color=COLOR_EQUAL_COST_LABEL, fontsize=FONT_SIZE, ha="left", va="center")
    ax.text(1.03, 0.01, r"$x^{\star}(c)=x^{\star}(\tilde{c})=(1,0)$", fontsize=FONT_SIZE, ha="left", va="bottom")
    ax.text(0.02, 1.01, r"$x^{\star}(\hat{c}) \neq x^{\star}(c)$", transform=ax.transAxes, fontsize=FONT_SIZE, ha="left", va="top")


def style_axes(ax: plt.Axes) -> None:
    """Axes from 0 with only the tick labels 0 and 1, an equal aspect ratio, and no top and right spines."""
    ax.set_xlim(0.0, X_MAX)
    ax.set_ylim(0.0, Y_MAX)
    ax.set_xlabel(r"$c_1, x_1$", fontsize=FONT_SIZE)
    ax.set_ylabel(r"$c_2, x_2$", fontsize=FONT_SIZE)
    ax.xaxis.set_label_coords(0.4, -0.06)
    ax.yaxis.set_label_coords(-0.06, 0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 1.0])
    ax.set_yticks([0.0, 1.0])
    ax.set_xticklabels(["", "1"])
    ax.set_yticklabels(["", "1"])
    # Hide the tick marks at 1 only; keep the ones at 0.
    ax.tick_params(axis="both", length=3)
    for axis in (ax.xaxis, ax.yaxis):
        for tick, value in zip(axis.get_major_ticks(), axis.get_majorticklocs(), strict=True):
            if value == 1.0:
                tick.tick1line.set_markersize(0)
                tick.tick2line.set_markersize(0)
    ax.annotate("0", xy=(0.0, 0.0), xycoords="data", xytext=(-6, -6), textcoords="offset points", ha="right", va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def label(ax: plt.Axes, x: float, y: float, parts: list[str], colors: list, ha: str = "left", va: str = "center", gap: float = 2.0) -> None:
    """
    Math parts side by side in their own colors (e.g. l(ĉ,c) = l_A(ĉ,c)), on one baseline and `gap` points apart,
    aligned as a whole at (x, y) in data coordinates. With SMALL_SUBSCRIPTS, each \\text{..} subscript is drawn as
    its own smaller text.
    """
    import re

    pieces = []  # (text, color, font size, baseline shift in points, gap before it in points)
    for k, (part, color) in enumerate(zip(parts, colors, strict=True)):
        before = gap if k > 0 else 0.0
        match = re.search(r"_\{\\text\{([^}]*)\}\}", part) if SMALL_SUBSCRIPTS else None
        if match is None:
            pieces.append((part, color, FONT_SIZE, 0.0, before))
            continue
        pieces.append((part[: match.start()] + "$", color, FONT_SIZE, 0.0, before))
        pieces.append((rf"$\mathrm{{{match.group(1)}}}$", color, FONT_SIZE * SUB_SCALE, -SUB_DROP, 0.2))
        if part[match.end() :] != "$":
            pieces.append(("$" + part[match.end() :], color, FONT_SIZE, 0.0, 0.3))

    texts = []
    for text, color, size, shift, before in pieces:
        style = {"ha": "left", "va": "baseline", "fontsize": size, "color": color, "annotation_clip": False}
        if not texts:
            texts.append(ax.annotate(text, xy=(x, y), xytext=(0, 0), textcoords="offset points", **style))
        else:  # right after the previous piece, on the baseline y
            texts.append(ax.annotate(text, xy=(1.0, y), xycoords=(texts[-1], "data"), xytext=(before, shift), textcoords="offset points", **style))

    # Align the whole label: the x shift of the first piece carries along the chain, the y shift goes to every piece.
    fig = ax.figure
    fig.canvas.draw()
    box = Bbox.union([text.get_window_extent() for text in texts])
    target_x, target_y = ax.transData.transform((x, y))
    anchor_x = {"left": box.x0, "center": 0.5 * (box.x0 + box.x1), "right": box.x1}[ha]
    anchor_y = {"bottom": box.y0, "center": 0.5 * (box.y0 + box.y1), "top": box.y1, "baseline": target_y}[va]
    points = 72.0 / fig.dpi
    shift_x, shift_y = (target_x - anchor_x) * points, (target_y - anchor_y) * points
    texts[0].xyann = (shift_x, shift_y)
    for text in texts[1:]:
        text.xyann = (text.xyann[0], text.xyann[1] + shift_y)


def save(fig: plt.Figure, name: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=DPI)
    print(f"Saved {path}")
    return path
