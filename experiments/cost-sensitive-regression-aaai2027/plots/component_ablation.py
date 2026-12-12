"""
Component ablation (Fig. 2 and its MAE counterpart in the appendix): the test regret of every combination of the
components C, S and A on a base loss, relative to SPO+ on the same seed and averaged over the seeds.

Each column is one order of adding the three components, from the base loss at the top to CSA at the bottom. A colored
segment is the improvement from adding that component (C red, S orange, A navy); a gray segment is a worsening. Each
combination is marked by a horizontal line, with its name to the right of the panel.

Reads results/component_ablation.csv (see results/README.md).

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/component_ablation.py --base-loss mse
    python experiments/cost-sensitive-regression-aaai2027/plots/component_ablation.py --base-loss mae
"""

import argparse
import itertools
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from common import read_results, save
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times"], "mathtext.fontset": "cm", "font.size": 7})

PROBLEMS = [("shortest_path", 5, "SP5x5"), ("knapsack", 32, "KS32"), ("tsp", 20, "TSP20")]
COMPONENTS = "CSA"  # the columns are the orders of adding them, from C -> S -> A on the left to A -> S -> C on the right
RED, ORANGE, NAVY = "#D62828", "#F77F00", "#003049"
COLORS = {"C": RED, "S": ORANGE, "A": NAVY}  # C red as C-SALT, S orange as SALT
TEXT_COLORS = dict(COLORS)  # the labels in the same colors
# Trial: warm colors of the scale figure (C-SALT red, SALT orange, LAVA yellow), light to dark A, S, C.
WARM_COLORS = {"C": "#E60008", "S": "#FF8507", "A": "#FFF28E"}
WARM_TEXT_COLORS = {"C": "#C00007", "S": "#E67806", "A": "#FFF28E"}
# Trial: the default colors with C in the C-SALT red of the scale figure.
PALETTES = {
    "warm": (WARM_COLORS, WARM_TEXT_COLORS),
    "red-c": ({"C": "#E60008"}, {"C": "#C00007"}),
    "purple-a": ({"C": "#E60008", "S": "#FF8507", "A": "#6A3D9A"}, {"C": "#C00007", "S": "#E67806", "A": "#6A3D9A"}),
    "navy-a": ({"C": "#D62828", "S": "#F77F00", "A": "#003049"}, {"C": "#D62828", "S": "#F77F00", "A": "#003049"}),
    "gold-a": ({"C": "#D62828", "S": "#F77F00", "A": "#FCBF49"}, {"C": "#D62828", "S": "#F77F00", "A": "#FCBF49"}),
    "gold-a-scale": ({"C": "#E60008", "S": "#FF8507", "A": "#FCBF49"}, {"C": "#E60008", "S": "#FF8507", "A": "#FCBF49"}),
}
GRAY = "#B0B0B0"
DASH = 0.4  # length of the single dash in a column where a combination does not occur, in bar widths
RIGHT_EXTEND = 0.3  # length of the reference lines to the right of the bars, in bar widths

LABEL_SIZE = 6  # font size of the labels and tick labels next to the panels
LABEL_GAP = 0.05  # minimal vertical distance between two labels, as a fraction of the y-range of the panel
MERGE = 0.01  # labels whose values differ less than this fraction go on one line, e.g. "SA/CSA"
# Manual shifts of label lines, in units of the label gap (negative is down), where the automatic placement looks off
NUDGES = {("mse", "knapsack", 32): {("CA", "A"): -0.3, ("S",): -0.3, ("CS",): -0.3, ("SA", "CSA"): -0.4}}
BOTTOMS = {("mse", "tsp", 20): 0.7}  # manual lowest tick, to keep SPO+ further from the bottom
PAIR_OFFSET = 1.0  # points that the worse label of such a pair is raised, and the better one lowered


def combination(subset: str) -> str:
    """The name of a combination of components in the paper's order, e.g. 'CSA'."""
    return "".join(c for c in "CSA" if c in subset)


def method(base_loss: str, subset: str) -> str:
    return base_loss if not subset else f"{base_loss}-{combination(subset)}"


def mean_relative_regret(rows: list[dict], problem: str, size: int, base_loss: str) -> dict[str, float]:
    """Mean over the seeds of the test regret divided by that of SPO+ on the same seed, per combination."""
    regret = defaultdict(dict)
    for row in rows:
        if row["problem"] == problem and row["size"] == size:
            regret[row["method"]][row["seed"]] = row["test_regret"]
    reference = regret["spo_plus"]
    means = {}
    for subset in ["", *("".join(s) for n in (1, 2, 3) for s in itertools.combinations("CSA", n))]:
        values = regret[method(base_loss, subset)]
        seeds = sorted(set(values) & set(reference))
        if len(seeds) != len(reference):
            print(f"Warning: {problem}{size} {method(base_loss, subset)} has {len(seeds)} of {len(reference)} seeds")
        means[combination(subset) or base_loss.upper()] = float(np.mean([values[s] / reference[s] for s in seeds]))
    means["SPO+"] = 1.0
    return means


def colored_label(ax: plt.Axes, x: float, y: float, labels: list[str]) -> None:
    """Writes one label, or two separated by a slash, left-aligned at (x, y) with the letters C, A and S in their colors.
    Of two labels, the first (the worse) is raised and the second lowered by PAIR_OFFSET points."""
    renderer = ax.figure.canvas.get_renderer()
    font = FontProperties(family="serif", size=LABEL_SIZE)
    shifts = [PAIR_OFFSET, -PAIR_OFFSET] if len(labels) == 2 else [0.0] * len(labels)
    segments = []
    for i, (text, dy) in enumerate(zip(labels, shifts, strict=True)):
        if i > 0:
            segments.append(("/", "black", 0.0))
        letters = [(text, "black")] if text in {"MSE", "MAE", "SPO+"} else [(ch, TEXT_COLORS[ch]) for ch in text]
        segments += [(segment, color, dy) for segment, color in letters]
    dx = 0.0
    for segment, color, dy in segments:
        ax.annotate(
            segment, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha="left", va="center", fontsize=LABEL_SIZE, color=color, annotation_clip=False
        )
        dx += renderer.get_text_width_height_descent(segment, font, ismath=False)[0] * 72 / ax.figure.dpi


def merge(values: dict[str, float], tolerance: float) -> dict[tuple[str, ...], float]:
    """Groups labels whose values differ less than the fraction `tolerance` from their neighbor, to write them on one
    line (highest value first), at the mean of their values. At most two labels per line, to fit next to the panel."""
    labels = sorted(values, key=values.get, reverse=True)
    groups = [[labels[0]]]
    for previous, label in itertools.pairwise(labels):
        if values[previous] - values[label] < tolerance * values[previous] and len(groups[-1]) < 2:  # pairs only: fits
            groups[-1].append(label)
        else:
            groups.append([label])
    return {tuple(group): float(np.mean([values[label] for label in group])) for group in groups}


def spread(values: dict[str, float], gap: float) -> dict[str, float]:
    """Label positions close to `values` with at least `gap` between neighbors (keeps their order)."""
    labels = sorted(values, key=values.get)
    positions = [values[label] for label in labels]
    for _ in range(100):  # push overlapping neighbors apart, symmetrically, until none overlap
        moved = False
        for i in range(len(positions) - 1):
            overlap = gap - (positions[i + 1] - positions[i])
            if overlap > 1e-9:
                positions[i] -= overlap / 2
                positions[i + 1] += overlap / 2
                moved = True
        if not moved:
            break
    return dict(zip(labels, positions, strict=True))


LABELS = ["C", "S", "A", "CS", "CA", "SA", "CSA", "SPO+"]  # and the base loss


def plot_panel(ax: plt.Axes, means: dict[str, float], base_label: str, title: str, positions: dict[tuple[str, ...], float]) -> None:
    orders = list(itertools.permutations(COMPONENTS))
    for idx, order in enumerate(orders):
        values = [means[combination(order[:i]) or base_label] for i in range(4)]
        best = values[0]
        for i, component in enumerate(order):
            previous, current = values[i], values[i + 1]
            if current > previous:  # worsening: a thin gray bar
                ax.bar(idx, current - previous, width=0.5, bottom=previous, color=GRAY, linewidth=0, zorder=1.5)
            elif current < best:  # improvement: only the newly gained part, below the best value so far
                ax.bar(idx, best - current, width=1.0, bottom=current, color=COLORS[component], linewidth=0, zorder=1)
            best = min(best, current)

    n = len(orders)
    # Vertical lines between the columns, from the base loss to CSA
    low, high = sorted((means[base_label], means["CSA"]))
    ax.vlines([i - 0.5 for i in range(n + 1)], low, high, colors="black", linewidth=0.8, zorder=1.6)

    # A line per combination: solid under the columns where it occurs, a single short dash in the middle of the
    # other columns
    occurs = defaultdict(set)
    for idx, order in enumerate(orders):
        for i in range(1, 4):
            occurs[combination(order[:i])].add(idx)
    for label in [base_label, *LABELS]:
        value = means[label]
        solid = sorted(occurs.get(label, ()))
        segments = [[(i - 0.5, value), (i + 0.5, value)] for i in solid]
        segments.append([(n - 0.5, value), (n - 0.5 + RIGHT_EXTEND, value)])
        if label != "SPO+":
            segments += [[(i - DASH / 2, value), (i + DASH / 2, value)] for i in range(n) if i not in solid]
        ax.add_collection(LineCollection(segments, colors="black", linewidths=0.8, zorder=2))
    for group, position in positions.items():
        colored_label(ax, n - 0.5 + 2 * RIGHT_EXTEND, position, list(group))  # aligned with the tick labels

    ax.set_xlim(-0.5, n - 0.5 + RIGHT_EXTEND)
    ax.set_xticks([])
    for side in ("top", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["right"].set_position(("data", n - 0.5))
    ax.yaxis.tick_right()
    x0, x1 = ax.transData.transform([(n - 0.5, 0), (n - 0.5 + RIGHT_EXTEND, 0)])[:, 0]
    length = abs(x1 - x0) * 72.0 / ax.figure.dpi
    ax.tick_params(axis="y", length=length, pad=length, labelsize=LABEL_SIZE)
    ax.text(0.43, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=7)


def top_tick(high: float, low: float, labels: list[float], gap: float) -> float | None:
    """The highest multiple of 0.1 between `low` and `high` that is at least `gap` away from every label (the ticks share
    the column right of the panel with the labels); None if there is none."""
    tick = np.floor(high * 10) / 10
    while tick > low + gap:
        if all(abs(tick - label) >= gap for label in labels):
            return round(tick, 10)
        tick = round(tick - 0.1, 10)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-loss", choices=["mse", "mae"], default="mse")
    parser.add_argument(
        "--palette",
        choices=["default", "warm", "red-c", "purple-a", "navy-a", "gold-a", "gold-a-scale"],
        default="default",
        help="warm: A yellow, S orange, C red; red-c: the default with C red; purple-a: A purple, S orange, "
        "C red; navy-a: A navy, C red, S orange; gold-a: as navy-a with A gold; gold-a-scale: gold-a with "
        "the C-SALT red and SALT orange of the scale figure.",
    )
    args = parser.parse_args()
    if args.palette in PALETTES:
        COLORS.update(PALETTES[args.palette][0])
        TEXT_COLORS.update(PALETTES[args.palette][1])

    rows = read_results("component_ablation")
    fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(3.375, 1.8))
    fig.canvas.draw()
    for ax, (problem, size, title) in zip(axes, PROBLEMS, strict=True):
        means = mean_relative_regret(rows, problem, size, args.base_loss)
        for label, value in sorted(means.items(), key=lambda item: -item[1]):
            print(f"{title} {label}: {value:.3f}")
        low, high = min(means.values()), max(means.values())
        bottom = np.floor((low - 1.5 * LABEL_GAP * (high - low)) * 10) / 10  # room for the labels below the lowest
        bottom = BOTTOMS.get((args.base_loss, problem, size), bottom)
        gap = LABEL_GAP * (high - bottom)
        ax.set_ylim(bottom - 0.05 * (high - bottom), high + 0.05 * (high - bottom))
        groups = merge({label: means[label] for label in [args.base_loss.upper(), *LABELS]}, MERGE)
        positions = spread(groups, gap)
        for group, shift in NUDGES.get((args.base_loss, problem, size), {}).items():
            positions[group] += shift * gap
        top = top_tick(high, bottom, list(positions.values()), 1.3 * gap)  # a bit more room than between labels
        ax.set_yticks([bottom] if top is None else [bottom, top])
        plot_panel(ax, means, args.base_loss.upper(), title, positions)
    axes[0].set_ylabel("absolute regret, relative to SPO+")
    axes[0].yaxis.set_label_coords(-0.2, 0.5)
    fig.subplots_adjust(wspace=0.5, right=0.89, left=0.05, top=0.92, bottom=0.0)
    suffix = "" if args.palette == "default" else f"_{args.palette}"
    save(fig, f"component_ablation_{args.base_loss}{suffix}.png", dpi=300, pad_inches=0.01)


if __name__ == "__main__":
    main()
