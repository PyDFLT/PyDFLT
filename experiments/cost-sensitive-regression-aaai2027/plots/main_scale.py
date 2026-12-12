"""
Main scale experiment (Fig. 4): per problem size, the mean test regret against the mean training time (in seconds)
of every method. With --per-seed, one marker per seed instead, joined by a line (appendix). It also prints the
runtime per component of SALT and C-SALT (appendix table).

Reads results/main_scale.csv (see results/README.md). Methods whose mean regret is more
than 25% above that of MSE (`in_figure` false in the file) are drawn in a strip at the top of the panel, off the scale
(a broken y-axis), with their regret as the strip's tick, except in CVRP20, which shows every method on the scale.
Panels whose y-axis does not start at 0 have a break at the bottom. With --no-cutoff (and always with --per-seed),
every method is drawn on the scale, without breaks, and every panel starts at 0.

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/main_scale.py [--per-seed] [--no-cutoff]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import EXPERIMENT_DIR, save
from matplotlib import colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import FixedLocator, MaxNLocator
from matplotlib.transforms import blended_transform_factory

RESULTS = EXPERIMENT_DIR / "results" / "main_scale.csv"
ROWS = [("cvrp", [20, 30, 40]), ("tsp", [100, 250, 500, 1000]), ("knapsack", [100, 250, 500, 1000])]
TITLES = {"cvrp": "CVRP", "tsp": "TSP", "knapsack": "KS"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times"], "mathtext.fontset": "cm", "font.size": 7})

# Blues of seaborn's cubehelix_palette(6, start=0.2, rot=-0.3, dark=0.2, light=0.8, hue=1)
BLUES = [
    (0.6681, 0.853434, 0.873124),
    (0.524596, 0.736782, 0.820663),
    (0.41529, 0.59838, 0.755936),
    (0.335105, 0.45059, 0.662146),
    (0.267236, 0.304059, 0.528012),
]
# label in the file -> (legend label, marker, color, legend order)
STYLES = {
    "SALT": ("$\\ell_\\text{SALT}$", "P", "#FF8507", 1),
    "C-SALT": ("$\\ell_\\text{C-SALT}$", "X", "#E60008", 0),
    "LAVA": ("$\\ell_\\text{LAVA}$", "h", "#FFF28E", 6),
    "CaVE": ("$\\ell_\\text{CaVE}$", "D", "#DDE681", 7),
    "MSE": ("$\\ell_\\text{MSE}$", "o", "#2F7A39", 8),
    "MAP (cache 5%)": ("$\\ell_\\text{MAP}^{(\\text{cache }5\\%)}$", ">", "#56AD4F", 9),
    "MAP (cache 0%)": ("$\\ell_\\text{MAP}^{(\\text{cache }0\\%)}$", "<", "#9CCC6E", 10),
    "SPO+": ("$\\ell_\\text{SPO+}$", "s", BLUES[4], 11),
    "SPO+ (lr 0.1)": ("$\\ell_\\text{SPO+}^{lr=0.1}$", "^", BLUES[3], 12),
    "SPO+ (cache 5%)": ("$\\ell_\\text{SPO+}^{(\\text{cache }5\\%)}$", ">", BLUES[1], 13),
    "SPO+ (cache 0%)": ("$\\ell_\\text{SPO+}^{(\\text{cache }0\\%)}$", "<", BLUES[0], 14),
    "SPO+ (relax)": ("$\\ell_\\text{SPO+}^{(\\text{relax})}$", "v", BLUES[2], 15),
}
MARKER_SCALE = {"o": 0.9, "s": 0.6, "P": 0.95, "X": 0.85, "<": 1.5, ">": 1.5, "v": 1.5, "^": 1.5, "D": 0.6}
STRIP = 0.24  # height of the strip of off-scale methods at the top of a panel, relative to the scaled part
GAP = 0.06  # height of the gap between the scaled part and the strip, relative to the scaled part
X_TICKS = {
    **{("cvrp", size): [0, 1000, 2000, 3000] for size in (20, 30, 40)},
    **{("tsp", size): [0, 1000, 2000, 3000] for size in (100, 250, 500)},
    ("tsp", 1000): [0, 1000, 2000, 3000, 4000],
}
NO_BREAK = {("cvrp", 20)}  # panels that show every method on the scale, without a break
# panels whose y-axis starts at 0 in the mean figure; the per-seed figure starts every panel at 0
Y_MIN = {("tsp", 100): 0.0, ("tsp", 250): 0.0, ("tsp", 500): 0.0, ("tsp", 1000): 0.0, ("cvrp", 20): 0.0, ("cvrp", 30): 0.0, ("cvrp", 40): 0.0}
# top of the y-axis where the automatic one leaves the last tick too close to the edge (mean figure only)
Y_MAX = {("knapsack", 100): 21.7, ("knapsack", 1000): 275.0, ("cvrp", 30): 19.5, ("tsp", 1000): 1580.0}
# hand-set y-ticks (mean figure only)
Y_TICKS = {("tsp", 1000): [0, 500, 1000, 1500]}
# more room below the lowest marker, relative to the range of the data (default 0.05; mean figure only)
# bottom of the y-axis where the lowest tick needs more room above the break (mean figure only)
Y_BOTTOM = {("knapsack", 100): 9.0, ("knapsack", 1000): 85.0}
BOTTOM_PAD = {**{("knapsack", size): 0.12 for size in (100, 250, 500, 1000)}, ("cvrp", 20): 0.12, ("cvrp", 30): 0.12}
TIMING = [
    "t_train_mse_s",
    "t_train_mae_s",
    "t_val_solves_s",
    "t_c_solves_s",
    "t_init_model_s",
    "t_c_build_s",
    "t_c_solves_init_s",
    "fit_time_s",
    "selection_overhead_s",
    "runtime_s",
]


def triangle(marker: str) -> MarkerPath:
    """A triangle marker centred on its centroid, so it sits on the point like the other markers."""
    verts = {">": [(1, 0), (-1, 1), (-1, -1)], "<": [(-1, 0), (1, 1), (1, -1)], "^": [(-1, -1), (1, -1), (0, 1)], "v": [(-1, 1), (1, 1), (0, -1)]}[marker]
    centroid = np.mean(verts, axis=0)
    points = [(x - centroid[0], y - centroid[1]) for x, y in verts] + [(0.0, 0.0)]
    return MarkerPath(np.array(points, dtype=float), [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.CLOSEPOLY])


def marker_of(marker: str):
    return triangle(marker) if marker in "<>^v" else marker


def size_of(marker: str) -> float:
    return 80 * MARKER_SCALE.get(marker, 1.0)


def load(path: Path) -> dict[tuple[str, int], dict[str, list[dict]]]:
    """(problem, size) -> label -> its rows (one per seed)."""
    results: dict[tuple[str, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for row in csv.DictReader(f):
            results[(row["problem"], int(row["size"]))][row["label"]].append(row)
    return results


def plot_panel(ax, rows_by_label: dict[str, list[dict]], per_seed: bool, cutoff: bool = True) -> None:
    top_order = max(style[3] for style in STYLES.values())
    for label, rows in rows_by_label.items():
        if cutoff and rows[0]["in_figure"] != "True":
            continue
        _, marker, color, order = STYLES[label]
        runtime = np.array([float(row["runtime_s"]) for row in rows])
        regret = np.array([float(row["test_regret"]) for row in rows])
        # SALT and C-SALT on top; SPO+ at the bottom
        zorder = top_order + 0.5 if label in ("SALT", "C-SALT") else 0 if label == "SPO+" else top_order - order
        if per_seed:
            if len(rows) > 1:
                closed = len(rows) > 2
                ax.plot(
                    np.r_[runtime, runtime[:1]] if closed else runtime,
                    np.r_[regret, regret[:1]] if closed else regret,
                    color=color,
                    linewidth=1.2,
                    alpha=0.9,
                    zorder=zorder - 0.1,
                    solid_joinstyle="round",
                )
            x, y, scale, width = runtime, regret, 0.45, 0.5
        else:
            x, y, scale, width = runtime.mean(), regret.mean(), 1.0, 0.6
        ax.scatter(
            x,
            y,
            s=size_of(marker) * scale,
            marker=marker_of(marker),
            facecolors=mcolors.to_rgba(color, alpha=0.8),
            edgecolors="black",
            linewidths=width,
            zorder=zorder,
            clip_on=False,  # a marker right at the top of the y-axis is drawn whole
        )


def draw_break(ax, y0: float, y1: float, sides: tuple[int, ...] = (0, 1)) -> None:
    """Breaks the box between y0 and y1 (data) on the given sides (0 left, 1 right): the side is interrupted (the
    grid runs through), with a short slash at either end."""
    across = blended_transform_factory(ax.transAxes, ax.transData)  # x in axes coordinates, y in data
    for x in sides:
        ax.add_patch(Rectangle((x - 0.012, y0), 0.024, y1 - y0, transform=across, facecolor="white", edgecolor="none", clip_on=False, zorder=4))
        for y in (y0, y1):
            for dx, dy in ((-3, -2), (3, 2)):
                ax.annotate(
                    "",
                    (x, y),
                    xycoords=across,
                    xytext=(dx, dy),
                    textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0},
                    annotation_clip=False,
                    zorder=6,
                )


def draw_breaks(ax, rows_by_label: dict[str, list[dict]], off_scale: bool, from_zero: bool) -> None:
    """
    Breaks of the y-axis around the scaled part of the panel (its current limits):
    - off_scale: the methods off the scale (`in_figure` false) in a strip at the top, behind a break: the marker at its
      mean runtime, and its mean regret (rounded) as the only tick of the strip.
    - from_zero: when the scaled part does not start at 0, a break of the y-axis right above the x-axis (left only).
    """
    bottom, top = ax.get_ylim()
    span = top - bottom
    gap = GAP * span
    ticks = [tick for tick in ax.yaxis.get_major_locator().tick_values(bottom, top) if bottom <= tick <= top]
    labels = [f"{tick:g}" for tick in ticks]
    new_bottom, new_top = bottom, top
    above = {label: rows for label, rows in rows_by_label.items() if rows[0]["in_figure"] != "True"} if off_scale else {}
    if above:
        new_top = top + gap + STRIP * span
        middle = top + gap + STRIP * span / 2
        for label, rows in above.items():
            _, marker, color, _ = STYLES[label]
            runtime = np.mean([float(row["runtime_s"]) for row in rows])
            regret = np.mean([float(row["test_regret"]) for row in rows])
            ax.scatter(
                [runtime],
                [middle],
                s=size_of(marker),
                marker=marker_of(marker),
                facecolors=mcolors.to_rgba(color, alpha=0.8),
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
            )
            ticks.append(middle)
            labels.append(f"{regret:.0f}")
        draw_break(ax, top, top + gap, sides=(0,))
    if from_zero and bottom > 0:
        new_bottom = bottom - gap
        # the white cover starts just above the x-axis, so the x-axis itself stays whole
        draw_break(ax, new_bottom, bottom, sides=(0,))
    ax.set_ylim(new_bottom, new_top)
    ax.set_yticks(ticks, labels)


def draw_legend(ax, labels: list[str]) -> None:
    """Three columns of markers with their labels, in the empty panel next to CVRP40."""
    entries = sorted(labels, key=lambda label: STYLES[label][3])
    ncol, rows_per_col = 3, int(np.ceil(len(entries) / 3))
    top, bottom, left, right = 0.9, -0.1, 0.02, 1.2
    row_step, col_width = (top - bottom) / (rows_per_col * 11.0), (right - left) / ncol
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for idx, label in enumerate(entries):
        legend_label, marker, color, _ = STYLES[label]
        col, row = divmod(idx, rows_per_col)
        x0 = left + col * col_width
        y = top - (row * 11.0 + 0.5) * row_step
        ax.scatter(
            [x0 - 0.1 * col_width],
            [y],
            s=size_of(marker),
            marker=marker_of(marker),
            facecolors=mcolors.to_rgba(color, alpha=0.8),
            edgecolors="black",
            linewidths=0.6,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(x0 + 0.1 * col_width, y, legend_label, transform=ax.transAxes, va="center", ha="left")


def print_timing(results: dict[tuple[str, int], dict[str, list[dict]]]) -> None:
    """Mean runtime per component of SALT and C-SALT over the seeds (seconds)."""
    for (problem, size), rows_by_label in results.items():
        for label in ("SALT", "C-SALT"):
            rows = rows_by_label.get(label, [])
            if not rows:
                continue
            parts = []
            for key in TIMING:
                values = [float(row[key]) for row in rows if row[key] != ""]
                if values and any(values):
                    parts.append(f"{key.removesuffix('_s')} {np.mean(values):.1f}")
            print(f"{TITLES[problem]}{size} {label} ({rows[0]['method']}): {', '.join(parts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-seed", action="store_true", help="One marker per seed instead of the mean.")
    parser.add_argument("--no-cutoff", action="store_true", help="Draw every method in the panel, with the axes fitted to the data.")
    parser.add_argument("--results", type=Path, default=RESULTS, help="The results file (default: results/main_scale.csv).")
    args = parser.parse_args()
    if args.per_seed:
        args.no_cutoff = True  # the per-seed figure (appendix) shows every result

    results = load(args.results)
    columns = max(len(sizes) for _, sizes in ROWS)
    fig, axes = plt.subplots(len(ROWS), columns, figsize=(7.75, 1.5 * len(ROWS)), squeeze=False)
    drawn: set[str] = set()
    for row_idx, (problem, sizes) in enumerate(ROWS):
        for col_idx, size in enumerate(sizes):
            ax = axes[row_idx, col_idx]
            rows_by_label = results[(problem, size)]
            # panels drawn without a break: every method on the scale
            break_axis = not args.no_cutoff and (problem, size) not in NO_BREAK
            plot_panel(ax, rows_by_label, args.per_seed, cutoff=break_axis)
            drawn |= set(rows_by_label)
            ax.set_title(f"{TITLES[problem]}{size}", pad=0)  # right on top of the panel, as in the paper
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))  # round ticks, e.g. no 12.5
            if (problem, size) in Y_TICKS and not args.no_cutoff:
                ax.yaxis.set_major_locator(FixedLocator(Y_TICKS[(problem, size)]))
            if (problem, size) in X_TICKS:
                ax.set_xticks(X_TICKS[(problem, size)])
            from_zero = (problem, size) in Y_MIN or args.no_cutoff
            if from_zero:
                ax.set_ylim(bottom=0.0)
            (x_left, x_right), (y_bottom, y_top) = ax.get_xlim(), ax.get_ylim()
            ax.set_xlim(x_left - 0.05 * (x_right - x_left), x_right + 0.05 * (x_right - x_left))
            y_pad = 0.05 * (y_top - y_bottom)
            top = Y_MAX[(problem, size)] if (problem, size) in Y_MAX and not args.no_cutoff else y_top + y_pad
            bottom_pad = BOTTOM_PAD.get((problem, size), 0.05) * (y_top - y_bottom) if not args.no_cutoff else y_pad
            bottom = y_bottom if from_zero else y_bottom - bottom_pad
            if (problem, size) in Y_BOTTOM and not args.no_cutoff:
                bottom = Y_BOTTOM[(problem, size)]
            ax.set_ylim(bottom, top)
            if not args.no_cutoff:
                draw_breaks(ax, rows_by_label, off_scale=break_axis, from_zero=True)
        for col_idx in range(len(sizes), columns):
            axes[row_idx, col_idx].axis("off")
    draw_legend(axes[0, columns - 1], sorted(drawn))
    plt.tight_layout(rect=[0, 0, 1, 1.0])
    print_timing(results)
    suffix = "_per_seed" if args.per_seed else "_no_cutoff" if args.no_cutoff else ""
    save(fig, f"main_scale{suffix}.png")


if __name__ == "__main__":
    main()
