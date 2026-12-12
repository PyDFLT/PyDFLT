"""
Bar figures of the appendix: per problem, the test regret of each method relative to MSE on the same seed, with the
standard deviation over the seeds as error bars.

    sensitivity         A^sens against A, with base loss MSE and MAE (fig:asmae); reads results/sensitivity.csv
    iterative           C against the instance weights of Lawless and Zhou, and the iterative and ensemble versions of
                        C (fig:instance-based-reweigh); reads results/cost_per_instance_ablation.csv and
                        results/cost_per_instance_iterative.csv

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/appendix_bars.py sensitivity
    python experiments/cost-sensitive-regression-aaai2027/plots/appendix_bars.py iterative
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from common import read_results, save
from matplotlib.legend_handler import HandlerBase
from scipy.stats import ttest_rel

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times"], "mathtext.fontset": "cm", "font.size": 7, "hatch.linewidth": 0.6})

PROBLEMS = [("shortest_path", 5, "SP5x5"), ("knapsack", 32, "KS32"), ("tsp", 20, "TSP20")]
# MSE green and SPO+ blue as in the scale figure; C red as in the component figure; A^sens gold, CSA^sens orange
ORANGE, RED, GREEN, BLUE = "#F77F00", "#D62828", "#2F7A39", "#444E87"
GOLD = "#FCBF49"
C_ITERATIVE, C_ENSEMBLE = ORANGE, GOLD  # orange and gold, after the red of C
# Hatch layer (pattern, color) on top of the fill for the MAE base loss: black "\\"; MSE is plain
MAE_HATCH = ("\\\\\\\\\\\\", "black")
# seaborn's cubehelix_palette(6, start=0.2, rot=-0.3, dark=0.2, light=0.8, hue=1) as hex, light to dark blue
PALETTE = ["#aadadf", "#86bcd1", "#6a99c1", "#5573a9", "#444e87", "#312c5b"]

MSE = ("mse", "$\\ell_\\text{MSE}$", (), GREEN)
LAWLESS = [(f"mse-L{w}", f"$\\ell_\\text{{W}}^{{({float(w):.1f})}}$", (), PALETTE[i + 1]) for i, w in enumerate(["0.2", "0.4", "0.6", "0.8", "1"])]
C = ("mse-C", "$\\ell_\\text{C}$", (), RED)

# Per figure: the CSV files and the bars (method, legend label, hatch layers, color), from left to right.
FIGURES = {
    "sensitivity": (
        ["sensitivity"],
        [
            MSE,
            ("mse-Asens", "$\\ell^\\text{MSE}_{\\text{A}^\\text{sens}}$", (), GOLD),
            ("mae-Asens", "$\\ell^\\text{MAE}_{\\text{A}^\\text{sens}}$", (MAE_HATCH,), GOLD),
            ("mse-CSAsens", "$\\ell^\\text{MSE}_{\\text{CSA}^\\text{sens}}$", (), ORANGE),
            ("mae-CSAsens", "$\\ell^\\text{MAE}_{\\text{CSA}^\\text{sens}}$", (MAE_HATCH,), ORANGE),
            ("mse-CSA", "$\\ell^\\text{MSE}_\\text{CSA}$", (), RED),
            ("mae-CSA", "$\\ell^\\text{MAE}_\\text{CSA}$", (MAE_HATCH,), RED),
            ("spo_plus", "$\\ell_\\text{SPO+}$", (), BLUE),
        ],
    ),
    "iterative": (
        ["cost_per_instance_ablation", "cost_per_instance_iterative"],
        [
            MSE,
            *LAWLESS,
            C,
            ("mse-C+iterative", "$\\ell_{\\text{C}^\\text{I}}$", (), C_ITERATIVE),
            ("mse-C+ensemble", "$\\ell_{\\text{C}^\\text{E}}$", (), C_ENSEMBLE),
        ],
    ),
}

# Sensitivity: small gaps between MSE | A^sens pair | CSA^sens pair | CSA pair | SPO+
GAPS = {"sensitivity": [0.0, 0.35, 0.35, 0.7, 0.7, 1.05, 1.05, 1.4]}


def draw_bar(ax, x: float, y: float, width: float, height: float, color, hatches, transform=None) -> list:
    """A filled bar with its hatch layers on top, each clipped to the bar (so the bar keeps its size)."""
    extra = {} if transform is None else {"transform": transform}
    base = plt.Rectangle((x, y), width, height, facecolor=color, linewidth=0, zorder=2, **extra)
    patches = [base]
    for k, (pattern, hatch_color) in enumerate(hatches):
        patches.append(plt.Rectangle((x, y), width, height, facecolor="none", hatch=pattern, edgecolor=hatch_color, linewidth=0, zorder=2.1 + 0.1 * k, **extra))
    return patches


class _BarHandler(HandlerBase):
    """Legend key: a small version of the bar with its hatch layers."""

    def __init__(self, color, hatches):
        super().__init__()
        self.color, self.hatches = color, hatches

    def create_artists(self, legend, orig_handle, x0, y0, width, height, fontsize, trans):
        patches = draw_bar(None, x0, y0, width, height, self.color, self.hatches, transform=trans)
        for patch in patches[1:]:
            patch.set_clip_path(patches[0])
        return patches


def ratios(rows: list[dict], problem: str, size: int, methods: list[str]) -> dict[str, np.ndarray]:
    """Per method, the test regret divided by that of MSE on the same seed (in seed order)."""
    regret = defaultdict(dict)
    for row in rows:
        if row["problem"] == problem and row["size"] == size:
            regret[row["method"]][row["seed"]] = row["test_regret"]
    reference = regret["mse"]
    out = {}
    for method in methods:
        seeds = sorted(set(regret[method]) & set(reference))
        if len(seeds) != len(reference):
            print(f"Warning: {problem}{size} {method} has {len(seeds)} of {len(reference)} seeds")
        out[method] = np.array([regret[method][s] / reference[s] for s in seeds])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=list(FIGURES))
    args = parser.parse_args()

    experiments, bars = FIGURES[args.figure]
    rows = [row for experiment in experiments for row in read_results(experiment)]
    methods = [method for method, _, _, _ in bars]
    gaps = GAPS.get(args.figure, [0.0] * len(bars))  # extra space before each bar, to separate the groups
    fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(3.375, 1.7))
    top = 0.0
    for idx, (ax, (problem, size, title)) in enumerate(zip(axes, PROBLEMS, strict=True)):
        values = ratios(rows, problem, size, methods)
        print(f"\n{title}: regret / MSE, mean (std), paired t-test against MSE on the raw regrets")
        for method in methods:
            p_value = ttest_rel(values[method], values["mse"]).pvalue if method != "mse" else float("nan")
            print(f"  {method:>16s} n={len(values[method])} {values[method].mean():.3f} ({values[method].std():.3f}) p={p_value:.3g}")
        means = [values[method].mean() for method in methods]
        stds = [values[method].std() for method in methods]
        for i, (mean, std, (method, _label, hatch, color)) in enumerate(zip(means, stds, bars, strict=True)):
            x = i + gaps[i]
            for patch in draw_bar(ax, x - 0.4, 0.0, 0.8, mean, color, hatch):
                ax.add_patch(patch)
            if method != "mse":
                ax.errorbar(x, mean, yerr=std, fmt="none", ecolor="k", elinewidth=1, capsize=0, zorder=3)
        top = max(top, max(m + s for m, s in zip(means, stds, strict=True)))
        ax.autoscale_view()
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(methods) - 0.4 + gaps[-1])
        ax.set_title(title, pad=2, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("absolute regret")
            ax.set_yticks([0.0, 0.5, 1.0])
        else:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
    for ax in axes:
        ax.set_ylim(0.0, max(top, 1.0) * 1.03)

    handles = [plt.Rectangle((0, 0), 1, 1) for _ in bars]
    labels = [label for _, label, _, _ in bars]
    handler_map = {handle: _BarHandler(color, hatch) for handle, (_, _, hatch, color) in zip(handles, bars, strict=True)}
    fig.legend(
        handles,
        labels,
        handler_map=handler_map,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(labels),
        frameon=False,
        columnspacing=0.6,
        handletextpad=0.2,
        borderaxespad=0.2,
        handlelength=0.9,
        handleheight=0.7,
    )
    fig.tight_layout(rect=[0, 0.1, 1, 1], pad=0.1, w_pad=0.6)
    save(fig, f"{args.figure}_bars.png", dpi=300, pad_inches=0.01)


if __name__ == "__main__":
    main()
