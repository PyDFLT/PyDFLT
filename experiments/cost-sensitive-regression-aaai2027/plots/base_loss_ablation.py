"""
Base loss ablation (Fig. 3 is --loss diff; SA, CSA and both are earlier versions): per problem and size, the test
regret of the loss with base loss MAE next to the one with base loss MSE, both normalized by the latter on the same
seed, with the standard deviation over the seeds. With --loss both, the SA and CSA bars are all normalized by MSE-SA
on the same seed. A MAE bar below 1 means MAE is the better base loss; it should not change with the problem size.
Prints a paired t-test per size.

Reads results/base_loss_ablation.csv (see results/README.md).

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/base_loss_ablation.py --loss SA
    python experiments/cost-sensitive-regression-aaai2027/plots/base_loss_ablation.py --loss CSA
    python experiments/cost-sensitive-regression-aaai2027/plots/base_loss_ablation.py --loss both
    python experiments/cost-sensitive-regression-aaai2027/plots/base_loss_ablation.py --loss diff
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from common import read_results, save
from matplotlib.legend_handler import HandlerBase
from scipy.stats import ttest_rel

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times"], "mathtext.fontset": "cm", "font.size": 7, "hatch.linewidth": 0.5})

PROBLEMS = [("shortest_path", "SP", [5, 10, 20]), ("knapsack", "KS", [32, 64, 128]), ("tsp", "TSP", [20, 40, 80])]
DIFF_COLORS = {"SA": "#F77F00", "CSA": "#D62828"}  # SALT and C-SALT in the scale figure (main_scale.py)
BASE_LOSSES = [("mse", "$\\ell_\\text{MSE}$", "#444E87"), ("mae", "$\\ell_\\text{MAE}$", "#FF8507")]


class _Prefix:
    """Legend entry that is only text (the prefix in front of the two swatches)."""


class _PrefixHandler(HandlerBase):
    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        handlebox.width = 0
        return None


def size_label(problem: str, size: int) -> str:
    return f"{size}x{size}" if problem == "shortest_path" else str(size)


def ratios(rows: list[dict], problem: str, size: int, loss: str, reference_loss: str | None = None) -> dict[str, np.ndarray]:
    """
    Per base loss, the test regret divided by that of the MSE version on the same seed (in seed order); with
    `reference_loss`, by the MSE version of that loss instead (e.g. CSA relative to MSE-SA).
    """
    regret = defaultdict(dict)
    for row in rows:
        if row["problem"] == problem and row["size"] == size:
            regret[row["method"]][row["seed"]] = row["test_regret"]
    reference = regret[f"mse-{reference_loss or loss}"]
    out = {}
    for base, _, _ in BASE_LOSSES:
        values = regret[f"{base}-{loss}"]
        seeds = sorted(set(values) & set(reference))
        out[base] = np.array([values[s] / reference[s] for s in seeds])
    return out


def plot_difference(rows: list[dict]) -> None:
    """Per size, one bar for SA and one for CSA (colors of the scale figure): the test regret of MAE vs MSE in %, same seed."""
    losses, width = ["SA", "CSA"], 0.38
    fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(3.375, 1.4), sharey=True)
    for idx, (ax, (problem, title, sizes)) in enumerate(zip(axes, PROBLEMS, strict=True)):
        for offset, loss in enumerate(losses):
            change = [100 * (ratios(rows, problem, size, loss)["mae"] - 1) for size in sizes]
            centers = np.arange(len(sizes)) + (offset - 0.5) * width
            means, stds = [c.mean() for c in change], [c.std() for c in change]
            ax.bar(centers, means, width=width * 0.9, color=DIFF_COLORS[loss], linewidth=0, zorder=2)
            ax.errorbar(centers, means, yerr=stds, fmt="none", ecolor="k", elinewidth=0.8, capsize=0, zorder=3)
            print(f"{title} {loss}: " + ", ".join(f"{size_label(problem, s)} {m:+.1f}% ({sd:.1f})" for s, m, sd in zip(sizes, means, stds, strict=True)))
        # The zero line per size, with a gap between the sizes.
        ax.hlines([0.0] * len(sizes), np.arange(len(sizes)) - 0.42, np.arange(len(sizes)) + 0.42, color="black", linewidth=0.8, zorder=4)
        ax.set_xticks(range(len(sizes)), [size_label(problem, size) for size in sizes])
        ax.xaxis.tick_top()  # the sizes under the problem name
        ax.tick_params(axis="x", length=0, pad=1)
        ax.set_xlim(-0.5, len(sizes) - 0.5)
        ax.set_title(title, pad=4, fontsize=7)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("regret of MAE vs MSE (%)")
            # Which base loss is better above and below 0, centered in the SP panel (which has room for it)
            cue = {"fontsize": 5.5, "color": "#707070", "ha": "center", "va": "center"}
            ax.text(1.0, 24, "$\\uparrow$ MSE better", **cue)
            ax.text(1.0, -24, "$\\downarrow$ MAE better", **cue)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(-60, 36)
    axes[0].set_yticks([-50, -25, 0, 25])

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=DIFF_COLORS[loss], linewidth=0) for loss in losses]
    fig.legend(
        handles,
        ["$\\ell_\\text{SALT}$", "$\\ell_\\text{C-SALT}$"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.3,
        borderaxespad=0.2,
        handlelength=0.9,
        handleheight=0.7,
    )
    fig.tight_layout(rect=[0, 0.09, 1, 1], pad=0.1, w_pad=1.0)
    save(fig, "base_loss_ablation_diff.png", dpi=300, pad_inches=0.01)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--loss",
        choices=["SA", "CSA", "both", "diff"],
        default="SA",
        help="The components on top of the base loss; both puts SA (solid) left of CSA (hatched) per size; "
        "diff shows only the MAE vs MSE change in % for SA and CSA.",
    )
    args = parser.parse_args()
    if args.loss == "diff":
        plot_difference(read_results("base_loss_ablation"))
        return

    losses = ["SA", "CSA"] if args.loss == "both" else [args.loss]
    # Bars of one size: per loss (left to right) the MSE and MAE bar, with a small gap between the losses.
    width, gap = (0.4, 0.0) if len(losses) == 1 else (0.21, 0.06)
    slots = [(loss, base) for loss in losses for base, _, _ in BASE_LOSSES]
    span = len(slots) * width + (len(losses) - 1) * gap
    offsets = [-span / 2 + width / 2 + i * width + (i // len(BASE_LOSSES)) * gap for i in range(len(slots))]

    rows = read_results("base_loss_ablation")
    fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(3.375, 1.7))
    top = 0.0
    for idx, (ax, (problem, title, sizes)) in enumerate(zip(axes, PROBLEMS, strict=True)):
        # Both losses are normalized by MSE-SA, so that the CSA bars show how CSA compares to SA.
        per_loss = {loss: [ratios(rows, problem, size, loss, losses[0]) for size in sizes] for loss in losses}
        for loss in losses:
            per_size = [ratios(rows, problem, size, loss) for size in sizes]  # MAE vs MSE of the same loss
            print(f"\n{title} ({loss}): MAE / MSE per size, mean (std), paired t-test on the raw regrets")
            for size, values in zip(sizes, per_size, strict=True):
                p_value = ttest_rel(values["mae"], values["mse"]).pvalue  # ratio to the same reference: same p as raw
                print(f"  {size_label(problem, size):>6s} n={len(values['mae'])} {values['mae'].mean():.3f} ({values['mae'].std():.3f}) p={p_value:.3g}")
        colors = {base: color for base, _, color in BASE_LOSSES}
        for offset, (loss, base) in zip(offsets, slots, strict=True):
            centers = np.arange(len(sizes)) + offset
            means = [values[base].mean() for values in per_loss[loss]]
            stds = [values[base].std() for values in per_loss[loss]]
            hatch = "//////" if len(losses) > 1 and loss == "CSA" else None
            ax.bar(centers, means, width=width * 0.9, color=colors[base], linewidth=0, hatch=hatch, edgecolor="white", zorder=2)
            ax.errorbar(centers, means, yerr=stds, fmt="none", ecolor="k", elinewidth=1 if len(losses) == 1 else 0.7, capsize=0, zorder=3)
            top = max(top, max(m + s for m, s in zip(means, stds, strict=True)))
        ax.set_xticks(range(len(sizes)), [size_label(problem, size) for size in sizes])
        ax.set_xlim(-0.5, len(sizes) - 0.5)
        ax.set_title(title, pad=2, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("normalized absolute regret")
            ax.set_yticks([0.0, 0.5, 1.0])
        else:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
    for ax in axes:
        ax.set_ylim(0.0, top * 1.06)

    swatch = {"linewidth": 0, "edgecolor": "white"}
    handles = [_Prefix(), *(plt.Rectangle((0, 0), 1, 1, facecolor=color, **swatch) for _, _, color in BASE_LOSSES)]
    if len(losses) == 1:
        labels = [f"$\\ell_\\text{{{args.loss}}}$ with base loss: ", *(label for _, label, _ in BASE_LOSSES)]
    else:
        labels = ["base loss: ", *(label for _, label, _ in BASE_LOSSES), "   ", "$\\ell_\\text{SA}$", "$\\ell_\\text{CSA}$"]
        handles += [
            _Prefix(),
            plt.Rectangle((0, 0), 1, 1, facecolor="#999999", **swatch),
            plt.Rectangle((0, 0), 1, 1, facecolor="#999999", hatch="//////", **swatch),
        ]
    fig.legend(
        handles,
        labels,
        handler_map={_Prefix: _PrefixHandler()},
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(labels),
        frameon=False,
        columnspacing=0.6,
        handletextpad=0.2,
        labelspacing=0.2,
        borderaxespad=0.2,
        handlelength=0.9,
        handleheight=0.7,
    )
    fig.tight_layout(rect=[-0.025, 0.05, 1.02, 1.06])
    save(fig, f"base_loss_ablation_{args.loss}.png", dpi=300)


if __name__ == "__main__":
    main()
