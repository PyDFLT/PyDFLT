"""Fig. 5: validation curves per epoch for portfolio, WSMC and PTSP, plus the legend.

Writes portfolio.png, wsmc.png, ptsp.png and legend.png to plots/output/. Mean over the seeds of the
normalized validation regret, with a band of one standard deviation. The normalizer is computed here from the raw
validation regret, as in the original script (it equals the `normalizer` column of the results file).
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from style import DPI, FIGURES, RESULTS, approach_to_legend_label, label_to_color, plt, use_style

use_style()
val = pd.read_csv(RESULTS / "validation_abs_regret.csv")

# problem: (methods drawn, size, margins, ylim, yticks, xticks, file, PTSP quirk)
PANELS = {
    "portfolio": (
        ["pfl", "point", "2_point", "8_point", "16_point", "qp"],
        (2.16, 1.8),
        0.195,
        (0.5, 1.7),
        [0.5, 1, 1.5],
        [0, 50, 100, 150, 200, 250],
        "portfolio.png",
    ),
    "WSMC": (["pfl", "point", "2_point", "qp"], (1.97, 1.8), 0.09, (0, 3.2), [0, 1, 2, 3], [0, 50, 100, 150, 200, 250], "wsmc.png"),
    "PTSP": (["pfl", "point", "2_point", "8_point", "qp"], (1.97, 1.8), 0.09, (0, 4.5), [0, 1, 2, 3, 4], [0, 5, 10, 15, 20, 25], "ptsp.png"),
}

for problem, (methods, size, left, ylim, yticks, xticks, fname) in PANELS.items():
    df = val[val.problem == problem]
    # data[method]: seeds x epochs
    data = {m: df[df.approach == m].pivot_table(index="seed", columns="epoch", values="validation_abs_regret").to_numpy() for m in methods}
    n_seeds = next(iter(data.values())).shape[0]
    # The original script started the PTSP sum at 1 (np.ones) and the others at 0; kept to match the figure
    scaling = np.ones((n_seeds, 1)) if problem == "PTSP" else np.zeros((n_seeds, 1))
    for values in data.values():
        scaling += values.min(axis=1)[:, np.newaxis]
    scaling /= len(methods)

    fig, ax = plt.subplots(figsize=size)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(bottom=0.12, left=left, right=0.99, top=0.99, hspace=0)
    for method in methods:
        values = data[method] / scaling
        mean_values = np.mean(values, axis=0)
        std_values = np.std(values, axis=0)
        x = np.arange(values.shape[1])
        sns.lineplot(x=x, y=mean_values, label=method, color=label_to_color[method])
        plt.fill_between(x, mean_values - std_values, mean_values + std_values, alpha=0.2, color=label_to_color[method])
    ax.legend().remove()
    if problem == "portfolio":
        plt.ylabel("normalized absolute regret", labelpad=1)
    plt.ylim(*ylim)
    plt.xticks(xticks)
    plt.yticks(yticks)
    fig.savefig(FIGURES / fname, format="png", dpi=DPI)
    plt.close(fig)
    print("wrote", FIGURES / fname)

# Legend of Fig. 5: all policies of Fig. 4 except pi_PFL^S16
fig_legend = plt.figure(figsize=(0.7, 1.8))
ax_legend = fig_legend.add_subplot(111)
legend_elements = [Patch(facecolor=label_to_color[a], label=approach_to_legend_label[a]) for a in ["pfl", "point", "2_point", "8_point", "16_point", "qp"]]
ax_legend.legend(handles=legend_elements, title="", loc="center", frameon=False, handletextpad=0.5, labelspacing=0.7)
ax_legend.axis("off")
fig_legend.savefig(FIGURES / "legend.png", format="png", dpi=DPI)
print("wrote", FIGURES / "legend.png")
