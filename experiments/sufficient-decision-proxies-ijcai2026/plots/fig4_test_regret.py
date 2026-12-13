"""Fig. 4: test regret per problem, normalized by pi^D, with one dash per run. Writes plots/output/test.png."""

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from style import DPI, FIGURES, RESULTS, all_approaches, approach_to_legend_label, label_to_color, plt, use_style

use_style(**{"legend.fontsize": 10, "xtick.labelsize": 8, "axes.labelsize": 8, "axes.titlesize": 8})

full_df = pd.read_csv(RESULTS / "test_abs_regret.csv")
full_df = full_df[full_df.in_figure]  # the runs drawn in the figure (see README)

# Normalize each run by pi^D (point) of the same problem and seed
dfs = []
for problem in full_df["problem"].unique():
    df = full_df[full_df["problem"] == problem].copy()
    norm_values = df[df["approach"] == "point"].set_index("seed")["test_abs_regret"]
    df["norm_value"] = df["test_abs_regret"] / df["seed"].map(norm_values)
    dfs.append(df)
full_df = pd.concat(dfs)
full_df["approach"] = pd.Categorical(full_df["approach"], categories=all_approaches, ordered=True)

fig, ax = plt.subplots(figsize=(3.25, 1.8))
bar_width = 0.8
group_gap = 1.0
current_x = 0
tick_positions = []
tick_labels = []

for problem in full_df["problem"].unique():
    problem_df = full_df[full_df["problem"] == problem].copy()
    agg_df = problem_df.groupby("approach", observed=True)["norm_value"].agg(["mean"]).reset_index()
    agg_df = agg_df.sort_values("approach")

    num_bars_in_group = len(agg_df)
    group_center = current_x + (num_bars_in_group / 2.0 * bar_width) - (bar_width / 2.0)
    tick_positions.append(group_center)
    tick_labels.append(problem)

    for _, row in agg_df.iterrows():
        approach = row["approach"]
        ax.bar(current_x, row["mean"], width=bar_width, color=label_to_color[approach], linewidth=0, zorder=1)
        if approach != "point":  # pi^D is 1 for every run
            individual_points = problem_df[problem_df["approach"] == approach]["norm_value"]
            ax.scatter(np.full(len(individual_points), current_x), individual_points, s=10, color="black", marker="_", linewidth=1, alpha=1, zorder=2)
        current_x += bar_width
    current_x += group_gap

ax.set_ylabel("normalized absolute regret", fontsize=10)
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, fontsize=10)
ax.tick_params(axis="x", length=0)
ax.set_ylim([0, 1.5])  # cuts off pi_PFL^D for WSMC (2.08) and PTSP (2.63), as stated in the caption
ax.set_yticks([0, 0.5, 1, 1.5])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

legend_elements = [Patch(facecolor=label_to_color[app], label=approach_to_legend_label[app]) for app in all_approaches]
ax.legend(handles=legend_elements, title="", bbox_to_anchor=(0.98, 1.1), loc="upper left", handletextpad=0.5, labelspacing=0.7, frameon=False)

fig.subplots_adjust(bottom=0.1, left=0.16, right=0.78, top=0.95, hspace=0)
fig.savefig(FIGURES / "test.png", format="png", dpi=DPI)
print("wrote", FIGURES / "test.png")
