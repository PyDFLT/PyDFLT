"""
All results of the main scale experiment (appendix table): per problem size and method, the test absolute regret
relative to MSE (the mean over the seeds of the ratio to MSE on the same seed) and the runtime in seconds (the mean
over the seeds, as plotted in Fig. 4), with the data split sizes. Reads results/main_scale.csv (see
results/README.md) and prints the LaTeX table.

Bold marks the Pareto-optimal methods of a problem size: no other method has a lower-or-equal regret (as printed) and
a runtime that is lower or at most 120 s higher. A * marks a method without results for that size.

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/main_scale_results_table.py
"""

import argparse
from pathlib import Path

import numpy as np
from main_scale import RESULTS, ROWS, TITLES, load

# label in the results file -> name in the table, in the order of the table
METHODS = {
    "C-SALT": r"$\ell_\text{C-SALT}$",
    "SALT": r"$\ell_\text{SALT}$",
    "LAVA": r"$\ell_\text{LAVA}$",
    "CaVE": r"$\ell_\text{CaVE}$",
    "MAP (cache 5%)": r"$\ell_\text{MAP}^{(\text{cache }5\%)}$",
    "MAP (cache 0%)": r"$\ell_\text{MAP}^{(\text{cache }0\%)}$",
    "SPO+ (cache 5%)": r"$\ell_\text{SPO+}^{(\text{cache }5\%)}$",
    "SPO+ (cache 0%)": r"$\ell_\text{SPO+}^{(\text{cache }0\%)}$",
    "SPO+ (relax)": r"$\ell_\text{SPO+}^{(\text{relax})}$",
    "SPO+ (lr 0.1)": r"$\ell_\text{SPO+}^{\text{lr}=0.1}$",
    "SPO+": r"$\ell_\text{SPO+}$",
    "MSE": r"$\ell_\text{MSE}$",
}
# number of train, validation and test instances per problem size
SPLITS = {
    ("cvrp", 20): (900, 100, 500),
    ("cvrp", 30): (900, 100, 500),
    ("cvrp", 40): (450, 50, 250),
    ("tsp", 100): (900, 100, 500),
    ("tsp", 250): (900, 100, 500),
    ("tsp", 500): (450, 50, 250),
    ("tsp", 1000): (200, 50, 100),
    ("knapsack", 100): (900, 100, 500),
    ("knapsack", 250): (900, 100, 500),
    ("knapsack", 500): (900, 100, 500),
    ("knapsack", 1000): (900, 100, 500),
}
TIME_TOLERANCE = 120.0  # runtimes within this many seconds count as equal for Pareto optimality


def summarize(rows_by_label: dict[str, list[dict]]) -> dict[str, tuple[float, float]]:
    """label -> (regret normalized by MSE, rounded as printed; mean runtime)."""
    mse = {row["seed"]: float(row["test_regret"]) for row in rows_by_label["MSE"]}
    out = {}
    for label, rows in rows_by_label.items():
        ratios = [float(row["test_regret"]) / mse[row["seed"]] for row in rows if row["seed"] in mse]
        out[label] = (round(float(np.mean(ratios)), 2), float(np.mean([float(row["runtime_s"]) for row in rows])))
    return out


def pareto(summary: dict[str, tuple[float, float]]) -> set[str]:
    """The labels no other method dominates (lower-or-equal regret, runtime at most TIME_TOLERANCE higher)."""
    optimal = set()
    for label, (regret, runtime) in summary.items():
        dominated = any(
            other != label and other_regret <= regret and other_runtime <= runtime + TIME_TOLERANCE and (other_regret < regret or other_runtime < runtime)
            for other, (other_regret, other_runtime) in summary.items()
        )
        if not dominated:
            optimal.add(label)
    return optimal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, help="The results file (default: results/main_scale.csv).")
    args = parser.parse_args()
    results = load(args.results)
    panels = [(problem, size) for problem, sizes in ROWS for size in sizes]
    summaries = {panel: summarize(results[panel]) for panel in panels}
    optimal = {panel: pareto(summaries[panel]) for panel in panels}

    header = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TITLES[problem]}{size}}}" for problem, size in panels) + r" \\"
    lines = [
        r"\begin{tabular}{l" + "c" * 2 * len(panels) + "}",
        r"\toprule",
        header,
        " & " + " & ".join("regret & time" for _ in panels) + r" \\",
        r"\midrule",
    ]
    for label, name in METHODS.items():
        cells = [name]
        for panel in panels:
            if label not in summaries[panel]:
                cells.append(r"\multicolumn{2}{c}{*}")
                continue
            regret, runtime = summaries[panel][label]
            values = [f"{regret:.2f}", f"{runtime:.0f}"]
            if label in optimal[panel]:
                values = [rf"\textbf{{{value}}}" for value in values]
            cells.append(" & ".join(values))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\midrule", header, r"\midrule"]
    for index, split in enumerate(("train", "val", "test")):
        lines.append(split + " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SPLITS[panel][index]}}}" for panel in panels) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
