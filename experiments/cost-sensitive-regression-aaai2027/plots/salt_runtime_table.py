"""
Runtime per part of SALT and C-SALT in the main scale experiment (appendix table): the mean over the seeds, in
seconds, per problem size. Reads results/main_scale.csv (see results/README.md) and prints the LaTeX table.

Columns (one row per problem size):
    T selection      choosing the base loss (training the MSE and the MAE candidate, and the validation solves). It
                     runs only at the smallest size; at the larger sizes its time there (on the same seed) is added,
                     for SALT and C-SALT alike. Taken from SALT (prerunner + init time at the smallest size).
    C computation    computing the cost per instance (C-SALT): training the baseline model and solving the training
                     instances with its predictions. At the smallest size the baseline model is the candidate T chose,
                     so only the (remaining) solves count; at the larger sizes it is the SALT model, trained first.
    Train            the training loop of the final model
    Total            the runtime plotted in Fig. 4

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/salt_runtime_table.py
"""

import argparse
from pathlib import Path

import numpy as np
from main_scale import RESULTS, ROWS, TITLES, load


def mean(rows: list[dict], *keys: str) -> float:
    """Mean over the seeds of the sum of the given columns (empty counts as 0)."""
    return float(np.mean([sum(float(row[key]) if row[key] != "" else 0.0 for key in keys) for row in rows]))


def t_selection(salt_rows: list[dict], smallest: bool) -> float:
    """The time of T, as added to SALT and C-SALT at the larger sizes: prerunner + init time of SALT at the smallest size."""
    return mean(salt_rows, "prerunner_time_s", "init_time_s") if smallest else mean(salt_rows, "selection_overhead_s")


def c_computation(c_salt_rows: list[dict], smallest: bool) -> float:
    """The time to compute C: the remaining solves at the smallest size; the SALT model and the solves at larger sizes."""
    return mean(c_salt_rows, "t_c_solves_s") if smallest else mean(c_salt_rows, "t_init_model_s", "t_c_build_s")


def fmt(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value:,.0f}".replace(",", "\\,") if value >= 100 else f"{value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, help="The results file (default: results/main_scale.csv).")
    args = parser.parse_args()
    results = load(args.results)

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{SALT} & \multicolumn{3}{c}{C-SALT} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-7}",
        r"Problem & T sel.\ & Train & Total & C comp.\ & Train & Total \\",
        r"\midrule",
    ]
    for block, (problem, sizes) in enumerate(ROWS):
        if block:
            lines.append(r"\midrule")
        for size in sizes:
            smallest = size == min(sizes)
            salt, c_salt = results[(problem, size)]["SALT"], results[(problem, size)].get("C-SALT")
            cells = [f"{TITLES[problem]}{size}", fmt(t_selection(salt, smallest)), fmt(mean(salt, "fit_time_s")), fmt(mean(salt, "runtime_s"))]
            if c_salt:
                cells += [fmt(c_computation(c_salt, smallest)), fmt(mean(c_salt, "fit_time_s")), fmt(mean(c_salt, "runtime_s"))]
            else:
                cells += ["--", "--", "--"]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
