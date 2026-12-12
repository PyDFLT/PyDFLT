"""
Significance of the paired differences in the paper, from the result CSVs in results/.

Every comparison is paired by seed: both methods ran on the same seed, so on the same generated data, split and
initialization. Per comparison, a two-sided Wilcoxon signed-rank test is applied to the per-seed test regrets (25
seeds in the ablations). Within each group of comparisons, the p-values are also Holm-corrected for multiple testing.

The main scale experiment has 3 seeds, too few for this test: with 3 pairs, the smallest two-sided p-value it can give
is 0.25. It is therefore not tested.

Groups (paper element in brackets):
    components     adding one component (C, S or A) to a variant, per base loss (Fig. 2 and its MAE counterpart)
    vs_base        every variant against its plain base loss (Table of the ablation results)
    vs_spo         every variant against SPO+ (Table of the ablation results)
    base_loss      MAE against MSE for the same components (Table of the ablation results, Fig. 3)
    cost           our cost per instance against the weights of Lawless and Zhou and the iterative versions (appendix)
    sensitivity    A^sens against A (appendix)

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/significance.py [--alpha 0.05] [--group components ...]
        [--significant-only] [--csv results/significance.csv]
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
ABLATION_PROBLEMS = [("shortest_path", 5), ("knapsack", 32), ("tsp", 20)]
NAMES = {"shortest_path": "SP", "knapsack": "KS", "tsp": "TSP"}
COMPONENTS = "CSA"


def problem_name(problem: str, size: int) -> str:
    return f"{NAMES[problem]}{size}x{size}" if problem == "shortest_path" else f"{NAMES[problem]}{size}"


def variant(base: str, components: str) -> str:
    """Method name of a loss variant, e.g. ('mse', 'SA') -> 'mse-SA' and ('mse', '') -> 'mse'."""
    return f"{base}-{components}" if components else base


def per_seed(experiment: str) -> dict[tuple[str, int], pd.DataFrame]:
    """Test regret per (problem, size), as a table with a row per seed and a column per method."""
    df = pd.read_csv(RESULTS_DIR / f"{experiment}.csv")
    return {
        (problem, int(size)): group.pivot_table(index="seed", columns="method", values="test_regret")
        for (problem, size), group in df.groupby(["problem", "size"])
    }


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    valid = ~np.isnan(p_values)
    p = p_values[valid]
    order = np.argsort(p)
    m = len(p)
    running = 0.0
    out = np.empty(m)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(running, 1.0)
    adjusted[valid] = out
    return adjusted


def compare(table: pd.DataFrame, group: str, problem: str, a: str, b: str, what: str) -> dict | None:
    """One paired comparison of method a against method b on the seeds both have."""
    if a not in table or b not in table:
        return None
    pairs = table[[a, b]].dropna()
    diff = pairs[a] - pairs[b]
    p_value = float("nan") if np.allclose(diff, 0) else wilcoxon(pairs[a], pairs[b]).pvalue
    return {
        "group": group,
        "problem": problem,
        "comparison": what,
        "a": a,
        "b": b,
        "n": len(pairs),
        "mean_a": pairs[a].mean(),
        "mean_b": pairs[b].mean(),
        "ratio": pairs[a].mean() / pairs[b].mean(),
        "a_better_seeds": int((diff < 0).sum()),
        "p": p_value,
    }


def comparisons() -> list[dict]:
    rows = []
    component = per_seed("component_ablation")
    for (problem, size), base in product(ABLATION_PROBLEMS, ["mse", "mae"]):
        table, name = component[(problem, size)], problem_name(problem, size)
        subsets = ["".join(c for c in COMPONENTS if c in s) for s in ["", "C", "S", "A", "CS", "CA", "SA", "CSA"]]
        for subset in subsets:
            for added in COMPONENTS:
                if added in subset:
                    continue
                new = "".join(c for c in COMPONENTS if c in subset + added)
                rows.append(compare(table, "components", name, variant(base, new), variant(base, subset), f"{base.upper()}: {subset or 'base'} + {added}"))
            if subset:
                rows.append(compare(table, "vs_base", name, variant(base, subset), base, f"{base.upper()}: {subset} vs base"))
            rows.append(compare(table, "vs_spo", name, variant(base, subset), "spo_plus", f"{variant(base, subset)} vs SPO+"))
    for problem, size in ABLATION_PROBLEMS:
        for subset in ["", "C", "S", "A", "CS", "CA", "SA", "CSA"]:
            rows.append(
                compare(
                    component[(problem, size)],
                    "base_loss",
                    problem_name(problem, size),
                    variant("mae", subset),
                    variant("mse", subset),
                    f"MAE vs MSE: {subset or 'base'}",
                )
            )
    for (problem, size), table in per_seed("base_loss_ablation").items():
        if (problem, size) in ABLATION_PROBLEMS:
            continue  # already in the component ablation
        for subset in ["SA", "CSA"]:
            rows.append(compare(table, "base_loss", problem_name(problem, size), variant("mae", subset), variant("mse", subset), f"MAE vs MSE: {subset}"))
    cost = per_seed("cost_per_instance_ablation")
    iterative = per_seed("cost_per_instance_iterative")
    for problem, size in ABLATION_PROBLEMS:
        table = cost[(problem, size)].join(iterative[(problem, size)], how="outer")
        for method in sorted(table.columns):
            if method != "mse-C":
                rows.append(compare(table, "cost", problem_name(problem, size), "mse-C", method, f"C vs {method}"))
    sensitivity = per_seed("sensitivity")
    for (problem, size), base in product(ABLATION_PROBLEMS, ["mse", "mae"]):
        table, name = sensitivity[(problem, size)], problem_name(problem, size)
        rows.append(compare(table, "sensitivity", name, f"{base}-CSAsens", f"{base}-CSA", f"{base.upper()}: CSA^sens vs CSA"))
        rows.append(compare(table, "sensitivity", name, f"{base}-Asens", f"{base}-CSA", f"{base.upper()}: A^sens vs CSA"))
        rows.append(compare(table, "sensitivity", name, f"{base}-CSAsens", "spo_plus", f"{base.upper()}: CSA^sens vs SPO+"))
        rows.append(compare(table, "sensitivity", name, f"{base}-Asens", "spo_plus", f"{base.upper()}: A^sens vs SPO+"))
    return [row for row in rows if row is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--group", nargs="+", default=None, help="Only these groups.")
    parser.add_argument("--significant-only", action="store_true", help="Print only significant differences.")
    parser.add_argument("--csv", type=Path, default=None, help="Also write the full table to this CSV file.")
    args = parser.parse_args()

    df = pd.DataFrame(comparisons())
    if args.group:
        df = df[df["group"].isin(args.group)]
    df["p_holm"] = df.groupby("group")["p"].transform(lambda p: holm(p.to_numpy()))

    def verdict(row: pd.Series) -> str:
        if np.isnan(row["p"]) or row["p"] >= args.alpha:
            return "n.s."
        better = "a better" if row["mean_a"] < row["mean_b"] else "b better"
        return better + ("" if row["p_holm"] < args.alpha else " (not after Holm)")

    df["verdict"] = df.apply(verdict, axis=1)
    if args.csv:
        df.to_csv(args.csv, index=False)
    shown = df[df["verdict"] != "n.s."] if args.significant_only else df
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", None)
    for group, rows in shown.groupby("group", sort=False):
        print(f"\n== {group} (alpha {args.alpha}, Holm within the group; ratio = mean a / mean b, lower regret is better)")
        print(
            rows[["problem", "comparison", "n", "ratio", "a_better_seeds", "p", "p_holm", "verdict"]].to_string(index=False, float_format=lambda x: f"{x:.3g}")
        )
    print("\nMain scale experiment: 3 seeds, not tested (smallest possible two-sided p-value with 3 pairs is 0.25).")


if __name__ == "__main__":
    main()
