# Reproducing *Scalable Decision-Focused Learning through Cost-Sensitive Regression* (AAAI 2027)

This directory contains the run script, configs, data generation and plot scripts for the experiments in:

> Noah Schutte, Senne Berden, Tias Guns, Krzysztof Postek, Neil Yorke-Smith.
> *Scalable Decision-Focused Learning through Cost-Sensitive Regression.* AAAI 2027.

The method itself is in the package: the SALT loss and the cost-per-instance component (C) in `src/pydflt/utils/salt.py`, the
tailored-error component (T) in `src/pydflt/utils/experiments.py`. This directory only holds what is specific to the
experiments.

## Contents

- `run.py`: entry point. Runs one experiment (`--experiment`) over its problems, methods and seeds.
- `methods.py`: names of the loss variants (see below).
- `iterative_cost.py`: the iterative and ensemble versions of the cost per instance (appendix only).
- `generate_data.py`: pre-generates the data of the main scale experiment.
- `configs/experiments/`: one config per experiment, listing its problems (and sizes), methods and seeds.
- `configs/problems/`: one config per problem. `shortest_path`, `knapsack` and `tsp` are the ablation problems (the
  size is set per experiment); `knapsack_<n>`, `tsp_<n>` and `cvrp_<n>` are the main scale problems.
- `configs/methods/`: one config per baseline (SPO+ variants, MAP, NCE, CaVE, LAVA).
- `results/`: the results behind the figures, one CSV file per experiment (see `results/README.md`).
- `significance.py`: the significance tests behind the paper's claims of (non-)significant differences.
- `plots/`: plot scripts. The result figures and tables read the CSV files in `results/`; the example figure (Fig. 1)
  needs no data.

## Experiments

| Experiment | Paper | Problems | Seeds |
|---|---|---|---|
| `main_scale` | Fig. 4; per-seed results, results table and runtime table (appendix) | knapsack 100 to 1000 items, TSP 100 to 1000 nodes, CVRP 20 to 40 nodes | 0 to 2 |
| `component_ablation` | Fig. 2 and its MAE counterpart (appendix) | shortest path 5x5, knapsack 32, TSP 20 | 0 to 24 |
| `base_loss_ablation` | Fig. 3 | shortest path 5x5, 10x10, 20x20; knapsack 32, 64, 128; TSP 20, 40, 80 | 0 to 24 |
| `cost_per_instance_ablation` | appendix, cost-per-instance component (in one figure with the iterative versions) | as the component ablation | 0 to 24 |
| `cost_per_instance_iterative` | appendix, iterative and ensemble cost-per-instance component | as the component ablation | 0 to 24 |
| `sensitivity` | appendix, sensitivity-based asymmetric component (A^sens) | as the component ablation | 0 to 24 |

## Method names

The loss variants are named `<base>[-<components>][+<iteration>]`:

- base: `mse`, `mae`, or `tailored` (T, tailored error: the base loss with the lower validation regret is chosen).
- components, in this order: `C` (our cost-per-instance component) or `L<w>` (the weights of Lawless and Zhou with mixing weight
  w, e.g. `L0.4`), then `S` (scale-invariant), then `A` (asymmetric) or `Asens` (sensitivity-based asymmetric).
  For example `CSA`, `SA` or `L0.4`.
- iteration: `iterative` or `ensemble` (appendix), e.g. `mse-C+iterative`.

So `tailored-SA` is SALT and `tailored-CSA` is C-SALT. Any other name is a file in `configs/methods/`.

In the main scale experiment, T runs at the smallest size of each problem. It chose MSE for knapsack and MAE for TSP
and CVRP on every seed, so the larger sizes run SALT with that base loss (`mse-SA` or `mae-SA`). C-SALT at those
sizes starts from the trained SALT model (`chain_cost_per_instance` in the experiment config), and the SALT training
time counts towards its runtime.

## Prerequisites

Install the dependencies from the repository root with `uv sync --all-extras --all-groups` (see the top-level
`README.md`). The solvers use Gurobi; the larger problems need a full (e.g. academic) license.

The runs log locally (to `results/cost-sensitive-regression-aaai2027/`), so no W&B account is needed. Pass `--wandb` to
also log to [Weights & Biases](https://wandb.ai/) under your own login (`wandb login`), with one project per experiment
and problem (`csr-aaai2027-<experiment>-<problem>`) and the method as the run name. The plot scripts read the CSV
files in `results/` (columns in `results/README.md`), not the runs.

## Running

All commands are run from the repository root.

```bash
# Ablations
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment component_ablation
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment base_loss_ablation
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment cost_per_instance_ablation
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment cost_per_instance_iterative
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment sensitivity

# Main scale: generate the data first (optimal solutions with a 300 s time limit per instance), then run
python experiments/cost-sensitive-regression-aaai2027/generate_data.py --seeds 0 1 2
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment main_scale
```

Use `--problems`, `--sizes`, `--methods` and `--seeds` to run a part, and `--dry-run` to list the runs, e.g.:

```bash
python experiments/cost-sensitive-regression-aaai2027/run.py --experiment main_scale --problems tsp_100 --methods tailored-SA --seeds 0
```

The main scale runs have a timeout of one hour each (`timeout_seconds` in the problem configs), and they run one after
the other, as in the paper. The timeout is soft: it is checked between batches, so a run that passes the hour still
finishes the solves of its current batch (in the paper, SPO+ on TSP1000 took up to 4569 s). Each solve during training
and testing has a time limit of 60, 120 or 180 s for the small, medium and large TSP and CVRP problems (`time_limit` in
the problem configs).

## Results and plots

The results of the paper are in `results/`, one CSV file per experiment (see `results/README.md`). The plot and table
scripts read these files:


```bash
python experiments/cost-sensitive-regression-aaai2027/plots/salt_three_panel.py                    # Fig. 1
python experiments/cost-sensitive-regression-aaai2027/plots/component_ablation.py --base-loss mse    # Fig. 2
python experiments/cost-sensitive-regression-aaai2027/plots/base_loss_ablation.py --loss diff        # Fig. 3
python experiments/cost-sensitive-regression-aaai2027/plots/main_scale.py                            # Fig. 4
python experiments/cost-sensitive-regression-aaai2027/plots/main_scale.py --per-seed                 # appendix
python experiments/cost-sensitive-regression-aaai2027/plots/component_ablation.py --base-loss mae    # appendix
python experiments/cost-sensitive-regression-aaai2027/plots/appendix_bars.py sensitivity             # appendix, A^sens
python experiments/cost-sensitive-regression-aaai2027/plots/appendix_bars.py iterative               # appendix, cost-per-instance
python experiments/cost-sensitive-regression-aaai2027/plots/main_scale_results_table.py              # appendix table
python experiments/cost-sensitive-regression-aaai2027/plots/salt_runtime_table.py                    # appendix table
```

The figures are saved in `plots/output/`; the table scripts print LaTeX.

## Significance tests

The paper's claims of significant and non-significant differences (in the text, the figure captions and the markings
of the ablation results table in the appendix) come from `significance.py`. It reads the CSV files in `results/` and
applies a two-sided Wilcoxon signed-rank test (alpha 0.05) to the per-seed test regrets of two methods, paired by seed:
on the same seed, both methods use the same data, split and initialization. The ablations have 25 seeds; the main scale
experiment has 3, too few for this test (the smallest two-sided p-value with 3 pairs is 0.25), so it is not tested.

```bash
python experiments/cost-sensitive-regression-aaai2027/significance.py                          # all comparisons
python experiments/cost-sensitive-regression-aaai2027/significance.py --group components --significant-only
```

The comparisons are grouped (`--group`): adding one component (Fig. 2 and its MAE counterpart), every variant against
its base loss and against SPO+, MAE against MSE (Fig. 3), the cost per instance against the weights of Lawless and Zhou
and the iterative versions, and A^sens against A. The paper uses the uncorrected p-values; the p-values with a Holm
correction within each group are printed as well. Pass `--csv <file>` to also write the full table.

## Differences from the paper

The ablations in the paper were run with this code. The main scale runs of the paper were made with earlier experiment
scripts of the same method, so `run.py --experiment main_scale` gives the same setup but not
the same runs. Results of a rerun can differ slightly from the paper: Gurobi does not always return the same optimal
decision when there are several, and runtimes depend on the hardware. The conclusions should not change, since every
result is averaged over several seeds.

## Citing this code

The code snapshot of the paper is the tag
[`cost-sensitive-regression-aaai2027`](https://github.com/PyDFLT/PyDFLT/tree/cost-sensitive-regression-aaai2027). If
you use this code, please cite the software (and the paper if applicable); see the "How to cite" section of the
top-level `README.md`.
