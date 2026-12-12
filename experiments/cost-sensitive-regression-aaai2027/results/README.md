# Results

The results behind the figures of *Scalable Decision-Focused Learning through Cost-Sensitive Regression* (AAAI 2027), one CSV
file per experiment, with one row per run: a problem (and size), a method and a seed. The plot scripts in `plots/`
and `significance.py` read these files.

| File | Paper | Experiment config |
|---|---|---|
| `main_scale.csv` | Fig. 4; per-seed figure, results table and runtime table (appendix) | `configs/experiments/main_scale.yml` |
| `component_ablation.csv` | Fig. 2 and its MAE counterpart (appendix) | `configs/experiments/component_ablation.yml` |
| `base_loss_ablation.csv` | Fig. 3 | `configs/experiments/base_loss_ablation.yml` |
| `sensitivity.csv` | A^sens (appendix) | `configs/experiments/sensitivity.yml` |
| `cost_per_instance_ablation.csv` | cost per instance (appendix, read together with the iterative file) | `configs/experiments/cost_per_instance_ablation.yml` |
| `cost_per_instance_iterative.csv` | iterative and ensemble cost per instance (appendix) | `configs/experiments/cost_per_instance_iterative.yml` |

The ablation files have only the common columns below, for seeds 0 to 24. Of several finished runs of the same
method and seed, the latest is kept.

## Common columns

| Column | Meaning |
|---|---|
| `problem` | `knapsack`, `tsp`, `cvrp` or `shortest_path`, as in `configs/problems/` |
| `size` | Number of items (knapsack), nodes (TSP, CVRP), or the grid width (shortest path) |
| `method` | The method as named in `run.py` (see `REPRODUCE.md`), e.g. `tailored-SA`, `mse-CSA`, `spo_plus_trainval` |
| `label` | The method's name in the paper, e.g. `SALT`, `C-SALT`, `MSE`, `SPO+ (cache 5%)` |
| `seed` | The seed of the run |
| `test_regret` | Mean absolute regret on the test instances |

## `main_scale.csv`

Seeds 0 to 2. Times are wall-clock seconds.

| Column | Meaning |
|---|---|
| `train_time_s` | Training time of the run as logged (`train_time`): everything before testing, including any pretraining and, for SALT and C-SALT, the solves for T and C |
| `selection_overhead_s` | Time added for T at the larger sizes (see below), else 0 |
| `runtime_s` | `train_time_s + selection_overhead_s`: the runtime plotted in Fig. 4 |
| `in_figure` | Whether the method is drawn in the panel of Fig. 4: its mean regret is at most 1.25 times that of MSE. The others are drawn in a strip at the top of the panel, off the scale, with their regret as its tick (except in CVRP20, which shows every method on the scale) |

T (choosing between MSE and MAE as the base loss) runs only at the smallest size of each problem, where SALT and
C-SALT are `tailored-SA` and `tailored-CSA`. It chose MSE for knapsack and MAE for TSP and CVRP on every seed, so at
the larger sizes SALT and C-SALT are run with that base loss (`mse-SA`, `mse-CSA`, `mae-SA`, `mae-CSA`). The time T
took at the smallest size on the same seed (`prerunner_time_s + init_time_s` of `tailored-SA` there) is added to
their runtime as `selection_overhead_s`. At the larger sizes C-SALT starts from the trained SALT model, whose
training time is part of its `train_time_s`.

C-SALT is missing for TSP500, TSP1000 and CVRP40, and CaVE and LAVA for some problems, as in the paper.

The remaining columns break down the training time of SALT and C-SALT (appendix table); they are empty for the
other methods and where a part does not apply. `train_time_s = prerunner_time_s + init_time_s + fit_time_s`.

| Column | Meaning |
|---|---|
| `prerunner_time_s` | Everything before the decision maker is built: T (training both candidates and the validation solves, plus the remaining solves for C), or training the SALT model that C-SALT starts from |
| `init_time_s` | Building the decision maker, including the cost per instance at the larger sizes |
| `fit_time_s` | The training loop |
| `t_train_mse_s`, `t_train_mae_s` | T: training the MSE and the MAE candidate |
| `t_val_solves_s` | T: solving the validation instances to compare the two candidates |
| `t_c_solves_s` | C-SALT at the smallest size: solving the remaining training instances for the cost per instance |
| `t_init_model_s` | C-SALT at the larger sizes: training the SALT model it starts from |
| `t_c_build_s` | Building the cost per instance in the decision maker (part of `init_time_s`) |
| `t_c_solves_init_s` | The solves within `t_c_build_s` |
