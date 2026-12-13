# Results

The data behind the figures and tables of *Sufficient Decision Proxies for Decision-Focused Learning* (IJCAI 2026),
exactly as published. Figs. 1 to 3 and Table 1 hold no data: they are diagrams and a summary of the policies.

| File | Paper | Contents |
|---|---|---|
| `test_abs_regret.csv` | Fig. 4 and Table A1 | Test regret, one row per run |
| `table_A1_test_abs_regret.csv` | Table A1 | Mean and standard deviation of the test regret over the 10 seeds |
| `validation_abs_regret.csv` | Fig. 5 | Validation regret, one row per run and epoch |
| `fig5_validation_curves.csv` | Fig. 5 | The curves as drawn: mean and standard deviation of the normalized validation regret per epoch |
| `runtime.csv` | Table A2 | Train and test time, one row per run |
| `table_A2_runtime.csv` | Table A2 | The table as printed, in seconds and in h:mm:ss |

## Regenerating the figures and tables

The scripts in `../plots/` read only these files and write to `../plots/output/`:

| Script | Writes | Paper |
|---|---|---|
| `fig4_test_regret.py` | `test.png` | Fig. 4 |
| `fig5_validation_curves.py` | `portfolio.png`, `wsmc.png`, `ptsp.png`, `legend.png` | Fig. 5 (a–c) and its legend |
| `tables.py` | `table_A1.tex`, `table_A2.tex` | Table A1 and Table A2 (the rows of the table body) |

Run them from the repository root, e.g. `python experiments/sufficient-decision-proxies-ijcai2026/plots/tables.py`, with
the versions in `plots/requirements.txt`. With those versions and the font Times installed, the five images are pixel-identical to the published ones and the table rows are identical to the paper's
LaTeX.

## Common columns

| Column | Meaning |
|---|---|
| `problem` | `portfolio`, `WSMC` (weighted set multi-cover) or `PTSP` (probabilistic traveling salesperson) |
| `approach` | The policy's name in the code |
| `label` | The policy in the paper: `pfl` = π_PFL^D, `residual_SAA` = π_PFL^S16, `point` = π^D, `n_point` = π^Sn, `qp` = π^Q |
| `seed` | Seed 5 to 14 |

Portfolio regret is a fraction in the per-run files and a percentage in Table A1, as in the paper. Portfolio and WSMC
train for 250 epochs, PTSP for 25; the test result is that of the last epoch (`epoch`).

## Fig. 4

A bar is the mean over the seeds of `normalized_by_pi_D`: the run's test regret divided by that of π^D for the same
problem and seed. Each dash is one run.

Not in the paper but in the data: for WSMC π^S2, seed 14, Figs. 4 and 5 show a different run than Table A1. Both runs
are in `test_abs_regret.csv`; `in_figure` and `in_table` say which is used where. The run in the figures has a test
regret of 261.5, the one in the table 224.9. With the run of the figures, Table A1 would read 191.7 (62.1) instead of
188.0 (58.5); with the run of the table, the WSMC π^S2 bar of Fig. 4 would be 0.67 instead of 0.68.

## Fig. 5

`normalized` is the validation regret divided by `normalizer`, which is fixed per problem and seed: the mean, over the
policies drawn in the panel, of each policy's lowest validation regret. For PTSP the normalizer in the published figure
is (1 + sum of these minima) / 5; the files follow the figure. The band is one standard deviation.
`validation_abs_regret.csv` holds the runs drawn in the figure (for WSMC π^S2 seed 14, the run with `in_figure`).

## Table A2

Times are wall-clock seconds. Train time is the time to the end of training; test time is the time of the test
(inference). These were separate timing runs: two seeds per policy for portfolio and PTSP (one for π^S32), ten for
WSMC. Not in the paper but in the data:

- For WSMC the table leaves out the slowest run of each policy, so its means are over 9 runs (`used_in_table`).
- WSMC π^S8 has one unfinished run, which stopped after 134 of its 250 epochs; the printed train time is twice its time
  at epoch 125 (`runtime_at_epoch_125_s`), rounded to the second. All other times are cut to whole seconds.
- π_PFL^D and π_PFL^S16 are the same trained model, so the paper prints one train time for both. For WSMC that is the
  time of π_PFL^S16 (41:10); `table_A2_runtime.csv` also gives the time of π_PFL^D itself (1:23:37).
