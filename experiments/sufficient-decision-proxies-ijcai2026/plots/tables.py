"""Tables A1 and A2 as printed in the paper. Writes plots/output/table_A1.tex and plots/output/table_A2.tex (table bodies)."""

import pandas as pd
from style import FIGURES, RESULTS

ROWS = {
    "pfl": r"$\pi_\text{PFL}^\text{D}$",
    "residual_SAA": r"$\pi_{\text{PFL}}^{\text{S}_{16}}$",
    "point": r"$\pi^{\text{D}}$",
    "2_point": r"$\pi^{\text{S}_2}$",
    "8_point": r"$\pi^{\text{S}_8}$",
    "16_point": r"$\pi^{\text{S}_{16}}$",
    "32_point": r"$\pi^{\text{S}_{32}}$",
    "qp": r"$\pi^\text{Q}$",
}
PROBLEMS = ["portfolio", "WSMC", "PTSP"]

# ------------------------------------------------------------------ Table A1: test regret mean (std)
test = pd.read_csv(RESULTS / "test_abs_regret.csv")
test = test[test.in_table]  # the runs of Table A1 (see README)
test.loc[test.problem == "portfolio", "test_abs_regret"] *= 100  # percent
stats = test.groupby(["approach", "problem"])["test_abs_regret"].agg(["mean", "std"])
best = stats["mean"].groupby("problem").idxmin()

lines = []
for a in ["pfl", "residual_SAA", "point", "2_point", "8_point", "16_point", "qp"]:
    cells = []
    for p in PROBLEMS:
        if (a, p) not in stats.index:
            cells.append("-")
            continue
        d = 2 if p == "portfolio" else 1
        cell = f"{stats.loc[(a, p), 'mean']:.{d}f} ({stats.loc[(a, p), 'std']:.{d}f})"
        cells.append(rf"\textbf{{{cell}}}" if best[p] == (a, p) else cell)
    lines.append(f"{ROWS[a]} & " + " & ".join(cells) + r" \\")
(FIGURES / "table_A1.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))


# ------------------------------------------------------------------ Table A2: runtime
def hms(s, rounded=False):
    """h:mm:ss, cut to whole seconds as in the original table script (the hand-filled cell was rounded)."""
    s = round(s) if rounded else int(s)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else (f"{m}:{sec:02d}" if m else f"{sec}")


rt = pd.read_csv(RESULTS / "runtime.csv")
used = rt[rt.used_in_table]  # for WSMC the slowest run per policy is left out
means = used.groupby(["approach", "problem"])[["train_runtime_s", "test_runtime_s"]].mean()
# WSMC pi^S8 did not finish: train time = 2 x the time at epoch 125 of its single run, no test time
w8 = rt[(rt.problem == "WSMC") & (rt.approach == "8_point")]["runtime_at_epoch_125_s"].item()
means.loc[("8_point", "WSMC"), "train_runtime_s"] = 2 * w8

ditto = r'\texttt{"} \hspace{1.7mm}'
lines = []
for a in ["pfl", "residual_SAA", "point", "2_point", "8_point", "16_point", "32_point", "qp"]:
    cells = []
    for p in PROBLEMS:
        if (a, p) not in means.index or (a, p) == ("16_point", "PTSP"):  # PTSP pi^S16 not in the paper
            cells += ["-", "-"]
            continue
        train, test_t = means.loc[(a, p)]
        if a == "pfl" and p == "WSMC":
            # pi_PFL^D and pi_PFL^S16 are the same trained model; for WSMC the paper prints the time of pi_PFL^S16
            train = means.loc[("residual_SAA", p), "train_runtime_s"]
        cells.append(ditto if a == "residual_SAA" else hms(train, rounded=(a, p) == ("8_point", "WSMC")))
        cells.append("-" if pd.isna(test_t) else hms(test_t))
    lines.append(f"{ROWS[a]} & " + " & ".join(cells) + r" \\")
(FIGURES / "table_A2.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
