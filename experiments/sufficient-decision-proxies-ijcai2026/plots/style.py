"""Shared style of the paper's figures, as in the original plot scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIGURES = HERE / "output"
FIGURES.mkdir(exist_ok=True)
DPI = 1200

STYLE = {
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "hatch.linewidth": 0.5,
}

label_to_color = {
    "qp": "#FF8507",
    "point": "#AADADF",
    "2_point": "#5F86B6",
    "8_point": "#495791",
    "16_point": "#312C5B",
    "pfl": "#9CCC6E",
    "residual_SAA": "#2F7A39",
}

approach_to_legend_label = {
    "pfl": r"$\pi_\mathrm{PFL}^\mathrm{D}$",
    "residual_SAA": r"$\pi_{\mathrm{PFL}}^{\mathrm{S}_{16}}$",
    "point": r"$\pi^{\mathrm{D}}$",
    "2_point": r"$\pi^{\mathrm{S}_2}$",
    "8_point": r"$\pi^{\mathrm{S}_8}$",
    "16_point": r"$\pi^{\mathrm{S}_{16}}$",
    "qp": r"$\pi^\mathrm{Q}$",
}

all_approaches = ["pfl", "residual_SAA", "point", "2_point", "8_point", "16_point", "qp"]


def use_style(**extra):
    plt.rcParams.update({**STYLE, **extra})
