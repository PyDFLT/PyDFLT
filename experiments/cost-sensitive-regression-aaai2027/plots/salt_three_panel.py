"""
Combined Figs. 1 and 2 (two columns wide): the same predictions under (a) the base loss l, (b) the scale-invariant
loss l_S and (c) SALT, which adds the asymmetric component to l_S.

ĉ has a different solution than c but is close to it, so its base loss is small; c̃ has the same solution as c but is
much longer, so its base loss is large. l_S compares the predictions rescaled onto the circle of radius ‖c‖ = 1,
which reverses that order; SALT additionally sets the loss of c̃ to zero, since it errs only in directions that
cannot change the solution.

Same fonts and colors as Figs. 1 and 2 (example_style.py); as wide as the scale figure (main_scale.py).

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/plots/salt_three_panel.py

Saves plots/output/salt_three_panel.png.
"""

import matplotlib.pyplot as plt
import numpy as np
from example_style import (
    COLOR_A,
    COLOR_BASE_LOSS,
    COLOR_C,
    COLOR_C_HAT,
    COLOR_C_TILDE,
    COLOR_EQUAL_COST_LABEL,
    COLOR_FEASIBLE,
    COLOR_VERTEX,
    FONT_SIZE,
    draw_vector,
    label,
    save,
    style_axes,
    unit,
)

COLOR_S = "#E09000"  # l_S in a deeper amber: as dark as the SALT orange, but yellower, so (b) and (c) differ
FIG_WIDTH = 7.705  # inches: the width of the saved scale figure (main_scale.png), so both scale the same in the paper
FIG_HEIGHT = 1.55  # no white space above the panels at this width
NORM_C = 1.0
LENGTH_C_HAT = 0.79  # 20% longer than in Fig. 1, so that the two base-loss lines meet at a clear angle
LENGTH_C_TILDE = 1.85
DIRECTION_C_HAT, DIRECTION_C, DIRECTION_C_TILDE = unit(0.5), unit(0.82), unit(0.93)
COLOR_CIRCLE = "#E6E6E6"
ARROW_EXTEND = 0.02  # arrows end slightly past their point, so that the arrowhead tip lands on it
BASE_STYLE = {"color": COLOR_BASE_LOSS, "linestyle": (0, (3, 1)), "linewidth": 2}  # long dashes
DOTTED = {"linestyle": (0, (1.6, 1)), "linewidth": 2}  # l_S: shorter dashes than the base loss
FINE_DOTS = {"linestyle": (0, (1, 1)), "linewidth": 2}  # SALT: square dots, the shortest (all dashes have square ends)


def draw_problem(ax: plt.Axes, equal_cost_line: bool, vertex_value: bool) -> None:
    """As example_style.draw_problem, with the line c_1 = c_2 and the "= (1,0)" of the vertex label optional."""
    xs = np.linspace(0.0, 1.0, 200)
    ax.fill_between(xs, 0.0, 1.0 - xs, color=COLOR_FEASIBLE, zorder=0)
    ax.scatter([0.0, 1.0], [1.0, 0.0], color=COLOR_VERTEX, s=15, zorder=10, clip_on=False)
    if equal_cost_line:
        ax.plot([0.0, 1.0], [0.0, 1.0], color=COLOR_FEASIBLE, linewidth=1, zorder=1)
        ax.text(1.02, 1.0, r"$c_1=c_2$", color=COLOR_EQUAL_COST_LABEL, fontsize=FONT_SIZE, ha="left", va="center")
    solution = r"$x^{\star}(c)=x^{\star}(\tilde{c})=(1,0)$" if vertex_value else r"$x^{\star}(c)=x^{\star}(\tilde{c})$"
    ax.text(1.03, 0.01, solution, fontsize=FONT_SIZE, ha="left", va="bottom")
    ax.text(0.02, 1.01, r"$x^{\star}(\hat{c}) \neq x^{\star}(c)$", transform=ax.transAxes, fontsize=FONT_SIZE, ha="left", va="top")


def draw_circle(ax: plt.Axes) -> None:
    xs = np.linspace(0.0, NORM_C, 400)
    ax.plot(xs, np.sqrt(NORM_C**2 - xs**2), color=COLOR_CIRCLE, linewidth=1, zorder=2)


def draw_vectors(ax: plt.Axes, rescaled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ĉ, c and c̃ (or, rescaled, ĉ', c' and c̃' on the circle) with their labels; returns their tips."""
    lengths = (NORM_C, NORM_C, NORM_C) if rescaled else (LENGTH_C_HAT, NORM_C, LENGTH_C_TILDE)
    prime = "'" if rescaled else ""
    tips = []
    # (direction, length, color, label, zorder, label position along the unit vector, offset to the left of it)
    for direction, length, color, text, zorder, along, side in (
        (DIRECTION_C, lengths[1], COLOR_C, rf"$c{prime}$", 6, 0.5, 0.07),
        (DIRECTION_C_HAT, lengths[0], COLOR_C_HAT, rf"$\hat{{c}}{prime}$", 7, 0.5, 0.07),
        (DIRECTION_C_TILDE, lengths[2], COLOR_C_TILDE, rf"$\tilde{{c}}{prime}$", 4, 0.5, -0.08),
    ):
        draw_vector(ax, length * (1 + ARROW_EXTEND) * direction, color, zorder=zorder)
        normal = np.array([-direction[1], direction[0]])
        position = along * direction + side * normal  # same spot in every panel, whatever the length
        ax.text(position[0], position[1], text, color=color, fontsize=FONT_SIZE, ha="center", va="center")
        tips.append(length * direction)
    c, c_hat, c_tilde = tips
    return c_hat, c, c_tilde


def panel_base(ax: plt.Axes) -> None:
    draw_problem(ax, equal_cost_line=True, vertex_value=False)
    draw_circle(ax)
    c_hat, c, c_tilde = draw_vectors(ax, rescaled=False)
    for point in (c_hat, c_tilde):
        ax.plot([point[0], c[0]], [point[1], c[1]], zorder=3, **BASE_STYLE)
    mid_hat, mid_tilde = 0.5 * (c_hat + c), 0.5 * (c_tilde + c)
    label(ax, mid_hat[0] + 0.03, mid_hat[1] + 0.09, [r"$\ell(\hat{c},c)$"], [COLOR_BASE_LOSS], ha="center")
    label(ax, mid_tilde[0], mid_tilde[1] + 0.035, [r"$\ell(\tilde{c},c)$"], [COLOR_BASE_LOSS], ha="center", va="bottom")


def panel_scale(ax: plt.Axes) -> None:
    draw_problem(ax, equal_cost_line=False, vertex_value=False)
    draw_circle(ax)
    c_hat, c, c_tilde = draw_vectors(ax, rescaled=True)
    for point in (c_hat, c_tilde):
        ax.plot([point[0], c[0]], [point[1], c[1]], color=COLOR_S, zorder=8, **DOTTED)
    mid_hat, mid_tilde = 0.5 * (c_hat + c), 0.5 * (c_tilde + c)
    label(ax, mid_hat[0] + 0.05, mid_hat[1] + 0.06, [r"$\ell_{\text{S}}(\hat{c},c)$"], [COLOR_S], ha="left")
    label(ax, mid_tilde[0] + 0.06, mid_tilde[1], [r"$\ell_{\text{S}}(\tilde{c},c)$"], [COLOR_S], ha="left")


def panel_salt(ax: plt.Axes) -> None:
    draw_problem(ax, equal_cost_line=False, vertex_value=False)
    draw_circle(ax)
    c_hat, c, c_tilde = draw_vectors(ax, rescaled=True)
    ax.plot([c_hat[0], c[0]], [c_hat[1], c[1]], color=COLOR_A, zorder=8, **FINE_DOTS)  # only ĉ keeps a loss
    mid_hat, mid_tilde = 0.5 * (c_hat + c), 0.5 * (c_tilde + c)
    label(ax, mid_hat[0] + 0.05, mid_hat[1] + 0.06, [r"$\ell_{\text{SALT}}(\hat{c},c)$"], [COLOR_A], ha="left")
    # the loss of c̃ is zero, and equal to its regret: the regret on a second line, indented, in black
    label(ax, mid_tilde[0] + 0.06, mid_tilde[1] + 0.06, [r"$\ell_{\text{SALT}}(\tilde{c},c)$", r"$=0$"], [COLOR_A, "black"], ha="left", gap=1.0)
    label(ax, mid_tilde[0] + 0.11, mid_tilde[1] - 0.0575, [r"$=\ell_{\text{regret}}(\tilde{c},c)$"], ["black"], ha="left")


PANELS = [("base", panel_base), ("scale", panel_scale), ("salt", panel_salt)]


def main() -> None:
    """One file with the three panels, and one file per panel (a third of the width each), for LaTeX subfigures."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, FIG_HEIGHT))
    for ax, (_, draw) in zip(axes, PANELS, strict=True):
        draw(ax)
        style_axes(ax)
    save(fig, "salt_three_panel.png")
    for name, draw in PANELS:
        fig, ax = plt.subplots(figsize=(FIG_WIDTH / 3, FIG_HEIGHT))
        draw(ax)
        style_axes(ax)
        save(fig, f"salt_panel_{name}.png")


if __name__ == "__main__":
    main()
