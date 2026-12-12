"""
Method names of the SALT experiments.

The loss variants of the ablations are named by a short string instead of a config file each:

    <base>[-<components>][+<iteration>]

- base: `mse`, `mae` or `tailored` (T, tailored error: the base loss is chosen on validation regret).
- components, in this order: `C` (our cost-per-instance component) or `L<w>` (the weights of Lawless and Zhou with mixing weight
  w, e.g. `L0.4`), then `S` (scale-invariant), then `A` (asymmetric) or `Asens` (sensitivity-based asymmetric).
  For example `CSA`, `SA`, `C`, `L0.4`, `SAsens`.
- iteration (appendix): `iterative` (retrain with costs from the last model, 10 times) or `ensemble` (costs from the
  average of all models so far).

Examples: `tailored-SA` is SALT, `tailored-CSA` is C-SALT, `mse-C` is MSE with our cost per instance, `mse-L0.4` is
MSE with the weights of Lawless and Zhou, `mse-C+iterative` is the iterative version of C.

Any other name is a method config file in `configs/methods/`.
"""

import copy
import re
from typing import Any

METHOD_PATTERN = re.compile(
    r"^(?P<base>mse|mae|tailored)" r"(?:-(?=.)(?P<cost>C|L(?P<w>\d*\.?\d+))?(?P<S>S)?(?P<A>Asens|A)?)?" r"(?:\+(?P<iteration>iterative|ensemble))?$"
)

ITERATIONS = 10


def is_loss_variant(name: str) -> bool:
    """Whether `name` is a loss variant (see the module docstring) rather than a method config file."""
    match = METHOD_PATTERN.match(name)
    return match is not None and not name.endswith("-") and "-+" not in name


def with_cost_per_instance(name: str) -> str:
    """The name of a loss variant with our cost per instance added, e.g. `mse-SA` becomes `mse-CSA`."""
    match = METHOD_PATTERN.match(name)
    if match is None or match.group("cost") is not None:
        raise ValueError(f"Cannot add the cost per instance to '{name}'.")
    components = (match.group("S") or "") + (match.group("A") or "")
    return f"{match.group('base')}-C{components}"


def _loss_config(base: str, scale_invariant: bool, asymmetric: str | None, cost_per_instance: bool) -> dict[str, Any]:
    """The decision maker's loss settings. Without components, the plain base loss is used."""
    if not scale_invariant and asymmetric is None and not cost_per_instance:
        return {"loss_function_str": base, "loss_function_kwargs": {}}
    return {
        "loss_function_str": "SALT",
        "loss_function_kwargs": {
            "base_loss": base,
            "scale_invariant": scale_invariant,
            "asymmetric": asymmetric is not None,
            "asymmetric_sensitivity": asymmetric == "Asens",
            "cost_per_instance": cost_per_instance,
        },
    }


def loss_variant_config(name: str, pretraining: dict[str, Any]) -> dict[str, Any]:
    """
    Returns the config updates for a loss variant.

    Args:
        name (str): The method name (see the module docstring).
        pretraining (dict[str, Any]): The problem's pretraining settings (`decision_maker` and `runner`), used to train
            the baseline of the cost per instance and the candidates of T.

    Returns:
        dict[str, Any]: Updates for the run config. Iterative versions get an `iterative` block, which `run.py` hands
            to `iterative_cost.run_iterative` instead of `experiments.run`.
    """
    match = METHOD_PATTERN.match(name)
    if not is_loss_variant(name):
        raise ValueError(f"'{name}' is not a loss variant.")
    base, scale_invariant, asymmetric = match.group("base"), match.group("S") is not None, match.group("A")
    cost, iteration = match.group("cost"), match.group("iteration")
    if cost is None and iteration is not None:
        raise ValueError(f"'{name}': the iterative versions need a cost (C or L<w>).")
    if base == "tailored" and iteration is not None:
        raise ValueError(f"'{name}': the iterative versions need a fixed base loss.")

    cost_kwargs: dict[str, Any] = {}
    if cost is not None and cost.startswith("L"):
        cost_kwargs = {"relative_to_loss": False, "mixing_weight": float(match.group("w"))}

    updates: dict[str, Any] = {"decision_maker": _loss_config(base, scale_invariant, asymmetric, cost is not None)}
    if iteration is not None:
        updates["iterative"] = {"iterations": ITERATIONS, "ensemble": iteration == "ensemble", "cost_per_instance": cost_kwargs}
    elif cost is not None or base == "tailored":
        # The baseline (and the candidates of T) is the same loss without the cost per instance
        updates["pretraining"] = copy.deepcopy(pretraining)
        updates["pretraining"]["decision_maker"].update(_loss_config(base, scale_invariant, asymmetric, False))
        updates["pretraining"]["cost_per_instance"] = (cost_kwargs or True) if cost is not None else False
        if base == "tailored":
            updates["tailored"] = {}
    return updates
