import torch
import torch.nn.functional as functional
from torch import nn

from pydflt.abstract_models.base import MAX, MIN, OptimizationModel
from pydflt.problem import Problem

BASE_LOSSES = ["mae", "mse"]


def add_sensitivity_to_data(problem: Problem, normalized: bool = False, batch_size: int = 32) -> None:
    """
    Computes the objective-coefficient sensitivity ranges for all train and validation instances, for the asymmetric
    component with `asymmetric_sensitivity`, and stores them in the dataset under `'sensitivity_lb'` and
    `'sensitivity_ub'`. Uses `solve_batch_sensitivity` of the optimization model (LP relaxation, see `GRBPYModel`).

    Args:
        problem (Problem): The problem whose dataset gets the ranges.
        normalized (bool): If True, the true parameters are scaled to unit L2 norm (per instance) before computing
            the ranges, so the ranges are on the same scale as the normalized costs of a scale-invariant SALT.
            Defaults to False.
        batch_size (int): Number of instances per batch. Defaults to 32.
    """
    opt_model = problem.opt_model
    if not hasattr(opt_model, "solve_batch_sensitivity"):
        raise ValueError("Sensitivity ranges require an optimization model of type GRBPYModel.")

    def compute(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if normalized:
            for param in opt_model.param_to_predict_names:
                data[param] = functional.normalize(data[param].to(torch.float32), p=2, dim=-1)
        return opt_model.solve_batch_sensitivity(data)

    problem.add_per_instance_data(compute, batch_size, "Computing sensitivity ranges" + (" (normalized)..." if normalized else "..."))


def compute_cost_per_instance(
    regret: torch.Tensor,
    baseline_loss: torch.Tensor,
    relative_to_loss: bool = True,
    mixing_weight: float = 1.0,
) -> torch.Tensor:
    """
    Computes the cost per instance (C) from the regret and the SALT loss of a baseline predictor.

    With `relative_to_loss` (C of C-SALT), the cost of an instance is its regret divided by its loss, so that the
    weighted loss equals the regret at the baseline. Instances where this ratio is undefined (zero regret or zero loss)
    get the mean ratio of the other instances; if no instance has a defined ratio, all costs are 1. Without
    `relative_to_loss`, the cost is the regret itself, as in the weighting of Lawless and Zhou. The cost is then mixed
    with a constant: `mixing_weight * cost + (1 - mixing_weight)`.

    Args:
        regret (torch.Tensor): Regret of the baseline per instance, shape (n,).
        baseline_loss (torch.Tensor): Unweighted SALT loss of the baseline per instance, shape (n,).
        relative_to_loss (bool): Divide the regret by the loss. Defaults to True.
        mixing_weight (float): Weight of the cost against a constant 1, in [0, 1]. Defaults to 1.

    Returns:
        torch.Tensor: The cost per instance, shape (n,).
    """
    if not 0.0 <= mixing_weight <= 1.0:
        raise ValueError("mixing_weight must be in [0, 1].")
    regret = regret.detach().to(torch.float32).reshape(-1)
    if relative_to_loss:
        loss = baseline_loss.detach().to(torch.float32).reshape(-1)
        defined = (regret > 0) & (loss > 0)
        if defined.any():
            ratio = regret / torch.where(defined, loss, torch.ones_like(loss))
            costs = torch.where(defined, ratio, ratio[defined].mean())
        else:
            costs = torch.ones_like(regret)
    else:
        costs = regret
    return mixing_weight * costs + (1 - mixing_weight)


class SALT(nn.Module):
    """
    The SALT loss: a cost-sensitive regression loss for decision-focused learning that needs no solves during
    training. It adds components to a base regression loss (MAE or MSE) between predicted and true cost vectors:

    - S, scale-invariant: the error is computed between the unit-length predicted and true cost vectors and then
      multiplied by ||c||, the L2 norm of the true cost vector (linear in ||c|| for both MAE and MSE). With
      `scale_only_norm`, the ||c|| factor is left out.
    - A, asymmetric: a coordinate gets zero error when its prediction is on the side of the true value that keeps the
      optimal decision optimal. For a minimization problem, a coordinate whose optimal decision is 1 only counts when
      it is predicted too high, and a coordinate whose optimal decision is 0 only when it is predicted too low (the
      other way around for maximization). With `asymmetric_sensitivity`, the true value is replaced by the
      objective-coefficient sensitivity range of the LP relaxation, so a coordinate only counts once it leaves the
      range in which the optimal solution stays optimal.
    - C, cost-per-instance: every instance's error is multiplied by its cost, which is passed to `forward`.

    The T (tailored-error) component, choosing MAE or MSE as base loss, happens before training, see
    `pydflt.utils.experiments`. SALT with C is called C-SALT.

    The asymmetric component assumes binary decisions (each coordinate of the optimal decision is 0 or 1).
    It could also work with non-binary variables (penalizing when upper/lower variable bound is attained), but that
    functionality is not implemented here.

    Args:
        optmodel (OptimizationModel): The optimization model, used for its model sense.
        base_loss (str): "mae" or "mse".
        scale_invariant (bool): Whether to apply S.
        scale_only_norm (bool): With S, leave out the ||c|| factor, so the loss is the base loss between the
            normalized vectors.
        asymmetric (bool): Whether to apply A.
        asymmetric_sensitivity (bool): With A, use the sensitivity ranges instead of the true costs.
        cost_per_instance (bool): Whether to apply C. The costs are then required in `forward`.
    """

    def __init__(
        self,
        optmodel: OptimizationModel,
        base_loss: str = "mse",
        scale_invariant: bool = True,
        scale_only_norm: bool = False,
        asymmetric: bool = True,
        asymmetric_sensitivity: bool = False,
        cost_per_instance: bool = False,
    ):
        super().__init__()
        if base_loss not in BASE_LOSSES:
            raise ValueError(f"base_loss must be one of {BASE_LOSSES}, got '{base_loss}'.")
        if scale_only_norm and not scale_invariant:
            raise ValueError("scale_only_norm requires scale_invariant=True.")
        if asymmetric_sensitivity and not asymmetric:
            raise ValueError("asymmetric_sensitivity requires asymmetric=True.")
        assert optmodel.model_sense in [MIN, MAX], f"Unknown model sense '{optmodel.model_sense}'."
        self.optmodel = optmodel
        self.minimize = optmodel.model_sense == MIN
        self.base_loss = base_loss
        self.scale_invariant = scale_invariant
        self.scale_only_norm = scale_only_norm
        self.asymmetric = asymmetric
        self.asymmetric_sensitivity = asymmetric_sensitivity
        self.cost_per_instance = cost_per_instance

    def forward(
        self,
        pred_cost: torch.Tensor,
        true_cost: torch.Tensor,
        true_sol: torch.Tensor,
        costs: torch.Tensor | None = None,
        lower_bounds: torch.Tensor | None = None,
        upper_bounds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Computes the SALT loss per instance and coordinate.

        Args:
            pred_cost (torch.Tensor): Predicted cost vectors, shape (n, d).
            true_cost (torch.Tensor): True cost vectors, shape (n, d).
            true_sol (torch.Tensor): Optimal decisions for the true costs, shape (n, d), with entries 0 or 1.
            costs (torch.Tensor | None): Cost per instance, shape (n,). Required with `cost_per_instance`; when it is
                None the loss is unweighted (used to compute the baseline loss that the costs are derived from).
            lower_bounds (torch.Tensor | None): Lower ends of the sensitivity ranges, shape (n, d). Required with
                `asymmetric_sensitivity`.
            upper_bounds (torch.Tensor | None): Upper ends of the sensitivity ranges, shape (n, d). Required with
                `asymmetric_sensitivity`.

        Returns:
            torch.Tensor: The loss per instance and coordinate, shape (n, d). Its mean over the last dimension is the
                loss per instance.
        """
        if self.scale_invariant:
            # The norm of the true costs is data, so it weighs instances without depending on the predictor
            true_norm = torch.linalg.vector_norm(true_cost, ord=2, dim=-1, keepdim=True)
            pred_cost = functional.normalize(pred_cost, p=2, dim=-1)
            true_cost = functional.normalize(true_cost, p=2, dim=-1)

        if self.base_loss == "mae":
            loss = functional.l1_loss(pred_cost, true_cost, reduction="none")
        else:
            loss = functional.mse_loss(pred_cost, true_cost, reduction="none")

        if self.asymmetric:
            if self.asymmetric_sensitivity:
                if lower_bounds is None or upper_bounds is None:
                    raise ValueError("asymmetric_sensitivity requires the sensitivity ranges.")
            else:
                lower_bounds, upper_bounds = true_cost, true_cost
            selected, unselected = true_sol == 1, true_sol == 0
            if self.minimize:
                # A selected coordinate stays selected if it is predicted lower; an unselected one if predicted higher
                safe = (selected & (pred_cost < upper_bounds)) | (unselected & (pred_cost > lower_bounds))
            else:
                safe = (selected & (pred_cost > lower_bounds)) | (unselected & (pred_cost < upper_bounds))
            loss = torch.where(safe, torch.zeros_like(loss), loss)

        if self.scale_invariant and not self.scale_only_norm:
            loss = loss * true_norm

        if self.cost_per_instance and costs is not None:
            loss = loss * costs.reshape(-1, 1)

        return loss
