import numpy as np
import torch
from torch import nn

from pydflt.problem import Problem


class LAVA(nn.Module):
    """
    The LAVA loss: penalizes adjacent vertices of the optimal solution that the predicted costs make better than the
    (relaxed) optimal solution, up to `threshold`.

    Args:
        optmodel: The optimization model, used for its model sense.
        threshold (float): Objective differences below this value are not penalized.
    """

    def __init__(self, optmodel, threshold: float):
        super().__init__()
        self.optmodel = optmodel
        self.threshold = threshold
        # Turns objective differences into improvements, for minimization and maximization
        self.sense_multiplier = -1 * optmodel.model_sense_int

    def forward(self, cp: torch.Tensor, adj_verts: torch.Tensor, w_rel: torch.Tensor) -> torch.Tensor:
        diffs = (adj_verts - w_rel.unsqueeze(1)) * self.sense_multiplier * cp.unsqueeze(1)
        obj_diffs = torch.sum(diffs, dim=-1)
        obj_diffs[obj_diffs < self.threshold] = 0

        is_padding = torch.all(adj_verts == 0, dim=-1)
        obj_diffs[is_padding] = 0

        return obj_diffs.mean()


def get_relaxed_optimal_decisions(data_batch: dict[str, torch.Tensor], var_shapes: dict[str, tuple]) -> torch.Tensor:
    """
    Concatenates the stored optimal decisions of the LP relaxation (keys `'<var>_optimal_relaxed'`) into one flat
    tensor per instance, in the order of `var_shapes`.
    """
    w_rel_list = []
    for key, shape in var_shapes.items():
        relaxed_key = key + "_optimal_relaxed"
        if relaxed_key not in data_batch:
            raise ValueError("LAVA loss requires optimal relaxed decisions in data_batch.")
        w_rel_list.append(data_batch[relaxed_key].reshape(-1, int(np.prod(shape))))
    return torch.cat(w_rel_list, dim=1)


def add_adjacent_vertices_to_data(problem: Problem, batch_size: int = 32) -> None:
    """
    Computes, for every train and validation instance, the adjacent vertices of the optimal solution on the feasible
    polytope (key `'adjver'`) and the optimal solution of the LP relaxation (keys `'<var>_optimal_relaxed'`), and stores
    them in the dataset. Does nothing when both are already stored.

    Args:
        problem (Problem): The problem whose dataset gets the data. Its optimization model must support adjacent
            vertices (`supports_adjacent_vertices`).
        batch_size (int): Number of instances per batch. Defaults to 32.
    """
    opt_model = problem.opt_model
    relaxed_keys = [f"{key}_optimal_relaxed" for key in opt_model.var_names]
    has_relaxed = all(key in problem.dataset.data_dict for key in relaxed_keys)
    if "adjver" in problem.dataset.data_dict and has_relaxed:
        return
    if not getattr(opt_model, "supports_adjacent_vertices", False):
        raise ValueError("LAVA loss requires an optimization model that supports adjacent vertices.")
    relaxed_model = None
    if not has_relaxed:
        relaxed_model = opt_model.create_copy()
        if hasattr(relaxed_model, "relax_in_place"):
            relaxed_model.relax_in_place()

    def compute(data: dict[str, torch.Tensor]) -> dict:
        _, adjver_list = opt_model.solve_batch_with_adjacent_vertices(data)
        computed = {"adjver": adjver_list}
        if relaxed_model is not None:
            computed["optimal_relaxed"] = relaxed_model.solve_batch(data)
        return computed

    problem.add_per_instance_data(compute, batch_size, "Computing adjacent vertices...")
