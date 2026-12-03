import numpy as np
import pyepo.func
import torch
from pyepo import EPO
from pyepo.func.abcmodule import optModule
from pyepo.func.utlis import _solve_in_pass


class NCE(pyepo.func.NCE):
    """
    Noise contrastive estimation (NCE) loss from PyEPO, with the solution pool managed by PyDFLT.

    PyEPO's `NCE` requires a PyEPO `optDataset` to build its initial solution pool. Here, the pool is
    set by `DifferentiableDecisionMaker` from the `Problem`'s solution pool (optimal decisions of the
    training data), and kept in sync through `Problem.register_pyepo_module`.

    With `clip_negative_costs=True`, negative predicted costs are set to zero when computing the objective
    values of the optimal decision and the pool solutions (the solves still use the unclipped predictions).
    This deviates from the original NCE and is off by default; it is the variant used in the experiments of
    the SALT paper (AAAI 2027).

    Reference: Mulamba et al., Contrastive losses and solution caching for predict-and-optimize, IJCAI 2021.
    """

    def __init__(
        self,
        optmodel,
        processes: int = 1,
        solve_ratio: float = 1,
        reduction: str = "mean",
        clip_negative_costs: bool = False,
    ):
        """
        Args:
            optmodel (optModel): A PyEPO optimization model.
            processes (int): Number of processes, 1 for single-core, 0 for all cores. Defaults to 1.
            solve_ratio (float): Ratio of batches for which new solutions are computed. Defaults to 1.
            reduction (str): Reduction to apply to the output ('mean', 'sum' or 'none'). Defaults to 'mean'.
            clip_negative_costs (bool): If True, set negative predicted costs to zero in the objective values.
                Defaults to False.
        """
        optModule.__init__(self, optmodel, processes, 1, reduction, None)
        self.solve_ratio = solve_ratio
        self.solpool = None
        self.clip_negative_costs = clip_negative_costs

    def forward(self, pred_cost: torch.Tensor, true_sol: torch.Tensor) -> torch.Tensor:
        """
        Computes the NCE loss. Identical to PyEPO's `NCE.forward`, except for the optional clipping.
        """
        if not self.clip_negative_costs:
            return super().forward(pred_cost, true_sol)
        device = pred_cost.device
        cp = pred_cost.detach().to("cpu").numpy()
        if np.random.uniform() <= self.solve_ratio:  # noqa: NPY002 (same RNG as PyEPO's NCE)
            sol, _ = _solve_in_pass(cp, self.optmodel, self.processes, self.pool)
            self._update_solution_pool(sol)
        solpool = torch.from_numpy(self.solpool.astype(np.float32)).to(device)
        clipped_cost = torch.clamp(pred_cost, min=0)
        obj_cp = torch.einsum("bd,bd->b", clipped_cost, true_sol).unsqueeze(1)
        objpool_cp = torch.einsum("bd,nd->bn", clipped_cost, solpool)
        if self.optmodel.modelSense == EPO.MINIMIZE:
            loss = (obj_cp - objpool_cp).mean(axis=1)
        else:
            loss = (objpool_cp - obj_cp).mean(axis=1)
        if self.reduction == "mean":
            return torch.mean(loss)
        if self.reduction == "sum":
            return torch.sum(loss)
        if self.reduction == "none":
            return loss
        raise ValueError(f"No reduction '{self.reduction}'.")


class ContrastiveMAP(pyepo.func.contrastiveMAP):
    """
    Contrastive maximum a posteriori (MAP) loss from PyEPO, with the solution pool managed by PyDFLT.

    See `NCE` for how the solution pool is set.

    Reference: Mulamba et al., Contrastive losses and solution caching for predict-and-optimize, IJCAI 2021.
    """

    def __init__(self, optmodel, processes: int = 1, solve_ratio: float = 1, reduction: str = "mean"):
        """
        Args:
            optmodel (optModel): A PyEPO optimization model.
            processes (int): Number of processes, 1 for single-core, 0 for all cores. Defaults to 1.
            solve_ratio (float): Ratio of batches for which new solutions are computed. Defaults to 1.
            reduction (str): Reduction to apply to the output ('mean', 'sum' or 'none'). Defaults to 'mean'.
        """
        optModule.__init__(self, optmodel, processes, 1, reduction, None)
        self.solve_ratio = solve_ratio
        self.solpool = None
