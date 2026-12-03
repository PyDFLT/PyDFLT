import pyepo.func
from pyepo.func.abcmodule import optModule


class NCE(pyepo.func.NCE):
    """
    Noise contrastive estimation (NCE) loss from PyEPO, with the solution pool managed by PyDFLT.

    PyEPO's `NCE` requires a PyEPO `optDataset` to build its initial solution pool. Here, the pool is
    set by `DifferentiableDecisionMaker` from the `Problem`'s solution pool (optimal decisions of the
    training data), and kept in sync through `Problem.register_pyepo_module`.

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
