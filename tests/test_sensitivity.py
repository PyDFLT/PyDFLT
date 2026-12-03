import unittest

import numpy as np
import torch
from pydflt.decision_makers.differentiable_decision_maker import DifferentiableDecisionMaker
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.models import make_model


class TestSensitivity(unittest.TestCase):
    def test_ranges_contain_costs_and_keep_solution(self):
        """
        The true cost of every arc lies in its range, and moving one cost anywhere inside its (finite part of
        the) range does not change the optimal shortest path.
        """
        model, _ = make_model("shortest_path")
        rng = np.random.default_rng(0)
        costs = torch.tensor(rng.uniform(1, 2, size=(1, model.num_vars)), dtype=torch.float32)
        name = model.param_to_predict_names[0]

        ranges = model.solve_batch_sensitivity({name: costs})
        lower, upper = ranges["sensitivity_lb"][0], ranges["sensitivity_ub"][0]
        assert lower.shape == upper.shape == (model.num_vars,)
        assert torch.all(lower <= costs[0] + 1e-3)
        assert torch.all(costs[0] <= upper + 1e-3)

        solution = model.solve_batch({name: costs})[model.var_names[0]]
        for j in range(model.num_vars):
            low = max(lower[j].item(), costs[0, j].item() - 1.0)
            high = min(upper[j].item(), costs[0, j].item() + 1.0)
            perturbed = costs.clone()
            perturbed[0, j] = low + 0.9 * (high - low)
            new_solution = model.solve_batch({name: perturbed})[model.var_names[0]]
            assert torch.equal(solution, new_solution), f"Solution changed when moving cost {j} inside its range."

    def test_add_sensitivity_to_data(self):
        """Ranges are stored for train and validation instances, and contain the normalized true costs."""
        model, _ = make_model("shortest_path")
        data, _ = get_data("shortest_path", num_data=40)
        problem = Problem(data_dict=data, opt_model=model, train_ratio=0.5, val_ratio=0.25, seed=1, verbose=False)
        decision_maker = DifferentiableDecisionMaker(problem, loss_function_str="mse", batch_size=8)
        decision_maker.add_sensitivity_to_data(normalized=True)

        batch = problem.read_data(problem.get_train_and_val_idx())
        name = model.param_to_predict_names[0]
        normalized_costs = torch.nn.functional.normalize(batch[name].to(torch.float32), p=2, dim=-1)
        assert batch["sensitivity_lb"].shape == normalized_costs.shape
        assert torch.all(batch["sensitivity_lb"] <= normalized_costs + 1e-3)
        assert torch.all(normalized_costs <= batch["sensitivity_ub"] + 1e-3)


if __name__ == "__main__":
    unittest.main()
