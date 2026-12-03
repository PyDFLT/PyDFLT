import unittest

import numpy as np
import torch
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.contrastive import NCE


def _make_problem(pyepo_solve_ratio: float) -> Problem:
    model, _ = make_model("shortest_path")
    data, _ = get_data("shortest_path", num_data=60)
    return Problem(data_dict=data, opt_model=model, train_ratio=0.6, val_ratio=0.2, pyepo_solve_ratio=pyepo_solve_ratio, seed=1, verbose=False)


class TestContrastiveLosses(unittest.TestCase):
    def test_training_runs(self):
        """NCE and contrastive MAP train with and without caching, and NCE with clipping."""
        settings = [
            ("NCE", 1.0, {}),
            ("NCE", 0.5, {}),
            ("NCE", 0.5, {"clip_negative_costs": True}),
            ("contrastiveMAP", 1.0, {}),
            ("contrastiveMAP", 0.5, {}),
        ]
        for loss_function_str, solve_ratio, loss_kwargs in settings:
            with self.subTest(loss=loss_function_str, solve_ratio=solve_ratio, kwargs=loss_kwargs):
                problem = _make_problem(solve_ratio)
                decision_maker, _ = make_decision_maker(
                    problem,
                    "SPO+ linear",
                    loss_function_str=loss_function_str,
                    loss_function_kwargs=loss_kwargs,
                    learning_rate=0.01,
                )
                assert decision_maker.loss_function.solpool is not None
                result = Runner(decision_maker, num_epochs=2, use_wandb=False).run()
                assert np.isfinite(result)

    def test_clipping_ignores_negative_costs(self):
        """With clipping, negative predicted costs do not affect the loss and get no gradient."""
        problem = _make_problem(1.0)
        loss = NCE(problem.opt_model, solve_ratio=0, clip_negative_costs=True)
        problem.ensure_solution_pool()
        loss.solpool = problem.solution_pool

        num_costs = loss.solpool.shape[1]
        true_sol = torch.from_numpy(loss.solpool[:1].astype(np.float32))
        pred_cost = torch.ones((1, num_costs))
        pred_cost[0, 0] = -5.0
        pred_cost.requires_grad_(True)
        value = loss(pred_cost, true_sol)
        value.backward()

        pred_cost_zeroed = pred_cost.detach().clone()
        pred_cost_zeroed[0, 0] = 0.0
        assert torch.isclose(value, loss(pred_cost_zeroed, true_sol))
        assert pred_cost.grad[0, 0] == 0


if __name__ == "__main__":
    unittest.main()
