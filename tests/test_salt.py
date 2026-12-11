import unittest

import numpy as np
import pytest
import torch
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.salt import SALT


class _Model:
    def __init__(self, model_sense: str):
        self.model_sense = model_sense


def _batch(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    pred = torch.randn(6, 8, generator=generator)
    true = torch.rand(6, 8, generator=generator) + 0.1
    sol = (torch.rand(6, 8, generator=generator) > 0.5).float()
    return pred, true, sol


class TestSALTLoss(unittest.TestCase):
    def test_scale_invariant_in_prediction(self):
        """With S, multiplying a prediction by a positive constant does not change the loss."""
        pred, true, sol = _batch()
        for base_loss in ["mae", "mse"]:
            loss = SALT(_Model("MIN"), base_loss=base_loss)
            assert torch.allclose(loss(pred, true, sol), loss(3.7 * pred, true, sol), atol=1e-6)

    def test_norm_factor(self):
        """S is linear in ||c||; with scale_only_norm, scaling the true costs does not change the loss."""
        pred, true, sol = _batch()
        for base_loss in ["mae", "mse"]:
            loss = SALT(_Model("MIN"), base_loss=base_loss)
            assert torch.allclose(loss(pred, 2 * true, sol), 2 * loss(pred, true, sol), atol=1e-6)
            loss_only_norm = SALT(_Model("MIN"), base_loss=base_loss, scale_only_norm=True)
            assert torch.allclose(loss_only_norm(pred, 2 * true, sol), loss_only_norm(pred, true, sol), atol=1e-6)

    def test_asymmetric_safe_side(self):
        """Predictions on the side that keeps the optimal decision optimal have zero loss, the other side not."""
        _, true, sol = _batch()
        shift = torch.where(sol == 1, -0.05, 0.05)  # minimization: selected lower, unselected higher is safe
        for model_sense, sign in [("MIN", 1), ("MAX", -1)]:
            loss = SALT(_Model(model_sense), base_loss="mae", scale_invariant=False)
            assert torch.all(loss(true + sign * shift, true, sol) == 0)
            assert torch.all(loss(true - sign * shift, true, sol) > 0)
        symmetric = SALT(_Model("MIN"), base_loss="mae", scale_invariant=False, asymmetric=False)
        assert torch.all(symmetric(true + shift, true, sol) > 0)

    def test_sensitivity_ranges(self):
        """With asymmetric_sensitivity, a prediction only counts once it leaves its range."""
        _, true, sol = _batch()
        loss = SALT(_Model("MIN"), base_loss="mae", scale_invariant=False, asymmetric_sensitivity=True)
        lower, upper = true - 0.1, true + 0.1
        inside = torch.where(sol == 1, true + 0.05, true - 0.05)  # wrong side of c, but within the range
        assert torch.all(loss(inside, true, sol, lower_bounds=lower, upper_bounds=upper) == 0)
        outside = torch.where(sol == 1, true + 0.2, true - 0.2)
        assert torch.all(loss(outside, true, sol, lower_bounds=lower, upper_bounds=upper) > 0)
        with pytest.raises(ValueError, match="sensitivity ranges"):
            loss(inside, true, sol)

    def test_cost_per_instance(self):
        """C multiplies each instance's loss by its cost."""
        pred, true, sol = _batch()
        costs = torch.arange(1, 7, dtype=torch.float32)
        weighted = SALT(_Model("MAX"), cost_per_instance=True)(pred, true, sol, costs)
        plain = SALT(_Model("MAX"))(pred, true, sol)
        assert torch.allclose(weighted, plain * costs.reshape(-1, 1))

    def test_invalid_options(self):
        with pytest.raises(ValueError, match="base_loss"):
            SALT(_Model("MIN"), base_loss="huber")
        with pytest.raises(ValueError, match="scale_only_norm"):
            SALT(_Model("MIN"), scale_invariant=False, scale_only_norm=True)
        with pytest.raises(ValueError, match="asymmetric_sensitivity requires asymmetric"):
            SALT(_Model("MIN"), asymmetric=False, asymmetric_sensitivity=True)


class TestSALTTraining(unittest.TestCase):
    def test_training_runs(self):
        """SALT trains on shortest path (MIN) and knapsack (MAX), with and without the sensitivity ranges."""
        settings = [
            ("shortest_path", {}),
            ("shortest_path", {"base_loss": "mae", "asymmetric_sensitivity": True}),
            ("knapsack", {"base_loss": "mae", "scale_only_norm": True}),
            ("knapsack", {"scale_invariant": False, "asymmetric": False}),
        ]
        for problem_name, kwargs in settings:
            with self.subTest(problem=problem_name, kwargs=kwargs):
                if problem_name == "knapsack":
                    model, _ = make_model("knapsack_2D_Tang2024", num_decisions=10)
                    data, _ = get_data("knapsack", num_data=60, num_items=10)
                else:
                    model, _ = make_model("shortest_path")
                    data, _ = get_data("shortest_path", num_data=60)
                problem = Problem(data_dict=data, opt_model=model, train_ratio=0.6, val_ratio=0.2, seed=1, verbose=False)
                decision_maker, _ = make_decision_maker(
                    problem,
                    "SPO+ linear",
                    loss_function_str="SALT",
                    loss_function_kwargs=kwargs,
                    learning_rate=0.01,
                )
                result = Runner(decision_maker, num_epochs=2, use_wandb=False).run()
                assert np.isfinite(result)


if __name__ == "__main__":
    unittest.main()
