import unittest

import gurobipy as gp
import numpy as np
import torch
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner


def _make_problem() -> Problem:
    model, _ = make_model("knapsack_2D_Tang2024", num_decisions=10)
    data, _ = get_data("knapsack", num_data=60, num_items=10)
    return Problem(data_dict=data, opt_model=model, train_ratio=0.6, val_ratio=0.2, seed=1, verbose=False)


def _is_integer(decisions: dict[str, torch.Tensor]) -> bool:
    return all(torch.allclose(value, value.round(), atol=1e-6) for value in decisions.values())


class TestRelaxDecisionModel(unittest.TestCase):
    def setUp(self):
        self.problem = _make_problem()
        self.decision_maker, _ = make_decision_maker(
            self.problem,
            "SPO+ linear",
            decision_model_str="relax",
            learning_rate=0.01,
        )

    def test_decision_model_is_relaxed(self):
        """The decision model (and the SPO+ loss built on it) is continuous; the problem's model stays integer."""
        relaxed_types = {var.VType for var in self.decision_maker.decision_model.gp_model.getVars()}
        original_types = {var.VType for var in self.problem.opt_model.gp_model.getVars()}
        assert relaxed_types == {gp.GRB.CONTINUOUS}
        assert gp.GRB.BINARY in original_types
        assert self.decision_maker.loss_function.optmodel is self.decision_maker.decision_model

    def test_test_decisions_are_integer(self):
        """Relaxed decisions can be fractional, but test-mode decisions come from the integer model."""
        self.problem.set_mode("test")
        data_batch = self.problem.read_data(self.problem.test_indices)
        predictions = self.decision_maker.predict(data_batch)

        relaxed = self.decision_maker.decide(predictions)
        assert not _is_integer(relaxed)

        results = self.decision_maker._get_batch_results(data_batch, metrics=["abs_regret"])
        test_decisions = {key: torch.as_tensor(results[key]) for key in relaxed}
        assert _is_integer(test_decisions)

    def test_training_runs(self):
        result = Runner(self.decision_maker, num_epochs=2, use_wandb=False).run()
        assert np.isfinite(result)


if __name__ == "__main__":
    unittest.main()
