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

        relaxed = self.decision_maker.decision_model.solve_batch(predictions)
        assert not _is_integer(relaxed)

        results = self.decision_maker._get_batch_results(data_batch, metrics=["abs_regret"])
        test_decisions = {key: torch.as_tensor(results[key]) for key in relaxed}
        assert _is_integer(test_decisions)

    def test_training_runs(self):
        result = Runner(self.decision_maker, num_epochs=2, use_wandb=False).run()
        assert np.isfinite(result)


class TestRelaxOtherDecisionMakers(unittest.TestCase):
    def test_lancer_and_sfge(self):
        """LANCER and SFGE train on the relaxation and are tested with integer decisions."""
        for name in ["Lancer", "SFGE"]:
            with self.subTest(decision_maker=name):
                problem = _make_problem()
                decision_maker, _ = make_decision_maker(problem, name, decision_model_str="relax")
                relaxed_types = {var.VType for var in decision_maker.decision_model.gp_model.getVars()}
                assert relaxed_types == {gp.GRB.CONTINUOUS}

                result = Runner(decision_maker, num_epochs=1, use_wandb=False).run()
                assert np.isfinite(result)

                problem.set_mode("test")
                data_batch = problem.read_data(problem.test_indices)
                _, decisions = decision_maker.predict_and_decide(data_batch)
                assert _is_integer(decisions)


if __name__ == "__main__":
    unittest.main()
