import copy
import unittest

import numpy as np
import pytest
import torch
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.experiments import run
from pydflt.utils.salt import compute_cost_per_instance


def _make_decision_maker(**loss_kwargs):
    model, _ = make_model("shortest_path")
    data, _ = get_data("shortest_path", num_data=60)
    problem = Problem(data_dict=data, opt_model=model, train_ratio=0.6, val_ratio=0.2, seed=1, verbose=False)
    decision_maker, _ = make_decision_maker(
        problem,
        "SPO+ linear",
        loss_function_str="SALT",
        loss_function_kwargs={"cost_per_instance": True, **loss_kwargs},
        learning_rate=0.01,
    )
    return decision_maker


def _stored_costs(decision_maker, idx):
    return decision_maker.problem.dataset.data_dict["cost_per_instance"][idx].reshape(-1)


class TestComputeCostPerInstance(unittest.TestCase):
    def test_relative_to_loss(self):
        """Cost times loss is the regret; instances without a ratio get the mean ratio."""
        regret = torch.tensor([2.0, 0.0, 6.0, 1.0])
        loss = torch.tensor([1.0, 0.5, 2.0, 0.0])
        costs = compute_cost_per_instance(regret, loss)
        assert torch.allclose(costs, torch.tensor([2.0, 2.5, 3.0, 2.5]))

    def test_no_ratio_gives_unit_costs(self):
        costs = compute_cost_per_instance(torch.zeros(3), torch.ones(3))
        assert torch.all(costs == 1)

    def test_lawless_weights(self):
        """Without relative_to_loss, the cost is the regret, mixed with a constant by mixing_weight."""
        regret = torch.tensor([2.0, 0.0, 6.0])
        costs = compute_cost_per_instance(regret, torch.ones(3), relative_to_loss=False, mixing_weight=0.4)
        assert torch.allclose(costs, 0.4 * regret + 0.6)
        with pytest.raises(ValueError, match="mixing_weight"):
            compute_cost_per_instance(regret, torch.ones(3), mixing_weight=1.5)


class TestCostPerInstanceInDecisionMaker(unittest.TestCase):
    def setUp(self):
        self.decision_maker = _make_decision_maker()
        self.problem = self.decision_maker.problem
        self.idx = np.sort(self.problem.get_train_and_val_idx())
        self.data = self.problem.read_data(self.idx)
        with torch.no_grad():
            features = self.data["features"].to(torch.float32)
            self.predictions = self.decision_maker.predictions_to_dict(self.decision_maker.predictor.forward(features))

    def test_weighted_loss_equals_regret_at_baseline(self):
        regret, decisions = self.problem.compute_regret(self.data, self.predictions)
        assert (regret > 0).any()
        self.decision_maker.add_cost_per_instance_to_data(self.decision_maker.predictor)
        costs = _stored_costs(self.decision_maker, self.idx)
        loss = self.decision_maker.get_loss(self.data, decisions, self.predictions).mean(dim=-1).detach()
        defined = (regret > 0) & (loss > 0)
        assert torch.allclose(costs[defined] * loss[defined], regret[defined].float(), rtol=1e-4)

    def test_given_regret_is_used(self):
        """Regret computed elsewhere (e.g. by the tailored selection) is reused without solves."""
        regret = torch.zeros(len(self.idx))
        self.decision_maker.add_cost_per_instance_to_data(self.decision_maker.predictor, regret=regret)
        assert torch.all(_stored_costs(self.decision_maker, self.idx) == 1)
        assert self.decision_maker.cost_per_instance_solve_time == 0

    def test_requires_costs_and_salt(self):
        with pytest.raises(ValueError, match="needs the costs"):
            Runner(self.decision_maker, num_epochs=1, use_wandb=False).run()
        self.decision_maker.loss_function.cost_per_instance = False
        with pytest.raises(ValueError, match="requires the SALT loss"):
            self.decision_maker.add_cost_per_instance_to_data(self.decision_maker.predictor)

    def test_time_is_counted(self):
        self.decision_maker.add_cost_per_instance_to_data(self.decision_maker.predictor)
        assert self.decision_maker.cost_per_instance_time > 0
        assert self.decision_maker.init_time >= self.decision_maker.cost_per_instance_time


class TestProblemRegret(unittest.TestCase):
    def test_regret_of_true_costs_is_zero(self):
        decision_maker = _make_decision_maker()
        problem = decision_maker.problem
        data = problem.read_data(np.arange(10))
        true_costs = {key: data[key] for key in problem.opt_model.param_to_predict_names}
        regret, decisions = problem.compute_regret(data, true_costs)
        assert regret.shape == (10,)
        assert torch.allclose(regret, torch.zeros(10), atol=1e-5)
        assert set(decisions) == set(problem.opt_model.var_names)


class TestRunWithCostPerInstance(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {"name": "shortest_path"},
            "data": {"name": "shortest_path", "num_data": 60},
            "problem": {"train_ratio": 0.6, "val_ratio": 0.2, "seed": 1, "verbose": False},
            "decision_maker": {
                "name": "SPO+ linear",
                "loss_function_str": "SALT",
                "loss_function_kwargs": {"cost_per_instance": True},
                "learning_rate": 0.01,
            },
            "runner": {"num_epochs": 1, "use_wandb": False},
            "pretraining": {
                "cost_per_instance": True,
                "decision_maker": {"loss_function_str": "mse", "learning_rate": 0.01, "predictor_kwargs": {"num_hidden_layers": 0}},
                "runner": {"num_epochs": 1, "use_wandb": False},
            },
        }

    def test_c_salt_and_lawless_run(self):
        for cost_per_instance in [True, {"relative_to_loss": False, "mixing_weight": 0.4}]:
            with self.subTest(cost_per_instance=cost_per_instance):
                config = copy.deepcopy(self.config)
                config["pretraining"]["cost_per_instance"] = cost_per_instance
                result, details = run(config, return_details=True)
                assert np.isfinite(result)
                assert details["train_time"] > 0

    def test_init_predictor(self):
        """A trained predictor can replace the pretraining run, e.g. to start C-SALT from SALT."""
        salt_config = copy.deepcopy(self.config)
        salt_config["decision_maker"]["loss_function_kwargs"] = {}
        del salt_config["pretraining"]
        _, details = run(salt_config, return_details=True)
        config = copy.deepcopy(self.config)
        result = run(config, init_predictor=details["predictor"], init_predictor_time=details["train_time"])
        assert np.isfinite(result)


if __name__ == "__main__":
    unittest.main()
