import contextlib
import io
import re
import unittest
from unittest import mock

import numpy as np
import pytest
import torch
from pydflt.decision_makers import DifferentiableDecisionMaker
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.models import make_model
from pydflt.utils.experiments import resolve_tailored, run, select_tailored_base_loss


def _config(cost_per_instance=False):
    return {
        "model": {"name": "shortest_path"},
        "data": {"name": "shortest_path", "num_data": 60},
        "problem": {"train_ratio": 0.6, "val_ratio": 0.2, "seed": 1, "verbose": False},
        "decision_maker": {
            "name": "SPO+ linear",
            "loss_function_str": "SALT",
            "loss_function_kwargs": {"base_loss": "tailored", "cost_per_instance": cost_per_instance},
            "learning_rate": 0.01,
        },
        "runner": {"num_epochs": 1, "use_wandb": False},
        "pretraining": {
            "cost_per_instance": cost_per_instance,
            "decision_maker": {
                "loss_function_str": "SALT",
                "loss_function_kwargs": {"base_loss": "tailored"},
                "learning_rate": 0.01,
                "predictor_kwargs": {"num_hidden_layers": 0},
            },
            "runner": {"num_epochs": 1, "use_wandb": False},
        },
        "tailored": {},
    }


def _problem(verbose=False):
    model, _ = make_model("shortest_path")
    data, _ = get_data("shortest_path", num_data=60)
    return Problem(data_dict=data, opt_model=model, train_ratio=0.6, val_ratio=0.2, seed=1, verbose=verbose)


class TestResolveTailored(unittest.TestCase):
    def test_placeholders(self):
        """Both the SALT base loss and the loss itself can be the placeholder; the input is not changed."""
        salt = {"loss_function_str": "SALT", "loss_function_kwargs": {"base_loss": "tailored"}}
        assert resolve_tailored(salt, "mae")["loss_function_kwargs"]["base_loss"] == "mae"
        assert salt["loss_function_kwargs"]["base_loss"] == "tailored"
        assert resolve_tailored({"loss_function_str": "tailored"}, "mse")["loss_function_str"] == "mse"
        assert resolve_tailored({"loss_function_str": "SPO+"}, "mse") == {"loss_function_str": "SPO+"}


class TestSelectTailoredBaseLoss(unittest.TestCase):
    def test_chooses_lower_validation_regret(self):
        problem = _problem(verbose=True)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = select_tailored_base_loss(problem, _config())
        match = re.search(r"mse ([\d.e+-]+), mae ([\d.e+-]+); chose '(\w+)'", output.getvalue())
        assert match is not None
        mse_regret, mae_regret = float(match.group(1)), float(match.group(2))
        assert result["base_loss"] == ("mse" if mse_regret < mae_regret else "mae")
        assert result["regret"] is None
        assert result["component_times"]["tailored_cost_solve_time"] == 0.0
        assert result["train_time"] == pytest.approx(sum(result["component_times"].values()))

    def test_regret_for_cost_per_instance(self):
        """With the cost per instance, the chosen model's regret covers all train and validation instances in sorted
        order."""
        problem = _problem()
        result = select_tailored_base_loss(problem, _config(cost_per_instance=True))
        idx = np.sort(problem.get_train_and_val_idx())
        data = problem.read_data(idx)
        decision_maker = DifferentiableDecisionMaker(problem, loss_function_str="mse", predictor_kwargs={"num_hidden_layers": 0})
        with torch.no_grad():
            predictions = decision_maker.predictions_to_dict(result["predictor"].forward(data["features"].to(torch.float32)))
        regret, _ = problem.compute_regret(data, predictions)
        assert result["regret"].shape == (len(idx),)
        assert torch.allclose(result["regret"], regret.to(torch.float32), atol=1e-5)


class TestRunWithTailored(unittest.TestCase):
    def test_c_salt_reuses_regret(self):
        """run() resolves the placeholder and passes the selection's regret to the cost per instance."""
        config = _config(cost_per_instance=True)
        original = DifferentiableDecisionMaker.add_cost_per_instance_to_data
        with mock.patch.object(DifferentiableDecisionMaker, "add_cost_per_instance_to_data", autospec=True, side_effect=original) as spy:
            result, details = run(config, return_details=True)
        assert np.isfinite(result)
        assert details["train_time"] > 0
        assert config["decision_maker"]["loss_function_kwargs"]["base_loss"] in ["mse", "mae"]
        assert spy.call_args.kwargs["regret"] is not None

    def test_init_predictor_not_allowed(self):
        with pytest.raises(AssertionError, match="init_predictor"):
            run(_config(), init_predictor=torch.nn.Linear(1, 1))


if __name__ == "__main__":
    unittest.main()
