"""
Iterative versions of the cost per instance (appendix of the paper). They are only used in this experiment, so they
live here rather than in the package.

The model is trained `iterations` times on the same problem. The first time without costs; every next time with the
cost per instance computed from the model of the previous round. With `ensemble`, that model is the weighted average
of the newly trained model and the previous average (weight i / (i + 1) on the new model in round i, as in the paper
runs); otherwise it is the newly trained model. After each round the model is evaluated on the validation set, and the
best one is tested.

Each round is logged as its own run (`<method>_iteration_<i>`), and the whole procedure as `<method>`, with the
validation results per round at epochs 0 to iterations - 1 and the test results at the last epoch.
"""

import copy
import time
from typing import Any

import numpy as np
import torch
from pydflt.logger import Logger
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.reproducibility import set_seeds


def average_linear_predictors(first: torch.nn.Module, second: torch.nn.Module, weight_first: float) -> torch.nn.Module:
    """
    Averages two predictors of the same linear architecture by their parameters, which for linear models equals
    averaging their predictions.
    """
    averaged = copy.deepcopy(first)
    second_state = second.state_dict()
    state = {
        key: weight_first * value + (1 - weight_first) * second_state[key] if torch.is_floating_point(value) else value
        for key, value in first.state_dict().items()
    }
    averaged.load_state_dict(state)
    return averaged


def _mean_metric(results: list[dict[str, Any]], key: str) -> float:
    """Mean of a metric over the batches of an epoch, weighted by batch size as in the Logger."""
    pairs = [(np.mean(batch[key]), batch.get("batch_size", 1.0)) for batch in results if key in batch]
    if not pairs:
        return np.inf
    values, weights = np.array(pairs, dtype=float).T
    return float((values * weights).sum() / weights.sum())


def run_iterative(config: dict[str, Any], iterations: int = 10, ensemble: bool = False, cost_per_instance: dict[str, Any] | None = None) -> float:
    """
    Runs the iterative (or ensemble) cost per instance.

    Args:
        config (dict[str, Any]): The run config, with a SALT loss that has `cost_per_instance=True`.
        iterations (int): Number of training rounds. Defaults to 10.
        ensemble (bool): Compute the costs from the average of all models so far instead of the last one.
            Defaults to False.
        cost_per_instance (dict[str, Any] | None): Arguments of `add_cost_per_instance_to_data`, e.g. those of Lawless
            and Zhou. Defaults to None (our cost per instance).

    Returns:
        float: The best validation result over the rounds.
    """
    predictor_kwargs = config["decision_maker"].get("predictor_kwargs") or {}
    if ensemble and predictor_kwargs.get("num_hidden_layers", 0) != 0:
        raise ValueError("The ensemble averages parameters, which requires linear predictors.")
    if config.get("seed") is not None:
        set_seeds(config["seed"])
    model, config["model"] = make_model(**config["model"])
    data_dict, config["data"] = get_data(**config["data"])
    problem = Problem(data_dict=data_dict, opt_model=model, **config["problem"])
    runner_config = copy.deepcopy(config["runner"])
    method = runner_config.pop("experiment_name")
    idx = np.sort(problem.get_train_and_val_idx())

    start_time = time.perf_counter()
    combined, best, best_validation = None, None, np.inf
    validation_results = []
    for i in range(iterations):
        decision_maker, _ = make_decision_maker(problem=problem, **copy.deepcopy(config["decision_maker"]))
        if combined is None:
            problem.dataset.add_data("cost_per_instance", torch.ones(len(idx)), indices=idx)
        else:
            decision_maker.add_cost_per_instance_to_data(combined, **(cost_per_instance or {}))
        runner = Runner(decision_maker=decision_maker, config=config, experiment_name=f"{method}_iteration_{i}", **runner_config)
        runner.run()

        trained = copy.deepcopy(decision_maker.predictor)
        combined = average_linear_predictors(trained, combined, weight_first=i / (i + 1)) if ensemble and combined is not None else trained
        decision_maker.predictor = combined
        results = decision_maker.run_epoch(mode="validation", epoch_num=i, metrics=runner.val_metrics)
        validation_results.append(results)
        value = _mean_metric(results, f"validation/{runner.main_metric}")
        if value < best_validation:
            best, best_validation = copy.deepcopy(combined), value
    train_time = time.perf_counter() - start_time

    decision_maker.predictor = best
    test_results = decision_maker.run_epoch(mode="test", epoch_num=iterations, metrics=runner.test_metrics)

    logger = Logger(
        experiment_name=method,
        project_name=runner_config.get("project_name", "-"),
        config=config,
        use_wandb=runner_config.get("use_wandb", False),
        experiments_folder=runner_config.get("experiments_folder", "results/"),
        main_metric=runner.main_metric,
        store_min_and_max=runner_config.get("store_min_and_max", False),
    )
    for i, results in enumerate(validation_results):
        logger.log_epoch_results(results, epoch_num=i)
    logger.log_epoch_results([{"train_time": train_time}], epoch_num=iterations)
    logger.log_epoch_results(test_results, epoch_num=iterations)
    logger.finish()
    return best_validation
