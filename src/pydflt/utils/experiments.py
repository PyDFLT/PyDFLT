import copy
import time
from typing import Any

from optuna.trial import Trial

from pydflt.decision_makers import DifferentiableDecisionMaker
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.reproducibility import set_seeds


def run(
    config: dict[str, Any],
    optuna_trial: Trial | None = None,
    init_predictor: Any | None = None,
    init_predictor_time: float | None = None,
    return_details: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    """
    Executes a complete experiment run based on the provided configuration.

    This function initializes the optimization model, generates data, creates a problem instance,
    sets up the decision maker, and finally runs the experiment using the Runner.
    It also sets global random seeds if specified in the configuration.

    Time spent before the main run counts towards the runner's time budget (`timeout_seconds` and time-based
    early stopping) and is logged at epoch 0: `prerunner_time` (the pretraining run) and `init_time` (the
    decision maker's initialization, recorded when `track_init_time` is set in its config). When the problem is
    created with `track_time`, `problem_init_time` is logged as well, but not counted in the budget.

    The trained pretraining model (or `init_predictor`) initializes the decision maker. When the `pretraining` block
    sets `cost_per_instance`, the same model is the baseline for the cost per instance of the SALT loss (C-SALT):
    `cost_per_instance: true` uses the defaults of `add_cost_per_instance_to_data`, and a dictionary passes its
    arguments, e.g. `{relative_to_loss: false, mixing_weight: 0.4}` for the weights of Lawless and Zhou. Building the
    costs counts towards `init_time`.

    Args:
        config (dict[str, Any]): A dictionary containing the full configuration for the experiment,
                                 including details for 'model', 'data', 'problem', 'decision_maker',
                                 and 'runner'.
        optuna_trial (Optional[Trial]): An Optuna trial object. If provided, the method will report validation
                                        metrics to Optuna and check for pruning.
        init_predictor (Any | None): A trained predictor to use instead of a pretraining run, e.g. the SALT model of
            the same problem and seed when running C-SALT from it. Defaults to None.
        init_predictor_time (float | None): The time it took to train `init_predictor` (e.g. that run's
            `train_time`). It is counted as `prerunner_time`. Defaults to None.
        return_details (bool): If True, also return a dictionary with the trained `predictor` and the run's
            `train_time`. Defaults to False.

    Returns:
        float | tuple[float, dict[str, Any]]: The best validation metric achieved during the run, as returned by
            `Runner.run`, and with `return_details` the dictionary with details.
    """
    if config.get("seed") is not None:
        set_seeds(config["seed"])
    model, config["model"] = make_model(**config["model"])
    data_dict, config["data"] = get_data(**config["data"])
    problem = Problem(data_dict=data_dict, opt_model=model, **config["problem"])

    decision_maker, config["decision_maker"] = make_decision_maker(problem=problem, **config["decision_maker"])

    prerunner_time = None
    predictor = None
    pretraining_config = config.get("pretraining") or {}
    if init_predictor is not None:
        predictor = init_predictor
        prerunner_time = init_predictor_time
    elif config.get("pretraining") is not None:
        assert "decision_maker" in config["pretraining"], "Pretraining requires a decision maker to be specified."
        assert "runner" in config["pretraining"], "Pretraining requires a runner to be specified."
        decision_maker_seed = config["decision_maker"].get("seed", None)
        pretrainer = DifferentiableDecisionMaker(problem, seed=decision_maker_seed, **config["pretraining"]["decision_maker"])
        runner_seed = config["runner"].get("seed", None)
        prerunner = Runner(decision_maker=pretrainer, config=config, seed=runner_seed, **config["pretraining"]["runner"])
        prerunner.run(skip_test=True)
        prerunner_time = time.perf_counter() - prerunner.start_time
        predictor = pretrainer.best_predictor

    if predictor is not None:
        cost_per_instance = pretraining_config.get("cost_per_instance", False)
        if cost_per_instance:
            cost_kwargs = cost_per_instance if isinstance(cost_per_instance, dict) else {}
            decision_maker.add_cost_per_instance_to_data(predictor, **cost_kwargs)
        decision_maker.predictor.load_state_dict(predictor.state_dict())

    init_time = decision_maker.init_time
    start_time = None
    if prerunner_time is not None or init_time is not None:
        start_time = time.perf_counter() - (prerunner_time or 0.0) - (init_time or 0.0)

    runner = Runner(decision_maker=decision_maker, config=config, start_time=start_time, **config["runner"])

    time_metrics = {
        "prerunner_time": prerunner_time,
        "init_time": init_time,
        "problem_init_time": problem.init_time,
        "cost_per_instance_time": getattr(decision_maker, "cost_per_instance_time", None),
        "cost_per_instance_solve_time": getattr(decision_maker, "cost_per_instance_solve_time", None),
    }
    time_metrics = {key: value for key, value in time_metrics.items() if value is not None}
    if time_metrics:
        runner.logger.log_epoch_results([time_metrics], epoch_num=0)

    best_validation_results = runner.run(optuna_trial=optuna_trial)

    if return_details:
        return best_validation_results, {"predictor": decision_maker.predictor, "train_time": runner.train_time}
    return best_validation_results


def update_config(base_config: dict[str, Any], updates_config: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively updates a deep copy of the base dictionary with values from the update dictionary,
    but only for keys that exist in both. If an empty dictionary is provided in `updates_config` for a nested key,
    the corresponding dictionary in the new config will be replaced entirely.

    Args:
        base_config (dict[str, Any]): The original dictionary to be copied and updated.
        updates_config (dict[str, Any]): The dictionary with values and nested dictionaries
                                         to update the new config.

    Returns:
        dict[str, Any]: A new dictionary, which is a deep copy of `base_config`
                        with the `updates_config` applied.
    """
    # Create a deep copy of the base_config to avoid modifying the original
    new_config = copy.deepcopy(base_config)

    for key, value in updates_config.items():
        # Check if the key exists in the new_config and if both values are dictionaries
        if isinstance(value, dict) and (key in new_config) and isinstance(new_config[key], dict):
            if len(value) == 0:
                # If an empty dict is given in updates_config, replace the current dict
                new_config[key] = {}
            else:
                # Recursively update the nested dictionary in the new config
                new_config[key] = update_config(new_config[key], value)
        else:
            # If the value is not a dictionary, directly replace the value in the new config
            new_config[key] = value

    return new_config
