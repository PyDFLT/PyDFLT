import copy
import time
from typing import Any

import numpy as np
import torch
from optuna.trial import Trial

from pydflt.decision_makers import DifferentiableDecisionMaker
from pydflt.problem import Problem
from pydflt.registries.data import get_data
from pydflt.registries.decision_makers import make_decision_maker
from pydflt.registries.models import make_model
from pydflt.runner import Runner
from pydflt.utils.reproducibility import set_seeds

# Placeholder for the base loss in a decision maker config, resolved by `select_tailored_base_loss` (T of SALT)
TAILORED = "tailored"
TAILORED_CANDIDATES = ["mse", "mae"]


def resolve_tailored(decision_maker_config: dict[str, Any], base_loss: str) -> dict[str, Any]:
    """
    Returns a copy of a decision maker config in which the `tailored` placeholder is replaced by `base_loss`. The
    placeholder can be the base loss of SALT (`loss_function_kwargs: {base_loss: tailored}`) or the loss function
    itself (`loss_function_str: tailored`, for plain MSE or MAE).

    Args:
        decision_maker_config (dict[str, Any]): The decision maker config.
        base_loss (str): The base loss to fill in, "mse" or "mae".

    Returns:
        dict[str, Any]: The resolved copy.
    """
    resolved = copy.deepcopy(decision_maker_config)
    if resolved.get("loss_function_str") == TAILORED:
        resolved["loss_function_str"] = base_loss
    loss_kwargs = resolved.get("loss_function_kwargs") or {}
    if loss_kwargs.get("base_loss") == TAILORED:
        loss_kwargs["base_loss"] = base_loss
    return resolved


def select_tailored_base_loss(problem: Problem, config: dict[str, Any]) -> dict[str, Any]:
    """
    The T of SALT: chooses the base loss (MSE or MAE) with the lower regret on the validation set.

    For each candidate base loss, the `pretraining` block of the config is trained with the `tailored` placeholder
    replaced by that base loss (see `resolve_tailored`). The regret of both trained models is computed on
    all validation instances (on all train and validation instances if there is no validation set), and the base loss
    with the lower mean regret is chosen.

    If the `pretraining` block sets `cost_per_instance`, the regret of the chosen model is completed on all train and
    validation instances and returned, so that the cost per instance reuses the solves of the selection.

    The `tailored` block of the config takes one option:
        - `batch_size` (int): Number of instances per batch of solves. Defaults to the batch size of the pretraining
          decision maker, or 32.

    Args:
        problem (Problem): The problem, shared with the main run.
        config (dict[str, Any]): The full experiment config, with `pretraining` and `tailored` blocks.

    Returns:
        dict[str, Any]: The chosen `base_loss`, its trained `predictor`, its `regret` on the train and validation
            instances in sorted order of their indices (None without cost per instance), the `train_time` (training
            both candidates plus all solves) and `component_times`, the parts of `train_time`.
    """
    assert config.get("pretraining") is not None, "The tailored-error component (T) requires a pretraining block."
    tailored_config = config.get("tailored") or {}
    pretraining_dm_config = config["pretraining"]["decision_maker"]
    batch_size = tailored_config.get("batch_size", pretraining_dm_config.get("batch_size", 32))
    complete_regret = bool(config["pretraining"].get("cost_per_instance", False))
    decision_maker_seed = config["decision_maker"].get("seed", None)
    runner_seed = config["runner"].get("seed", None)

    def report(message: str) -> None:
        if problem.verbose:
            print(f"[tailored] {message}")

    idx = np.sort(problem.get_train_and_val_idx())
    n = len(idx)
    component_times: dict[str, float] = {}

    # Train one model per candidate and predict all train and validation instances (no solves)
    candidates: dict[str, dict[str, Any]] = {}
    for base_loss in TAILORED_CANDIDATES:
        pretrainer = DifferentiableDecisionMaker(problem, seed=decision_maker_seed, **resolve_tailored(pretraining_dm_config, base_loss))
        prerunner = Runner(decision_maker=pretrainer, config=config, seed=runner_seed, **config["pretraining"]["runner"])
        prerunner.run(skip_test=True)
        predictor = pretrainer.best_predictor
        features = problem.read_data(idx)["features"].to(torch.float32).to(pretrainer.device)
        with torch.no_grad():
            predictions = pretrainer.predictions_to_dict(predictor.forward(features))
        component_times[f"tailored_train_time_{base_loss}"] = time.perf_counter() - prerunner.start_time
        candidates[base_loss] = {"predictor": predictor, "predictions": predictions, "regret": np.full(n, np.nan)}

    solve_times = {"tailored_selection_solve_time": 0.0, "tailored_cost_solve_time": 0.0}

    def solve(base_loss: str, positions: np.ndarray, phase: str) -> None:
        start = time.perf_counter()
        for batch_start in range(0, len(positions), batch_size):
            batch_positions = positions[batch_start : batch_start + batch_size]
            data = problem.read_data(idx[batch_positions])
            predictions = {key: value[batch_positions] for key, value in candidates[base_loss]["predictions"].items()}
            regret, _ = problem.compute_regret(data, predictions)
            candidates[base_loss]["regret"][batch_positions] = regret.detach().cpu().numpy()
        solve_times[phase] += time.perf_counter() - start

    mse, mae = TAILORED_CANDIDATES
    positions = np.flatnonzero(np.isin(idx, problem.validation_indices))
    if len(positions) == 0:
        positions = np.arange(n)
    for base_loss in TAILORED_CANDIDATES:
        solve(base_loss, positions, "tailored_selection_solve_time")
    mean_regret = {base_loss: float(candidates[base_loss]["regret"][positions].mean()) for base_loss in TAILORED_CANDIDATES}
    chosen = mse if mean_regret[mse] < mean_regret[mae] else mae
    report(f"validation regret over {len(positions)} instances: mse {mean_regret[mse]:.6g}, mae {mean_regret[mae]:.6g}; chose '{chosen}'.")

    regret = None
    if complete_regret:
        remaining = np.flatnonzero(np.isnan(candidates[chosen]["regret"]))
        solve(chosen, remaining, "tailored_cost_solve_time")
        regret = torch.from_numpy(candidates[chosen]["regret"]).to(torch.float32)

    component_times.update(solve_times)
    return {
        "base_loss": chosen,
        "predictor": candidates[chosen]["predictor"],
        "regret": regret,
        "train_time": sum(component_times.values()),
        "component_times": component_times,
    }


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

    With a `tailored` block in the config, the base loss is chosen first by `select_tailored_base_loss` (the T of
    SALT), which replaces the `tailored` placeholder in the decision maker and pretraining configs. Its chosen model
    is then the pretraining model, its regret is reused for the cost per instance, and its time (training both
    candidates and the solves) is the `prerunner_time`; its parts are logged at epoch 0 as well.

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

    tailored = None
    if config.get("tailored") is not None:
        assert init_predictor is None, "The tailored-error component (T) trains its own predictor, so it cannot be combined with init_predictor."
        tailored = select_tailored_base_loss(problem, config)
        config["decision_maker"] = resolve_tailored(config["decision_maker"], tailored["base_loss"])
        config["pretraining"]["decision_maker"] = resolve_tailored(config["pretraining"]["decision_maker"], tailored["base_loss"])

    decision_maker, config["decision_maker"] = make_decision_maker(problem=problem, **config["decision_maker"])

    prerunner_time = None
    predictor = None
    regret = None
    pretraining_config = config.get("pretraining") or {}
    if tailored is not None:
        predictor = tailored["predictor"]
        prerunner_time = tailored["train_time"]
        regret = tailored["regret"]
    elif init_predictor is not None:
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
            decision_maker.add_cost_per_instance_to_data(predictor, regret=regret, **cost_kwargs)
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
        **(tailored["component_times"] if tailored is not None else {}),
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
