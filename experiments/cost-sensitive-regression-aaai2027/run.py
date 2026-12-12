"""
Run script for the experiments of *Scalable Decision-Focused Learning through Cost-Sensitive Regression* (AAAI 2027), by
Noah Schutte, Senne Berden, Tias Guns, Krzysztof Postek, Neil Yorke-Smith.

Each experiment of the paper is a config in configs/experiments/. A run merges a problem config
(configs/problems/<problem>.yml) with a method: either a loss variant named as in methods.py (e.g. `tailored-SA` for
SALT, `tailored-CSA` for C-SALT, `mse-CS`) or a baseline config (configs/methods/<method>.yml).

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/run.py --experiment component_ablation
    python experiments/cost-sensitive-regression-aaai2027/run.py --experiment main_scale --problems tsp_100 --seeds 0

The main scale experiment needs pre-generated data, see generate_data.py.
"""

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR))

from iterative_cost import run_iterative  # noqa: E402
from methods import is_loss_variant, loss_variant_config, with_cost_per_instance  # noqa: E402
from pydflt.utils.experiments import run, update_config  # noqa: E402

CONFIG_DIR = EXPERIMENT_DIR / "configs"
DATA_DIR = EXPERIMENT_DIR / "data"
EXPERIMENTS = ["main_scale", "component_ablation", "base_loss_ablation", "cost_per_instance_ablation", "cost_per_instance_iterative", "sensitivity"]


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def data_path(problem: str, seed: int) -> Path:
    """Path of the pre-generated data of a problem (see generate_data.py)."""
    return DATA_DIR / f"{problem}_seed={seed}.npz"


def apply_size(config: dict[str, Any], problem: str, size: int) -> None:
    """Sets the size of an ablation problem: grid width, number of items (capacity scaled along) or nodes."""
    if problem == "shortest_path":
        config["model"]["grid"] = [size, size]
        config["data"]["grid"] = [size, size]
    elif problem == "knapsack":
        config["model"]["num_decisions"] = size
        config["model"]["capacity"] = size * 20 / 32  # capacity 20 at 32 items, as in Tang and Khalil
        config["data"]["num_items"] = size
    elif problem == "tsp":
        config["model"]["num_nodes"] = size
        config["data"]["num_nodes"] = size
    else:
        raise ValueError(f"Problem '{problem}' has no size setting.")


def method_updates(method: str, pretraining: dict[str, Any]) -> dict[str, Any]:
    """The config updates of a method: a loss variant (methods.py) or a baseline config (configs/methods)."""
    if is_loss_variant(method):
        return loss_variant_config(method, pretraining)
    updates = load_yaml(CONFIG_DIR / "methods" / f"{method}.yml")
    if updates.pop("_mse_pretraining", False):
        updates["pretraining"] = copy.deepcopy(pretraining)
        updates["pretraining"]["decision_maker"]["loss_function_str"] = "mse"
    return updates


def build_config(experiment: str, problem: str, size: int | None, method: str, seed: int) -> dict[str, Any]:
    """Builds the full run config for one experiment, problem (size), method and seed."""
    config = load_yaml(CONFIG_DIR / "problems" / f"{problem}.yml")
    keys_with_randomization = config.pop("_keys_with_randomization", ["runner", "problem", "decision_maker", "data", "model"])
    pregenerate = config.pop("_pregenerate", False)
    pretraining = config.pop("_pretraining")
    if size is not None:
        apply_size(config, problem, size)

    updates = method_updates(method, pretraining)
    train_on_validation = updates.pop("_train_on_validation", False)
    config = update_config(config, updates)
    if train_on_validation:
        config["problem"]["train_ratio"] += config["problem"]["val_ratio"]
        config["problem"]["val_ratio"] = 0.0

    label = f"{problem}{size}" if size is not None else problem
    config["runner"]["project_name"] = f"csr-aaai2027-{experiment}-{label}".replace("_", "-")
    config["runner"]["experiment_name"] = method
    for key in keys_with_randomization:
        config[key]["seed"] = seed
    if pregenerate:
        path = data_path(problem, seed)
        if not path.exists():
            command = f"python experiments/{EXPERIMENT_DIR.name}/generate_data.py --problems {problem} --seeds {seed}"
            raise FileNotFoundError(f"{path} not found. Generate it first: {command}")
        config["data"] = {"name": "load_data_from_npz", "path": str(path)}
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the experiments of Scalable Decision-Focused Learning through Cost-Sensitive Regression (AAAI 2027).")
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--problems", nargs="+", default=None, help="Only these problems of the experiment, e.g. tsp_100 knapsack.")
    parser.add_argument("--sizes", nargs="+", type=int, default=None, help="Only these sizes (ablation problems).")
    parser.add_argument("--methods", nargs="+", default=None, help="Run these methods instead of the experiment's.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Run these seeds instead of the experiment's.")
    parser.add_argument("--wandb", action="store_true", help="Also log to Weights & Biases (after `wandb login`).")
    parser.add_argument("--dry-run", action="store_true", help="Print the runs without running them.")
    args = parser.parse_args()

    experiment_config = load_yaml(CONFIG_DIR / "experiments" / f"{args.experiment}.yml")
    seeds = args.seeds or experiment_config["seeds"]
    chain = set(experiment_config.get("chain_cost_per_instance", []))

    for run_spec in experiment_config["runs"]:
        problem = run_spec["problem"]
        if args.problems is not None and problem not in args.problems:
            continue
        sizes = [size for size in run_spec.get("sizes", [None]) if args.sizes is None or size in args.sizes]
        methods = args.methods or run_spec["methods"] + experiment_config.get("baselines", [])
        for size in sizes:
            for method in methods:
                for seed in seeds:
                    print(f"[{args.experiment}] {problem}{size or ''} {method} seed {seed}")
                    if args.dry_run:
                        continue
                    config = build_config(args.experiment, problem, size, method, seed)
                    config["runner"]["use_wandb"] = args.wandb
                    iterative = config.pop("iterative", None)
                    if iterative is not None:
                        run_iterative(config, **iterative)
                    elif method in chain:
                        # C-SALT from the trained SALT model; the SALT training time counts as its pretraining time
                        _, details = run(config, return_details=True)
                        cost_config = build_config(args.experiment, problem, size, with_cost_per_instance(method), seed)
                        cost_config["runner"]["use_wandb"] = config["runner"]["use_wandb"]
                        run(cost_config, init_predictor=details["predictor"], init_predictor_time=details["train_time"])
                    else:
                        run(config)


if __name__ == "__main__":
    main()
