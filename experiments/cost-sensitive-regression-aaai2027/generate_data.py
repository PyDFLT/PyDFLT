"""
Pre-generates the data of the main scale experiment: the instances and their optimal decisions and objectives, which
take long to solve at these sizes and are shared by all methods. Each problem config with `_pregenerate: true` is
generated from its `data` block and stored at data/<problem>_seed=<seed>.npz, which run.py loads.

The paper used a solver time limit of 300 seconds per instance here (--time-limit).

Usage (from the repository root):
    python experiments/cost-sensitive-regression-aaai2027/generate_data.py --problems knapsack_100 tsp_100 --seeds 0 1 2
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR))

from pydflt.problem import Problem  # noqa: E402
from pydflt.registries.data import get_data  # noqa: E402
from pydflt.registries.models import make_model  # noqa: E402
from run import CONFIG_DIR, data_path, load_yaml  # noqa: E402

SCALE_PROBLEMS = [f"knapsack_{n}" for n in (100, 250, 500, 1000)] + [f"tsp_{n}" for n in (100, 250, 500, 1000)] + [f"cvrp_{n}" for n in (20, 30, 40)]


def generate(problem: str, seed: int, time_limit: float | None, overwrite: bool = False) -> Path:
    """Generates and stores the data of one problem and seed. Returns the path."""
    path = data_path(problem, seed)
    if path.exists() and not overwrite:
        print(f"{path} exists, skipping.")
        return path
    config = load_yaml(CONFIG_DIR / "problems" / f"{problem}.yml")
    assert config.get("_pregenerate", False), f"{problem} is not a pre-generated problem."
    model_config = copy.deepcopy(config["model"])
    if "model" in config.get("_keys_with_randomization", []):
        model_config["seed"] = seed
    if time_limit is not None:
        model_config["time_limit"] = time_limit
    model, _ = make_model(**model_config)
    data_dict, _ = get_data(**{**config["data"], "seed": seed})
    problem_instance = Problem(
        data_dict=data_dict,
        opt_model=model,
        train_ratio=config["problem"]["train_ratio"],
        val_ratio=config["problem"]["val_ratio"],
        compute_optimal_decisions=True,
        compute_optimal_objectives=True,
        seed=seed,
        verbose=True,
    )
    to_store = {}
    for key, value in problem_instance.dataset.data_dict.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        elif isinstance(value, list):
            value = np.array(value, dtype=object)
        to_store[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **to_store)
    print(f"Saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-generate the data of the main scale experiment.")
    parser.add_argument("--problems", nargs="+", default=SCALE_PROBLEMS, help="Problems to generate. Defaults to all scale problems.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--time-limit", type=float, default=300, help="Solver time limit per instance in seconds.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for problem in args.problems:
        for seed in args.seeds:
            generate(problem, seed, args.time_limit, args.overwrite)


if __name__ == "__main__":
    main()
