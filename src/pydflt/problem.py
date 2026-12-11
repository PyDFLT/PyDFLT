import copy
import random
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from scipy.spatial import distance

from pydflt.abstract_models.base import OptimizationModel
from pydflt.dataset import DFLDataset


class Problem:
    """
    Manages a decision-focused learning (DFL) problem encapsulating the dataset (`DFLDataset`) and an
    optimization model (`OptimizationModel`). It is responsible for:

    - Splitting the data into training, validation, and test sets.
    - Standardizing features if specified.
    - Computing optimal decisions and objectives for the dataset instances,
      potentially using a k-NN robust approach if configured.
    - Providing an interface to access data batches for different modes (train/val/test).
    - Delegating solving, objective calculation, and evaluation tasks to the `OptimizationModel`.

    Attributes:
        mode (Optional[str]): The current operational mode of the problem instance
            (e.g., 'train', 'validation', 'test').
        train_indices (Optional[np.ndarray]): Indices for the training dataset.
        validation_indices (Optional[np.ndarray]): Indices for the validation dataset.
        test_indices (Optional[np.ndarray]): Indices for the test dataset.
        opt_model (OptimizationModel): The optimization model associated with the problem.
        num_vars (int): Number of decision variables in the optimization model.
        num_features (int): Number of features in the input data.
        param_to_predict_shapes (Dict[str, Tuple]): Shapes of the parameters to be predicted
            by a machine learning model, as defined in `opt_model`.
        num_predictions (int): Total number of scalar values to be predicted, derived
            from `param_to_predict_shapes`.
        dataset (DFLDataset): The dataset object holding all problem instances.
        train_ratio (float): Proportion of the dataset to use for training.
        val_ratio (float): Proportion of the dataset to use for validation.
        compute_optimal_decisions (bool, optional): If True, computes and stores the
            optimal decisions for each instance in the dataset. Defaults to True.
        time_respecting_split (bool): Whether to perform a time-respecting split (no shuffling before splitting).
        knn_robust_loss (int, optional): If greater than 0, enables k-NN robust loss
            computation for the training set, using this value as the number of neighbours 'k'.
            This involves finding k-nearest neighbors to perturb parameters for robust
            decision-making. Defaults to 0 (disabled).
        mode_to_indices (dict[str, np.ndarray]): A dictionary mapping mode strings
            ('train', 'validation', 'test') to their corresponding data indices.
        total_num_samples (int): Total number of samples in the dataset.
        all_indices (np.ndarray): An array of all indices from 0 to num_samples-1.
        train_size (int): Number of samples in the training set.
        validation_size (int): Number of samples in the validation set.
        test_size (int): Number of samples in the test set.
    """

    mode: str | None = None
    train_indices: np.ndarray | None = None
    validation_indices: np.ndarray | None = None
    test_indices: np.ndarray | None = None

    def __init__(
        self,
        data_dict: dict[str, np.ndarray],
        opt_model: OptimizationModel,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        compute_optimal_decisions: bool = True,
        compute_optimal_objectives: bool = True,
        standardize_features: bool = False,
        time_respecting_split: bool = False,
        knn_robust_loss: int = 0,
        knn_robust_loss_weight: float = 0.0,
        pyepo_solve_ratio: float = 1.0,
        pyepo_init_pool_from_optimal: bool = True,
        cache_at_val: bool = False,
        seed: int | None = None,
        verbose: bool = True,
        track_time: bool = False,
    ):
        """
        Initializes the Problem instance.

        Args:
            data_dict (dict[str, np.ndarray]): A dictionary where keys are string identifiers
                (e.g., 'features', 'costs') and values are NumPy arrays. It *must* include a 'features' key.
            opt_model (OptimizationModel): An instance of an optimization model that defines
                the problem structure, parameters to predict, and solving logic.
            train_ratio (float, optional): Proportion of the dataset to allocate for training. Defaults to 0.7.
            val_ratio (float, optional): Proportion of the dataset to allocate for validation. Defaults to 0.15.
                The test ratio is defined as 1 - train_ratio - val_ratio.
            compute_optimal_decisions (bool, optional): If True, computes and stores the
                optimal decisions for each instance in the dataset. Defaults to True.
            compute_optimal_objectives (bool, optional): If True, computes and stores the
                optimal objective values for each instance. Requires `compute_optimal_decisions`
                to be True if not using k-NN robust loss. Defaults to True.
            standardize_features (bool, optional): If True, standardizes the 'features' data
                (mean 0, std 1). Defaults to False.
            time_respecting_split (bool, optional): If True, data is split chronologically
                without shuffling. Useful for time-series data. Defaults to False.
            knn_robust_loss (int, optional): If greater than 0, enables k-NN robust loss
                computation for the training set, using this value as the number of neighbours 'k'.
                This involves finding k-nearest neighbors to perturb parameters for robust
                decision-making. Defaults to 0 (disabled).
            knn_robust_loss_weight (float, optional): The weight used when combining
                an instance's original parameters with its neighbors' parameters for k-NN
                robust loss. `perturbed_param = weight * original_param + (1 - weight) * neighbor_param`.
                Defaults to 0.0.
            seed (int | None, optional): Seed for random number generators (NumPy and Python's random)
                to ensure reproducibility in data splitting and other stochastic processes.
                Defaults to None (no explicit seed set).
            verbose (bool): If True, print status messages to the console.
            track_time (bool, optional): If True, stores the time in seconds spent in this initialization
                (including computing optimal decisions and splitting) in `self.init_time`. Otherwise
                `self.init_time` is None. Defaults to False.

        """
        init_start = time.perf_counter() if track_time else None
        assert "features" in data_dict, "Data dictionary must contain features key."
        assert isinstance(data_dict["features"], np.ndarray), "Specified features must be a NumPy array."
        assert data_dict["features"].ndim == 2, "Features have to be 2 dimensional"

        # Save optimization model related things
        self.opt_model = opt_model
        self.num_vars = self.opt_model.num_vars
        self.num_features = data_dict["features"].shape[1]
        self.param_to_predict_shapes = self.opt_model.param_to_predict_shapes
        self.num_predictions = self.opt_model.num_predictions

        # Wrap the data into the dataset class
        self.dataset = DFLDataset(data_dict)

        # Set other attributes
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.time_respecting_split = time_respecting_split
        self.compute_optimal_decisions = compute_optimal_decisions
        self.compute_optimal_objectives = compute_optimal_objectives
        self.knn_robust_loss = knn_robust_loss
        self.verbose = verbose
        self.pyepo_solve_ratio = pyepo_solve_ratio
        if (self.pyepo_solve_ratio < 0) or (self.pyepo_solve_ratio > 1):
            raise ValueError(f"Invalid pyepo_solve_ratio {self.pyepo_solve_ratio}. It should be between 0 and 1.")
        self.pyepo_init_pool_from_optimal = pyepo_init_pool_from_optimal
        self.cache_at_val = cache_at_val
        self.solution_pool: np.ndarray | None = None
        self._pyepo_modules: list[Any] = []
        self._train_seed = seed

        # standardize features
        if standardize_features:
            self._standardize_features()

        # Add optimal decisions before splitting
        if compute_optimal_decisions and knn_robust_loss == 0:
            self._add_optimal_decisions(compute_optimal_objectives)

        # Take care of the train/val/test splits
        self.mode_to_indices = {}
        self.total_num_samples = self.dataset.num_samples
        self.all_indices = np.arange(self.total_num_samples)
        self.train_size = round(self.total_num_samples * self.train_ratio)
        self.validation_size = round(self.total_num_samples * self.val_ratio)
        self.test_size = self.total_num_samples - self.train_size - self.validation_size
        assert (
            self.train_size + self.validation_size + self.test_size == self.total_num_samples
        ), "Train, validation, and test sizes should add up to total number of samples!"
        assert self.train_size > 0, "Train set cannot be empty."

        self.split_dataset(seed)

        if knn_robust_loss > 0:
            self._add_optimal_decisions_knn(compute_optimal_objectives, knn_robust_loss, knn_robust_loss_weight)

        if self.pyepo_solve_ratio < 1:
            self._initialize_solution_pool(self.pyepo_init_pool_from_optimal)

        self.init_time: float | None = time.perf_counter() - init_start if init_start is not None else None

    def _print_message(self, message: str) -> None:
        """
        Prints a message to the console if verbose mode is enabled.

        Args:
            message (str): The message to be printed.
        """
        if self.verbose:
            print(message)

    def _add_optimal_decisions(self, save_optimal_objectives: bool) -> None:
        """
        Computes optimal decisions and, optionally, their objective values for all instances in the dataset.
        The results are added to `self.dataset`. It solves the optimization problem for each instance using its
        true parameters as provided in `self.dataset.data_dict`.

        Args:
            save_optimal_objectives (bool): If True, also computes and stores the objective
                values corresponding to these optimal decisions.
        """
        self._print_message("Computing optimal decisions for the entire dataset...")
        optimal_decisions = self.solve(self.dataset.data_dict)
        self.dataset.add_data("optimal", optimal_decisions)
        self._print_message("Optimal decisions computed and added to dataset.")
        if save_optimal_objectives:
            self._print_message("Computing optimal objectives for the entire dataset...")
            optimal_objectives = self.get_objective(self.dataset.data_dict, optimal_decisions)
            self.dataset.add_data("objective_optimal", optimal_objectives)
            self._print_message("Optimal objectives computed and added to dataset.")

    def _add_optimal_decisions_knn(self, save_optimal_objectives: bool, k: int, weight: float) -> None:
        """
        Computes k-NN robust optimal decisions for the training set and 'normal' optimal
        decisions for validation and test sets. Optionally computes corresponding objectives.
        Results are added to `self.dataset`.

        For each training instance, this method identifies its k-nearest neighbors based on
        features. It then creates `k` perturbed versions of the instance's optimization parameters
        by blending them with each neighbor's parameters. The optimization problem is solved
        for these `k` perturbed scenarios, and the resulting decisions are averaged to get
        the k-NN robust optimal decision for the original training instance. Reference:
        Robust Losses for Decision-Focused Learning. N. Schutte, K. Postek, N. Yorke-Smith.
        https://doi.org/10.24963/ijcai.2024/538

        Args:
            save_optimal_objectives (bool): If True, computes and stores the objective values.
                For training instances, this is the average objective over the k perturbed scenarios.
            k (int): The number of nearest neighbors to consider for robustness.
            weight (float): The weight for combining original and neighbor parameters.
                           `perturbed = weight * original + (1 - weight) * neighbor`.
        """
        # First check if there is enough data
        num_training_data = len(self.dataset[self.train_indices]["features"])
        assert num_training_data > k, f"When non-zero, knn_robust_loss ({k}) needs to be greater than num_training_data ({num_training_data})"

        self._print_message(f"Computing k-NN robust optimal decisions (k={k}, weight={weight})...")
        # First we add optimal decisions for validation and test
        val_test_indices = np.concatenate((self.validation_indices, self.test_indices))
        assert len(val_test_indices) > 0, "Validation and test sets cannot both be empty when using k-NN robust loss."
        self._print_message("Computing optimal decisions for validation and test sets...")
        val_test_data_batch = self.dataset[val_test_indices]
        optimal_decisions_val_test = self.solve(val_test_data_batch)
        if save_optimal_objectives:
            optimal_objectives_val_test = self.get_objective(val_test_data_batch, optimal_decisions_val_test)
        else:
            optimal_objectives_val_test = None

        # Now we add optimal decisions for train
        self._print_message("Processing training set for k-NN robust losses...")
        train_data_batch = self.dataset[self.train_indices]
        distances = distance.cdist(train_data_batch["features"], train_data_batch["features"], "euclidean")
        indexes = distances.argpartition(k)[:, :k]

        param_to_predict_knn_dict = {}
        for param_to_predict in self.opt_model.param_to_predict_names:
            param_to_predict_knn_dict[param_to_predict] = torch.zeros(
                (
                    len(self.train_indices),
                    *self.opt_model.param_to_predict_shapes[param_to_predict],
                    k,
                ),
                dtype=torch.float32,
            )

        # Find k nearest neighbours
        for i in range(train_data_batch["features"].shape[0]):
            knns = indexes[i, :]
            random.shuffle(knns)
            for (
                param_to_predict,
                param_to_predict_knn,
            ) in param_to_predict_knn_dict.items():
                param_to_predict_knn[i, :, :] = (
                    weight * train_data_batch[param_to_predict][i, :].reshape((-1, 1)) + (1 - weight) * train_data_batch[param_to_predict][knns, :].T
                )

        # Get k optimal decisions for the whole training dataset
        train_dataset = copy.deepcopy(train_data_batch)
        optimal_decisions_list = []
        optimal_objectives_list = []
        for i in range(k):
            for param_to_predict in self.opt_model.param_to_predict_names:
                train_dataset[param_to_predict] = param_to_predict_knn_dict[param_to_predict][:, :, i]
            optimal_decisions_i = self.solve(train_dataset)
            optimal_decisions_list.append(optimal_decisions_i)
            if save_optimal_objectives:
                optimal_objectives_list.append(self.get_objective(train_dataset, optimal_decisions_i))

        # Compute the average
        optimal_decisions_train = {}
        optimal_objectives_train = torch.zeros(len(self.train_indices), dtype=torch.float32)
        for i in range(k):
            if save_optimal_objectives:
                optimal_objectives_train += optimal_objectives_list[i] / k
            for key, decisions in optimal_decisions_list[i].items():
                if key in optimal_decisions_train:
                    optimal_decisions_train[key] += decisions / k
                else:
                    optimal_decisions_train[key] = decisions / k

        if save_optimal_objectives:
            optimal_objectives_total = torch.zeros(self.dataset.num_samples, dtype=torch.float32)
            optimal_objectives_total[self.train_indices] = optimal_objectives_train
            optimal_objectives_total[torch.from_numpy(val_test_indices).long()] = optimal_objectives_val_test
            self.dataset.add_data("objective_optimal", optimal_objectives_total)

        decisions_dict = {}
        for name in self.opt_model.var_names:
            var_shape = self.opt_model.var_shapes[name]
            decisions_dict[name] = torch.zeros((self.dataset.num_samples, *var_shape), dtype=torch.float32)
            decisions_dict[name][self.train_indices] = optimal_decisions_train[name]
            decisions_dict[name][val_test_indices] = optimal_decisions_val_test[name]
        self.dataset.add_data("optimal", decisions_dict)

        self._print_message("k-NN robust decisions (train) and 'normal' optimal decisions (val/test) added to dataset.")

    def _initialize_solution_pool(self, use_optimal: bool) -> None:
        """
        Initializes the solution pool used for PyEPO loss caching.
        """
        if use_optimal:
            self._initialize_solution_pool_from_optimal()

        if self.solution_pool is None or self.solution_pool.size == 0:
            raise ValueError(
                "PyEPO caching is enabled but no solutions are available in the solution pool. "
                "Enable compute_optimal_decisions or add solutions via add_solutions_to_pool()."
            )

    def ensure_solution_pool(self) -> None:
        """
        Ensures the PyEPO solution pool is initialized.
        """
        if self.solution_pool is None or self.solution_pool.size == 0:
            self._initialize_solution_pool(self.pyepo_init_pool_from_optimal)

    def _initialize_solution_pool_from_optimal(self) -> None:
        for name in self.opt_model.var_names:
            key = f"{name}_optimal"
            if key not in self.dataset.keys:
                raise ValueError("Optimal decisions are required to initialize the PyEPO solution pool, " "but they are not available in the dataset.")
        if self.cache_at_val:
            idx = self.get_train_idx()
        else:
            idx = self.get_train_and_val_idx()
        data_batch = self.dataset[idx]
        decisions_batch = {name: data_batch[f"{name}_optimal"] for name in self.opt_model.var_names}
        self.solution_pool = self._decisions_to_flat_array(decisions_batch)
        self.solution_pool = np.unique(self.solution_pool, axis=0)

    def add_solutions_to_pool(self, solutions: dict[str, torch.Tensor] | torch.Tensor | np.ndarray) -> None:
        """
        Adds solutions to the PyEPO solution pool.
        """
        if isinstance(solutions, dict):
            flat = self._decisions_to_flat_array(solutions)
        else:
            flat = self._to_numpy_array(solutions)
            if flat.ndim == 1:
                flat = flat.reshape(1, -1)

        if self.solution_pool is None:
            self.solution_pool = flat
        else:
            self.solution_pool = np.unique(np.concatenate((self.solution_pool, flat), axis=0), axis=0)

        self._sync_solution_pool()

    def get_solution_pool(self) -> np.ndarray | None:
        """
        Returns the current PyEPO solution pool.
        """
        return self.solution_pool

    def register_pyepo_module(self, module: Any) -> None:
        """
        Registers a PyEPO optModule to keep solution pools synchronized.
        """
        if module in self._pyepo_modules:
            return
        self._pyepo_modules.append(module)
        if getattr(module, "_pydflt_solpool_hooked", False):
            return
        original_update = module._update_solution_pool

        def _wrapped_update(sol):
            original_update(sol)
            self.add_solutions_to_pool(sol)

        module._update_solution_pool = _wrapped_update
        module._pydflt_solpool_hooked = True
        self._sync_solution_pool()

    def _sync_solution_pool(self) -> None:
        if not self._pyepo_modules:
            return
        for module in self._pyepo_modules:
            module.solpool = self.solution_pool

    def _to_numpy_array(self, value: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value
        raise TypeError(f"Unsupported solution type: {type(value)}")

    def _decisions_to_flat_array(self, decisions_batch: dict[str, torch.Tensor | np.ndarray]) -> np.ndarray:
        flats = []
        for var_name in self.opt_model.var_names:
            var_values = decisions_batch[var_name]
            var_np = self._to_numpy_array(var_values)
            flats.append(var_np.reshape(var_np.shape[0], -1))
        return np.concatenate(flats, axis=1)

    def split_dataset(self, seed: int | None = None) -> None:
        """
        Splits the dataset indices into training, validation, and test sets.

        The split is based on `self.train_ratio` and `self.val_ratio`.
        If `self.time_respecting_split` is False, indices are shuffled before splitting.
        Sets `self.train_indices`, `self.validation_indices`, `self.test_indices`,
        and populates `self.mode_to_indices`.

        Args:
            seed (int | None, optional): A seed for NumPy's random number generator
                to ensure reproducible shuffling and splitting. If None, a fresh
                unseeded generator is used (non-deterministic). Defaults to None.
        """
        self._train_seed = seed

        if seed is not None:
            rng = np.random.default_rng(seed)
            random.seed(seed)
        else:
            rng = np.random.default_rng()

        if not self.time_respecting_split:
            self._print_message("Shuffling indices before splitting...")
            rng.shuffle(self.all_indices)

        self.train_indices = self.all_indices[: self.train_size]
        self.validation_indices = self.all_indices[self.train_size : self.train_size + self.validation_size]
        self.test_indices = self.all_indices[self.train_size + self.validation_size :]

        self.mode_to_indices["train"] = self.train_indices
        self.mode_to_indices["validation"] = self.validation_indices
        self.mode_to_indices["test"] = self.test_indices

        self._print_message(
            f"Dataset split completed: Train={len(self.train_indices)}, Validation={len(self.validation_indices)}, " f"Test={len(self.test_indices)}"
        )

    def _standardize_features(self) -> None:
        """
        Standardizes the 'features' in the dataset to have zero mean and unit standard deviation.
        Standardization statistics (mean, std) are computed across all samples in the dataset.
        The 'features' field in `self.dataset` is updated in-place.
        """
        feature_data = self.dataset[:]["features"]
        feature_data_float = feature_data.float()
        means = feature_data_float.mean(dim=0)
        stds = feature_data_float.std(dim=0)
        stds[stds == 0] = 1e-8  # Ensure no division by 0
        standardized = (feature_data_float - means) / stds
        self.dataset.add_data("features", standardized)
        self._print_message("Features standardized (mean 0, std 1).")

    def set_mode(self, mode: str) -> None:
        """
        Sets the current operational mode of the Problem instance. This determines which subset of data
        (train, validation, or test) is used by methods like `generate_batch_indices`.

        Args:
            mode (str): The mode to set. Must be one of 'train', 'validation', or 'test'.
        """
        assert self.train_indices is not None, "Split dataset before setting mode!"
        assert mode in [
            "train",
            "validation",
            "test",
        ], "Mode must be train, validation, or test!"
        self.mode = mode
        self._print_message(f"Problem mode set to: {self.mode}")

    def generate_batch_indices(self, batch_size: int, epoch: int = 0) -> list[np.ndarray]:
        """
        Generates a list of index arrays (batches) for the currently set mode. Not that for the 'train' mode,
        the indices are shuffled before being divided into batches. The last batch may be smaller if the number of
        indices is not perfectly divisible by `batch_size`.

        Args:
            batch_size (int): The desired number of samples per batch.
            epoch (int): Current epoch number, used to seed the shuffle RNG for reproducibility. Defaults to 0.

        Returns:
            list[np.ndarray]: A list of NumPy arrays, where each array contains the indices for one batch.
                Returns an empty list if the current mode has no indices.
        """
        assert self.train_indices is not None, "Split dataset before trying to sample!"
        assert self.mode in [
            "train",
            "validation",
            "test",
        ], "Set mode to train, validation, or test before sampling!"
        if self.mode == "train":
            indices_to_use = np.copy(self.train_indices)
            rng = np.random.default_rng(self._train_seed + epoch if self._train_seed is not None else None)
            rng.shuffle(indices_to_use)
        elif self.mode == "validation":
            indices_to_use = np.copy(self.validation_indices)
        else:
            indices_to_use = np.copy(self.test_indices)

        batch_indices = [indices_to_use[i : i + batch_size] for i in range(0, len(indices_to_use), batch_size)]

        return batch_indices

    def read_data(self, idx: int | slice | list[int] | np.ndarray) -> dict[str, torch.Tensor]:
        """
        Retrieves data from the dataset for the specified indices. This is a direct wrapper around the
        `DFLDataset`'s `__getitem__` method.

        Args:
            idx (int | slice | list[int] | np.ndarray): The index, slice, or list/array of indices for which to
            retrieve data.

        Returns:
            dict[str, torch.Tensor]: A dictionary where keys are data field names (e.g., 'features', 'costs') and
                values are the corresponding torch.Tensor data for the requested indices.
        """
        data = self.dataset[idx]

        def _pad_ragged(name: str) -> None:
            if name not in data or not isinstance(data[name], list):
                return
            items = data[name]
            if isinstance(idx, int | np.integer):
                if items is None:
                    data[name] = torch.zeros((0, self.opt_model.num_vars), dtype=torch.float32)
                    return
                if items:
                    item_array = np.asarray(items, dtype=np.float32)
                    if item_array.ndim < 2:
                        data[name] = torch.zeros((0, self.opt_model.num_vars), dtype=torch.float32)
                    else:
                        data[name] = torch.from_numpy(item_array).to(torch.float32)
                else:
                    data[name] = torch.zeros((0, self.opt_model.num_vars), dtype=torch.float32)
                return

            batch_size = len(items)
            max_rows = max(
                (np.asarray(item).shape[0] for item in items if item is not None and np.asarray(item).ndim > 0),
                default=0,
            )
            num_vars = self.opt_model.num_vars
            padded = torch.zeros((batch_size, max_rows, num_vars), dtype=torch.float32)
            for i, item in enumerate(items):
                if item is None:
                    continue
                item_array = np.asarray(item, dtype=np.float32)
                if item_array.ndim < 2:
                    continue
                padded[i, : item_array.shape[0], : item_array.shape[1]] = torch.from_numpy(item_array).to(torch.float32)
            data[name] = padded

        _pad_ragged("bctr")
        _pad_ragged("adjver")

        return data

    def solve(self, data_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Solves the optimization problem for a given batch of data. This method delegates the actual solving process
        to the `solve_batch` method of the `self.opt_model` (OptimizationModel).

        Args:
            data_batch (dict[str, torch.Tensor]): A dictionary containing the data required
                by the optimization model to define the problem instances for the batch.
                Keys are parameter names (e.g., 'costs') and values are torch.Tensors.

        Returns:
            dict[str, torch.Tensor]: A dictionary where keys are decision variable names
                and values are torch.Tensors representing the optimal decisions for the batch.
        """
        decisions_dict = self.opt_model.solve_batch(data_batch)
        return decisions_dict

    def add_per_instance_data(
        self,
        compute: Callable[[dict[str, torch.Tensor]], dict[str, Any]],
        batch_size: int = 32,
        message: str | None = None,
    ) -> None:
        """
        Computes extra data for every train and validation instance, in batches, and stores it in the dataset. Test
        instances are left empty, since such data is only used by training losses (e.g. sensitivity ranges or binding
        constraints).

        Args:
            compute (Callable): Maps a data batch to a dictionary of dataset keys and the data to store for the batch
                (a tensor, a list or a dictionary of tensors, as accepted by `DFLDataset.add_data`).
            batch_size (int): Number of instances per call of `compute`. Defaults to 32.
            message (str | None): Printed before starting, if verbose. Defaults to None.
        """
        idx = np.sort(self.get_train_and_val_idx())
        if message is not None:
            self._print_message(message)
        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start : start + batch_size]
            for key, value in compute(self.read_data(batch_idx)).items():
                self.dataset.add_data(key, value, indices=batch_idx)

    def compute_regret(
        self,
        data_batch: dict[str, torch.Tensor],
        predictions_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Solves the optimization problem for the predicted parameters and computes the absolute regret of the resulting
        decisions per instance. Uses the stored optimal objectives when they are in `data_batch`.

        Args:
            data_batch (dict[str, torch.Tensor]): The true data of the instances.
            predictions_batch (dict[str, torch.Tensor]): Predicted parameters for the same instances. Parameters that
                are known (the model's extra parameters) are taken from `data_batch` when they are missing.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: The regret per instance (1D) and the decisions.
        """
        parameters = dict(predictions_batch)
        for key in self.opt_model.extra_param_names:
            parameters.setdefault(key, data_batch[key])
        decisions = self.opt_model.solve_batch(parameters)
        eval_dict = self.opt_model.evaluate(data_batch, decisions, predictions_batch=predictions_batch, metrics=["abs_regret"])
        return torch.as_tensor(eval_dict["abs_regret"]).reshape(-1), decisions

    def get_objective(
        self,
        data_batch: dict[str, torch.Tensor],
        decisions_batch: dict[str, torch.Tensor],
        predictions_batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Calculates the objective value for a batch, given the true data, decisions,
        and optionally, predicted parameters. Delegates to `self.opt_model.get_objective`.

        Args:
            data_batch (dict[str, torch.Tensor]): The ground truth parameters for the batch.
            decisions_batch (dict[str, torch.Tensor]): The decisions for which to calculate
                the objective values.
            predictions_batch (dict[str, torch.Tensor] | None, optional): If provided,
                these are the (predicted) parameters that might have been used to *obtain*
                `decisions_batch`. The objective, however, is always evaluated using the
                true parameters from `data_batch`. Defaults to None.

        Returns:
            torch.Tensor: A tensor containing the objective values for each instance in the batch.
        """
        device = next(iter(decisions_batch.values())).device
        value = self.opt_model.get_objective(
            {key: val.to(device) for key, val in data_batch.items()},
            decisions_batch,
            predictions_batch=predictions_batch,
        )
        return value

    def evaluate(
        self,
        data_batch: dict[str, torch.Tensor],
        decisions_batch: dict[str, torch.Tensor],
        predictions_batch: dict[str, torch.Tensor] | None = None,
        metrics: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Evaluates various performance metrics for a batch, given true data, decisions, and optionally,
        predicted parameters. Delegates to the `evaluate` method of `self.opt_model`.

        Args:
            data_batch (dict[str, torch.Tensor]): The ground truth parameters for the batch.
            decisions_batch (dict[str, torch.Tensor]): The decisions to be evaluated.
            predictions_batch (dict[str, torch.Tensor] | None, optional): Predicted parameters
                that might have been used to obtain `decisions_batch`. Defaults to None.
            metrics (list[str] | None): List of metrics on which to evaluate.

        Returns:
            dict[str, torch.Tensor]: A dictionary where keys are metric names and values are torch.Tensors
                representing the metric values for the batch.
        """
        device = next(iter(predictions_batch.values())).device
        eval_dict = self.opt_model.evaluate(
            {key: val.to(device) for key, val in data_batch.items()},
            decisions_batch,
            predictions_batch=predictions_batch,
            metrics=metrics,
        )

        if metrics is not None and "mse" in metrics:  # Add the mean squared error here if wanted
            mse_loss_func = torch.nn.MSELoss()
            batch_size = data_batch["features"].shape[0]
            losses_list = []
            for i in range(batch_size):
                sum_losses = 0
                for key in predictions_batch:
                    true_values = data_batch[key].to(torch.float).to(device)[i]
                    losses = mse_loss_func(predictions_batch[key][i], true_values)
                    sum_losses += losses
                losses_list.append(sum_losses.cpu().detach().numpy().astype(np.float32))
            eval_dict["mse"] = np.array(losses_list)
        if metrics is not None and "mae" in metrics:
            mae_loss_func = functional.l1_loss
            batch_size = data_batch["features"].shape[0]
            losses_list = []
            for i in range(batch_size):
                sum_losses = 0
                for key in predictions_batch:
                    true_values = data_batch[key].to(torch.float).to(device)[i]
                    losses = mae_loss_func(predictions_batch[key][i], true_values)
                    sum_losses += losses
                losses_list.append(sum_losses.cpu().detach().numpy().astype(np.float32))
            eval_dict["mae"] = np.array(losses_list)
        if metrics is not None and "mse_norm" in metrics:
            mse_loss_func = torch.nn.MSELoss()
            batch_size = data_batch["features"].shape[0]
            losses_list = []
            for i in range(batch_size):
                sum_losses = 0
                for key in predictions_batch:
                    true_values = data_batch[key].to(torch.float).to(device)[i]
                    losses = mse_loss_func(
                        functional.normalize(predictions_batch[key][i], p=2, dim=-1),
                        functional.normalize(true_values, p=2, dim=-1),
                    )
                    sum_losses += losses
                losses_list.append(sum_losses.cpu().detach().numpy().astype(np.float32))
            eval_dict["mse_norm"] = np.array(losses_list)
        if metrics is not None and "mae_norm" in metrics:
            mae_loss_func = functional.l1_loss
            batch_size = data_batch["features"].shape[0]
            losses_list = []
            for i in range(batch_size):
                sum_losses = 0
                for key in predictions_batch:
                    true_values = data_batch[key].to(torch.float).to(device)[i]
                    losses = mae_loss_func(
                        functional.normalize(predictions_batch[key][i], p=2, dim=-1),
                        functional.normalize(true_values, p=2, dim=-1),
                    )
                    sum_losses += losses
                losses_list.append(sum_losses.cpu().detach().numpy().astype(np.float32))
            eval_dict["mae_norm"] = np.array(losses_list)

        return eval_dict

    def get_train_and_val_idx(self):
        """
        Returns the combined array of training and validation indices.

        Returns:
            np.ndarray: A 1-D array containing the train indices followed by the validation
                indices. If the validation set is empty, only the train indices are returned.
        """
        self.set_mode("train")
        idx_train = self.generate_batch_indices(batch_size=self.train_size)[0]
        if self.validation_size == 0:
            return idx_train
        self.set_mode("validation")
        idx_val = self.generate_batch_indices(batch_size=self.validation_size)[0]

        return np.append(idx_train, idx_val)

    def get_train_idx(self):
        self.set_mode("train")
        return self.generate_batch_indices(batch_size=self.train_size)[0]
