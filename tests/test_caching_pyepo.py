import unittest

import numpy as np
import torch
from pydflt.concrete_models.grbpy_shortest_path import ShortestPath
from pydflt.decision_makers import DifferentiableDecisionMaker
from pydflt.generate_data_functions import gen_data_shortest_path
from pydflt.problem import Problem
from pydflt.runner import Runner


class TestPyEPOCaching(unittest.TestCase):
    def test_spoplus_uses_solution_pool_cache(self):
        opt_model = ShortestPath(grid=(4, 4))
        data_dict = gen_data_shortest_path(num_data=12, num_features=2, grid=(4, 4), seed=1)
        problem = Problem(
            data_dict=data_dict,
            opt_model=opt_model,
            train_ratio=0.6,
            val_ratio=0.2,
            compute_optimal_decisions=True,
            compute_optimal_objectives=True,
            pyepo_solve_ratio=0.5,
        )
        decision_maker = DifferentiableDecisionMaker(
            problem=problem,
            learning_rate=1e-3,
            batch_size=4,
            device_str="cpu",
            predictor_str="MLP",
            predictor_kwargs={"num_hidden_layers": 0},
            loss_function_str="SPOPlus",
        )

        assert abs(decision_maker.loss_function.solve_ratio - 0.5) < 1e-7
        assert problem.solution_pool is not None
        assert decision_maker.loss_function.solpool is problem.solution_pool

        runner = Runner(decision_maker, num_epochs=1, use_wandb=False)
        result = runner.run()
        assert result is not None

    def test_spoplus_cache_at_val_zero_solve_ratio(self):
        opt_model = ShortestPath(grid=(4, 4))
        data_dict = gen_data_shortest_path(num_data=10, num_features=2, grid=(4, 4), seed=2)
        problem = Problem(
            data_dict=data_dict,
            opt_model=opt_model,
            train_ratio=0.6,
            val_ratio=0.2,
            compute_optimal_decisions=True,
            compute_optimal_objectives=True,
            pyepo_solve_ratio=0.0,
            cache_at_val=True,
        )
        decision_maker = DifferentiableDecisionMaker(
            problem=problem,
            learning_rate=1e-3,
            batch_size=4,
            device_str="cpu",
            predictor_str="MLP",
            predictor_kwargs={"num_hidden_layers": 0},
            loss_function_str="SPOPlus",
        )

        assert abs(decision_maker.loss_function.solve_ratio - 0.0) < 1e-7
        assert problem.solution_pool is not None
        assert decision_maker.loss_function.solpool is problem.solution_pool

        pool_size_before = 0 if problem.solution_pool is None else problem.solution_pool.shape[0]

        runner = Runner(
            decision_maker,
            num_epochs=1,
            use_wandb=False,
            main_metric="abs_regret",
            val_metrics=["abs_regret"],
            test_metrics=["abs_regret"],
        )
        runner.run()

        pool_size_after = 0 if problem.solution_pool is None else problem.solution_pool.shape[0]
        assert pool_size_before == pool_size_after

    def test_test_decisions_come_from_real_solves(self):
        """With caching, validation decisions come from the solution pool, but test decisions from a real solve."""
        opt_model = ShortestPath(grid=(4, 4))
        data_dict = gen_data_shortest_path(num_data=20, num_features=2, grid=(4, 4), seed=3)
        problem = Problem(
            data_dict=data_dict,
            opt_model=opt_model,
            train_ratio=0.5,
            val_ratio=0.25,
            compute_optimal_decisions=True,
            compute_optimal_objectives=True,
            pyepo_solve_ratio=0.0,
            cache_at_val=True,
        )
        decision_maker = DifferentiableDecisionMaker(
            problem=problem,
            learning_rate=1e-3,
            batch_size=5,
            device_str="cpu",
            predictor_str="MLP",
            predictor_kwargs={"num_hidden_layers": 0},
            loss_function_str="SPOPlus",
        )
        # A pool with a single solution, so that cached decisions differ from the optimal ones for (almost) any prediction
        problem.solution_pool = problem.solution_pool[:1].copy()
        decision_maker.loss_function.solpool = problem.solution_pool
        pool = problem.solution_pool.copy()

        validation_results = decision_maker.run_epoch(mode="validation", epoch_num=0, metrics=["abs_regret"])
        for batch in validation_results:
            assert batch["validation/solver_calls"] == 0
            assert np.allclose(batch["validation/select_arc"].reshape(batch["batch_size"], -1), pool[0])

        test_results = decision_maker.run_epoch(mode="test", epoch_num=0, metrics=["abs_regret"])
        problem.set_mode("test")
        regrets, cached_regrets = [], []
        for batch, idx in zip(test_results, problem.generate_batch_indices(5), strict=True):
            data_batch = problem.read_data(idx)
            predictions_batch = decision_maker.predict(data_batch)
            decisions_batch = decision_maker.decide(predictions_batch)
            assert batch["test/solver_calls"] == len(idx)
            assert np.allclose(batch["test/select_arc"], decisions_batch["select_arc"].cpu().numpy())
            regrets.append(problem.evaluate(data_batch, decisions_batch, predictions_batch=predictions_batch, metrics=["abs_regret"])["abs_regret"])
            cached = {"select_arc": torch.as_tensor(np.repeat(pool, len(idx), axis=0), dtype=torch.float32)}
            cached_regrets.append(problem.evaluate(data_batch, cached, predictions_batch=predictions_batch, metrics=["abs_regret"])["abs_regret"])
            assert np.allclose(batch["test/abs_regret"], regrets[-1])
        # The real solves are optimal for the predictions, so a pool with one solution does differ
        assert not np.allclose(np.concatenate(regrets), np.concatenate(cached_regrets))
        # Testing does not add solutions to the pool
        assert np.array_equal(problem.solution_pool, pool)


if __name__ == "__main__":
    unittest.main()
