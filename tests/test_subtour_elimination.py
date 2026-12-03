import unittest

import numpy as np
import torch
from pydflt.concrete_models.grbpy_tsp import TravelingSalesperson
from pydflt.concrete_models.grbpy_vrp import VehicleRouting


def _adjacency(num_nodes: int, edges: list[tuple[int, int]], selected: np.ndarray) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {i: set() for i in range(num_nodes)}
    for val, (i, j) in zip(selected, edges, strict=True):
        if val > 0.5:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def _reachable_from(start: int, adj: dict[int, set[int]]) -> set[int]:
    visited: set[int] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adj[node] - visited)
    return visited


def _solve_single(model: TravelingSalesperson | VehicleRouting, costs: np.ndarray) -> np.ndarray:
    data_batch = {"edge_costs": torch.from_numpy(costs).reshape(1, -1).to(torch.float32)}
    decisions = model.solve_batch(data_batch)
    return decisions["select_edge"].detach().cpu().numpy().reshape(-1)


class TestSubtourElimination(unittest.TestCase):
    def test_tsp_returns_single_tour(self):
        """
        Two groups of three nodes with cheap edges inside each group and expensive edges between them.
        Without subtour elimination the cheapest solution is two separate triangles; the model must
        instead return one tour through all six nodes.
        """
        num_nodes = 6
        model = TravelingSalesperson(num_nodes)
        group_a = set(range(num_nodes // 2))
        costs = np.array(
            [1.0 if (i in group_a) == (j in group_a) else 100.0 for i, j in model.edges],
            dtype=np.float64,
        )

        selected = _solve_single(model, costs)
        adj = _adjacency(num_nodes, model.edges, selected)

        assert all(len(adj[i]) == 2 for i in range(num_nodes)), "Every node must have degree 2."
        assert len(_reachable_from(0, adj)) == num_nodes, "The tour must visit all nodes in one cycle."

    def test_vrp_routes_all_connected_to_depot(self):
        """
        Edges to the depot are expensive and edges between customers are cheap. Without subtour
        elimination the cheapest solution contains customer cycles that skip the depot; every
        customer must instead be on a route that starts and ends at the depot.
        """
        num_nodes = 12
        model = VehicleRouting(
            num_nodes=num_nodes,
            capacity=6,
            num_vehicles=2,
            demands_lb=1.0,
            demands_ub=1.0,
            scale_demand=0.0,
            seed=0,
        )
        costs = np.array([100.0 if 0 in (i, j) else 1.0 for i, j in model.edges], dtype=np.float64)

        selected = _solve_single(model, costs)
        adj = _adjacency(num_nodes, model.edges, selected)

        assert len(_reachable_from(0, adj)) == num_nodes, "Every customer must be connected to the depot."


if __name__ == "__main__":
    unittest.main()
