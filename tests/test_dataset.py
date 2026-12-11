import unittest

import numpy as np
import torch
from pydflt.dataset import DFLDataset


class TestDFLDataset(unittest.TestCase):
    def test_one_dimensional_array_per_sample(self):
        """A 1D array (e.g. loaded optimal objectives) keeps one value per sample, as with add_data."""
        dataset = DFLDataset({"features": np.ones((6, 2)), "objective_optimal": np.arange(6.0)})
        assert dataset.data_dict["objective_optimal"].shape == (6,)
        assert torch.equal(dataset[[1, 4]]["objective_optimal"], torch.tensor([1.0, 4.0]))


if __name__ == "__main__":
    unittest.main()
