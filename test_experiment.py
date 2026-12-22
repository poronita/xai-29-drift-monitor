"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_psi_is_zero_without_drift_and_large_with_it(self):
        x = np.random.default_rng(0).normal(size=5000)
        self.assertLess(psi(x, x), 1e-9)
        self.assertGreater(psi(x, x + 1), 0.25)

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
